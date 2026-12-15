"""Indexed array update proxy (`.at[idx]`) for functional scatter operations."""

from __future__ import annotations

from ml_switcheroo_compiler.core.config import config as _compiler_config
from ml_switcheroo_compiler.core.tensor import Tensor
import ml_switcheroo_compiler.ops.shape.api as sf
from ml_switcheroo_compiler.ops.shape.dynamic_slicing import dynamic_update_slice
from ml_switcheroo_compiler.ops.shape.scatter import (
    tensor_scatter_add,
    tensor_scatter_max,
    tensor_scatter_min,
    tensor_scatter_update,
)
from ml_switcheroo_compiler.tracing import global_tracing_state

from zero_mlx._narrow import SymbolicDim, array_from_op_value, require_tensor
from zero_mlx._types import ArrayInput, IndexElement, IndexLike
from zero_mlx.array import array
from zero_mlx.dtypes import DType, int32
import zero_mlx.ops as mx_ops


def _combine_slice_op(current: array, update: array, op_name: str, target_dt: DType) -> array:
    """Combine `current` and `update` according to `op_name`, preserving `target_dt`.

    Args:
        current: Existing array slice or gathered elements.
        update: Update array coerced to `target_dt`.
        op_name: Update operation name.
        target_dt: Target `DType` of the destination array.

    Returns:
        Combined `array` broadcast to `current.shape` with dtype `target_dt`.

    """
    if op_name == "set":
        return mx_ops.broadcast_to(update, current.shape).astype(target_dt)
    if op_name == "add":
        return (current + update).astype(target_dt)
    if op_name == "subtract":
        return (current - update).astype(target_dt)
    if op_name == "multiply":
        return (current * update).astype(target_dt)
    if op_name == "divide":
        return (current / update).astype(target_dt)
    if op_name == "power":
        return (current**update).astype(target_dt)
    if op_name == "maximum":
        return mx_ops.maximum(current, update).astype(target_dt)
    return mx_ops.minimum(current, update).astype(target_dt)


def _try_contiguous_window(
    arr_shape: tuple[int, ...],
    idx: IndexLike | list[int],
) -> tuple[list[int], list[int]] | None:
    """Resolve `idx` into `(starts, window_shape)` when `idx` is a unit-step slice/int window.

    Args:
        arr_shape: Shape of the destination `array`.
        idx: Candidate index specification.

    Returns:
        Tuple `(starts, window_shape)` if `idx` addresses a contiguous unit-step window with
        concrete dimensions, else `None`.

    """
    if not arr_shape or any(isinstance(d, SymbolicDim) for d in arr_shape):
        return None
    items: tuple[IndexElement, ...]
    if isinstance(idx, list):
        return None
    if isinstance(idx, tuple):
        if len(idx) > len(arr_shape):
            return None
        items = idx
    else:
        items = (idx,)

    starts: list[int] = []
    window_shape: list[int] = []
    for axis, dim in enumerate(arr_shape):
        elem: IndexElement = items[axis] if axis < len(items) else slice(None)
        if isinstance(elem, int) and not isinstance(elem, bool):
            norm = elem if elem >= 0 else dim + elem
            starts.append(norm)
            window_shape.append(1)
        elif isinstance(elem, slice) and elem.step in (None, 1):
            st, sp, _ = elem.indices(dim)
            sz = sp - st if sp > st else 0
            if sz <= 0:
                return None
            starts.append(st)
            window_shape.append(sz)
        else:
            return None
    return starts, window_shape


def _scatter_1d(flat_arr: array, flat_idx: array, upd_flat: array, op_name: str) -> array:
    """Apply a 1-D functional scatter update on `flat_arr` at `flat_idx` via compiler scatter ops.

    Args:
        flat_arr: 1-D destination `array` of shape `(N,)`.
        flat_idx: 1-D normalized `int32` index `array` of shape `(K,)`.
        upd_flat: 1-D update `array` of shape `(K,)` with dtype `flat_arr.dtype`.
        op_name: Update operation identifier.

    Returns:
        Updated 1-D `array` of shape `(N,)`.

    """
    idx_2d = require_tensor(sf.expand_dims(flat_idx._tensor, axis=-1), op_name="at_expand_idx")
    if op_name == "set":
        res = tensor_scatter_update(flat_arr._tensor, idx_2d, upd_flat._tensor)
    elif op_name == "add":
        res = tensor_scatter_add(flat_arr._tensor, idx_2d, upd_flat._tensor)
    elif op_name == "subtract":
        res = tensor_scatter_add(flat_arr._tensor, idx_2d, (-upd_flat)._tensor)
    elif op_name == "maximum":
        res = tensor_scatter_max(flat_arr._tensor, idx_2d, upd_flat._tensor)
    elif op_name == "minimum":
        res = tensor_scatter_min(flat_arr._tensor, idx_2d, upd_flat._tensor)
    else:
        gathered = mx_ops.take(flat_arr, flat_idx, axis=0)
        combined = _combine_slice_op(gathered, upd_flat, op_name, flat_arr.dtype)
        res = tensor_scatter_update(flat_arr._tensor, idx_2d, combined._tensor)
    return array_from_op_value(res, dtype=flat_arr.dtype, op_name="at_scatter")


class Adder:
    """Helper class for executing functional indexed updates on a `zero_mlx.array`."""

    def __init__(self, arr: array, idx: IndexLike | list[int]) -> None:
        """Initialize `Adder` for a target array and index expression.

        Args:
            arr: The source `array` to update functionally.
            idx: Index expression specifying target positions.

        """
        self.arr: array = arr
        self.idx: IndexLike | list[int] = idx

    def _do_op(self, update: ArrayInput, op_name: str) -> array:
        """Execute the functional update operation and return a new `array`.

        Args:
            update: Value or array of values to apply at `self.idx`.
            op_name: Operation identifier (`add`, `subtract`, `multiply`, `divide`, `power`, `maximum`, `minimum`, `set`).

        Returns:
            Newly created `array` containing the applied updates.

        """
        upd_arr: array = (
            update.astype(self.arr.dtype)
            if isinstance(update, array)
            else array(update, dtype=self.arr.dtype)
        )
        window_info = _try_contiguous_window(self.arr.shape, self.idx)
        if window_info is not None:
            starts, window_shape = window_info
            current_slice = self.arr[self.idx]
            new_slice = _combine_slice_op(current_slice, upd_arr, op_name, self.arr.dtype)
            reshaped_new = new_slice.reshape(tuple(window_shape))
            start_tensors: list[Tensor] = (
                [array(starts, dtype=int32)._tensor]
                if (not _compiler_config.eager_mode or global_tracing_state.is_tracing)
                else [array(st, dtype=int32)._tensor for st in starts]
            )
            return array_from_op_value(
                dynamic_update_slice(self.arr._tensor, reshaped_new._tensor, start_tensors),
                dtype=self.arr.dtype,
                op_name="at_slice_update",
            )

        if self.arr.ndim == 1 and isinstance(self.idx, (list, array)):
            raw_idx = (
                self.idx.astype(int32)
                if isinstance(self.idx, array)
                else array(self.idx, dtype=int32)
            )
            flat_idx = mx_ops.where(raw_idx < 0, raw_idx + self.arr.shape[0], raw_idx).reshape(-1)
            upd_flat = mx_ops.broadcast_to(upd_arr, (flat_idx.shape[0],))
            return _scatter_1d(self.arr, flat_idx, upd_flat, op_name)

        idx_grid = mx_ops.arange(0, self.arr.size, dtype=int32).reshape(self.arr.shape)
        selected_idx = idx_grid[self.idx]
        flat_idx = selected_idx.reshape(-1)
        upd_flat = mx_ops.broadcast_to(upd_arr, selected_idx.shape).reshape(-1)
        scattered_flat = _scatter_1d(self.arr.reshape(-1), flat_idx, upd_flat, op_name)
        return scattered_flat.reshape(self.arr.shape)

    def add(self, update: ArrayInput) -> array:
        """Return a new array with `update` added at the specified indices.

        Args:
            update: Value or array to add.

        Returns:
            Updated `array`.

        """
        return self._do_op(update, "add")

    def subtract(self, update: ArrayInput) -> array:
        """Return a new array with `update` subtracted at the specified indices.

        Args:
            update: Value or array to subtract.

        Returns:
            Updated `array`.

        """
        return self._do_op(update, "subtract")

    def multiply(self, update: ArrayInput) -> array:
        """Return a new array with `update` multiplied at the specified indices.

        Args:
            update: Value or array to multiply by.

        Returns:
            Updated `array`.

        """
        return self._do_op(update, "multiply")

    def divide(self, update: ArrayInput) -> array:
        """Return a new array with `update` divided at the specified indices.

        Args:
            update: Value or array to divide by.

        Returns:
            Updated `array`.

        """
        return self._do_op(update, "divide")

    def power(self, update: ArrayInput) -> array:
        """Return a new array raised to `update` at the specified indices.

        Args:
            update: Exponent value or array.

        Returns:
            Updated `array`.

        """
        return self._do_op(update, "power")

    def maximum(self, update: ArrayInput) -> array:
        """Return a new array with element-wise maximum with `update` at the specified indices.

        Args:
            update: Value or array for maximum comparison.

        Returns:
            Updated `array`.

        """
        return self._do_op(update, "maximum")

    def minimum(self, update: ArrayInput) -> array:
        """Return a new array with element-wise minimum with `update` at the specified indices.

        Args:
            update: Value or array for minimum comparison.

        Returns:
            Updated `array`.

        """
        return self._do_op(update, "minimum")

    def set(self, update: ArrayInput) -> array:
        """Return a new array with `update` assigned at the specified indices.

        Args:
            update: Value or array to assign.

        Returns:
            Updated `array`.

        """
        return self._do_op(update, "set")


class ArrayAt:
    """Helper proxy accessed via `array.at` to perform indexed functional updates."""

    def __init__(self, arr: array) -> None:
        """Initialize `ArrayAt` for the given `array`.

        Args:
            arr: Target `zero_mlx.array`.

        """
        self.arr: array = arr

    def __getitem__(self, idx: IndexLike | list[int]) -> Adder:
        """Bind an index expression and return an `Adder` ready to apply an update.

        Args:
            idx: Index expression (`int`, `slice`, `array`, `list[int]`, or tuple of indices).

        Returns:
            An `Adder` instance bound to `self.arr` and `idx`.

        """
        return Adder(self.arr, idx)

    def add(self, update: ArrayInput) -> array:
        """Raise ValueError when `.add()` is called directly on `.at` without indexing.

        Args:
            update: Unused update value.

        Returns:
            Never returns.

        Raises:
            ValueError: Always raised because `.at` must be indexed first.

        """
        _ = update
        raise ValueError("Cannot call .add() directly on .at")

    def subtract(self, update: ArrayInput) -> array:
        """Raise ValueError when `.subtract()` is called directly on `.at` without indexing.

        Args:
            update: Unused update value.

        Returns:
            Never returns.

        Raises:
            ValueError: Always raised because `.at` must be indexed first.

        """
        _ = update
        raise ValueError("Cannot call .subtract() directly on .at")

    def multiply(self, update: ArrayInput) -> array:
        """Raise ValueError when `.multiply()` is called directly on `.at` without indexing.

        Args:
            update: Unused update value.

        Returns:
            Never returns.

        Raises:
            ValueError: Always raised because `.at` must be indexed first.

        """
        _ = update
        raise ValueError("Cannot call .multiply() directly on .at")

    def divide(self, update: ArrayInput) -> array:
        """Raise ValueError when `.divide()` is called directly on `.at` without indexing.

        Args:
            update: Unused update value.

        Returns:
            Never returns.

        Raises:
            ValueError: Always raised because `.at` must be indexed first.

        """
        _ = update
        raise ValueError("Cannot call .divide() directly on .at")

    def maximum(self, update: ArrayInput) -> array:
        """Raise ValueError when `.maximum()` is called directly on `.at` without indexing.

        Args:
            update: Unused update value.

        Returns:
            Never returns.

        Raises:
            ValueError: Always raised because `.at` must be indexed first.

        """
        _ = update
        raise ValueError("Cannot call .maximum() directly on .at")

    def minimum(self, update: ArrayInput) -> array:
        """Raise ValueError when `.minimum()` is called directly on `.at` without indexing.

        Args:
            update: Unused update value.

        Returns:
            Never returns.

        Raises:
            ValueError: Always raised because `.at` must be indexed first.

        """
        _ = update
        raise ValueError("Cannot call .minimum() directly on .at")
