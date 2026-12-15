"""Neural network functional and distributed utilities (`mlx.nn.utils`) for zero_mlx."""

from __future__ import annotations

from typing import Protocol, Sequence

from zero_mlx._narrow import array_from_pytree_leaf
from zero_mlx._types import ArrayInput, DTypeLike, PyTree
from zero_mlx.array import array
from zero_mlx.distributed import Group
from zero_mlx.new_ops import _reverse_ad_scalar, checkpoint as _mx_checkpoint
from zero_mlx.nn.average_gradients import average_gradients
from zero_mlx.nn.base import Module
from zero_mlx.utils import tree_flatten, tree_unflatten


class LossCallable(Protocol):
    """Protocol for variadic loss functions differentiated by `nn.value_and_grad`."""

    def __call__(
        self,
        *args: array | Module,
        **kwargs: array,
    ) -> array:
        """Evaluate the loss function.

        Args:
            *args: Positional array or `Module` arguments.
            **kwargs: Keyword array arguments.

        Returns:
            Scalar or tensor loss `array`.

        """


class ValueAndGradCallable(Protocol):
    """Protocol for the function returned by `nn.value_and_grad`."""

    def __call__(self, *args: ArrayInput, **kwargs: ArrayInput) -> tuple[array, dict[str, PyTree]]:
        """Evaluate loss and gradients with respect to model trainable parameters.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            Tuple `(loss_value, parameter_gradients_dict)`.

        """


class CheckpointCallable(Protocol):
    """Protocol for functions wrapped by `nn.checkpoint`."""

    def __call__(self, *args: array, **kwargs: array) -> array:
        """Execute the checkpointed forward function.

        Args:
            *args: Positional `array` arguments.
            **kwargs: Keyword `array` arguments.

        Returns:
            Output `array`.

        """


class FullyShardedModule(Module):
    """Wraps a `Module` for Fully Sharded Data Parallel (FSDP) execution across a distributed `Group`."""

    def __init__(
        self,
        module: Module,
        group: Group | None = None,
        compute_dtype: DTypeLike = None,
    ) -> None:
        """Initialize `FullyShardedModule`.

        Args:
            module: Wrapped neural network `Module`.
            group: Optional distributed communication `Group`.
            compute_dtype: Optional dtype used for forward/backward computation.

        """
        super().__init__()
        self.module: Module = module
        self.group: Group | None = group
        self.compute_dtype: DTypeLike = compute_dtype

    def __call__(self, *args: array, **kwargs: array) -> array | tuple[array, ...]:
        """Forward pass delegating to the wrapped `self.module`.

        Args:
            *args: Positional input arrays.
            **kwargs: Keyword input arrays.

        Returns:
            Output `array` or tuple of `array` objects from `self.module`.

        """
        res: array | tuple[array, ...] = self.module._call_forward(*args, **kwargs)
        return res


def _invoke_loss(
    fn: LossCallable,
    model: Module,
    args: tuple[array, ...],
    kwargs: dict[str, array],
) -> array:
    """Invoke a loss function with either `(*args, **kwargs)` or `(model, *args, **kwargs)`.

    Args:
        fn: Loss function callable.
        model: Neural network `Module`.
        args: Positional array arguments.
        kwargs: Keyword array arguments.

    Returns:
        Loss `array`.

    """
    try:
        res = fn(*args, **kwargs)
    except TypeError:
        res = fn(model, *args, **kwargs)
    return res if isinstance(res, array) else array(res)


def value_and_grad(model: Module, fn: LossCallable) -> ValueAndGradCallable:
    """Transform `fn` to compute both its value and analytical compiler gradients wrt `model.trainable_parameters()`.

    Args:
        model: Neural network `Module` whose trainable parameters are differentiated.
        fn: Loss function accepting `*args, **kwargs` (or `(model, *args, **kwargs)`).

    Returns:
        Callable returning `(loss_value, parameter_gradients_dict)`.

    """

    def _wrapped(*args: ArrayInput, **kwargs: ArrayInput) -> tuple[array, dict[str, PyTree]]:
        """Evaluate `fn` and compute gradients for all trainable parameters in `model`.

        Args:
            *args: Positional arguments passed to `fn`.
            **kwargs: Keyword arguments passed to `fn`.

        Returns:
            Tuple `(value, gradients_tree)`.

        """
        arr_args = tuple(a if isinstance(a, array) else array(a) for a in args)
        arr_kwargs = {k: (v if isinstance(v, array) else array(v)) for k, v in kwargs.items()}
        orig_trainable = model.trainable_parameters()
        flat_raw = tree_flatten(orig_trainable)
        flat_items: list[tuple[str, PyTree]] = flat_raw if isinstance(flat_raw, list) else []
        if not flat_items:
            val_empty = _invoke_loss(fn, model, arr_args, arr_kwargs)
            return val_empty, {}

        paths: list[str] = [path for path, _ in flat_items]
        param_leaves: list[array] = [
            array_from_pytree_leaf(leaf, op_name="nn.value_and_grad") for _, leaf in flat_items
        ]

        def _loss_for_params(cur_leaves: Sequence[array]) -> array:
            """Evaluate `fn` with `model` trainable parameters set to `cur_leaves`.

            Args:
                cur_leaves: Ordered trainable parameter `array` leaves.

            Returns:
                Scalar loss `array`.

            """
            patch = tree_unflatten(list(zip(paths, cur_leaves, strict=False)))
            patch_dict: dict[str, PyTree] = patch if isinstance(patch, dict) else {}
            model.update(patch_dict, strict=False)
            return _invoke_loss(fn, model, arr_args, arr_kwargs)

        try:
            val, grad_leaves = _reverse_ad_scalar(_loss_for_params, param_leaves)
        finally:
            model.update(orig_trainable, strict=False)

        grads_tree = tree_unflatten(list(zip(paths, grad_leaves, strict=False)))
        return val, grads_tree if isinstance(grads_tree, dict) else {}

    return _wrapped


def checkpoint(module: Module, fn: CheckpointCallable | None = None) -> CheckpointCallable:
    """Wrap `fn` (or `module.__call__`) with compiler activation checkpointing.

    Args:
        module: `Module` whose activations are checkpointed.
        fn: Optional function to checkpoint (defaults to `module`).

    Returns:
        Checkpointed callable.

    """

    def _forward(*args: array, **kwargs: array) -> array:
        """Execute target forward pass on `*args` and `**kwargs`.

        Args:
            *args: Positional `array` arguments.
            **kwargs: Keyword `array` arguments.

        Returns:
            Primary output `array`.

        """
        if fn is not None:
            return fn(*args, **kwargs)
        res = module._call_forward(*args, **kwargs)
        return res[0] if isinstance(res, tuple) else res

    ckpt_wrapped = _mx_checkpoint(_forward)

    def _checkpointed(*args: array, **kwargs: array) -> array:
        """Execute compiler-checkpointed forward pass.

        Args:
            *args: Positional arrays.
            **kwargs: Keyword arrays.

        Returns:
            Output `array`.

        """
        out = ckpt_wrapped(*args, **kwargs)
        return array_from_pytree_leaf(out, op_name="nn.checkpoint")

    return _checkpointed


__all__ = [
    "CheckpointCallable",
    "FullyShardedModule",
    "LossCallable",
    "ValueAndGradCallable",
    "average_gradients",
    "checkpoint",
    "value_and_grad",
]
