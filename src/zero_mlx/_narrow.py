"""Total narrowing combinators bridging `py.typed` compiler `OpValue` and `InterpreterValue` unions to `zero_mlx`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from ml_switcheroo_compiler.backends.eager_registry import ShapeProtocol
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor, ensure_tensor
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue
from ml_switcheroo_compiler.ir.shape_system import SymInt as CompilerSymInt
from ml_switcheroo_compiler.ir.shape_system import SymNode as CompilerSymNode
import ml_switcheroo_compiler.ops as sops
from ml_switcheroo_ir import SymInt as IrSymInt
from ml_switcheroo_ir import SymNode as IrSymNode
from ml_switcheroo_ir.typeclasses import Err, Ok, Result

from zero_mlx._errors import (
    ShapeBroadcastFault,
    TensorNarrowingFault,
    ZeroMlxDomainError,
    raise_mlx_boundary,
)

if TYPE_CHECKING:
    from zero_mlx._types import ArrayProtocol, DTypeLike, NestedSequence, PyTree, Scalar
    from zero_mlx.array import array

DimensionEntry = int | str | CompilerSymNode | CompilerSymInt | IrSymNode | IrSymInt


class SymbolicDim(int):
    """Symbolic tensor dimension subtype of `int` preserving its symbolic expression name."""

    symbol: str

    def __new__(cls, symbol: str, sentinel: int = 2) -> SymbolicDim:
        """Construct a `SymbolicDim` holding `symbol` with a non-unit positive integer sentinel.

        Args:
            symbol: Symbolic dimension identifier or expression string.
            sentinel: Nominal positive integer backing value (defaults to `2`).

        Returns:
            `SymbolicDim` instance carrying `symbol`.

        """
        inst = super().__new__(cls, sentinel)
        inst.symbol = symbol
        return inst

    def __str__(self) -> str:
        """Return the symbolic dimension identifier string.

        Returns:
            Symbolic dimension name.

        """
        return self.symbol

    def __repr__(self) -> str:
        """Return a developer representation of the symbolic dimension.

        Returns:
            Formatted `SymbolicDim(...)` string.

        """
        return f"SymbolicDim({self.symbol!r})"


def narrow_compiler_tensor(
    val: OpValue,
    op_name: str = "compiler_op",
) -> Result[ZeroMlxDomainError, Tensor]:
    """Narrow a Tier-2 compiler `OpValue` totally into a canonical `Tensor`.

    Args:
        val: Candidate `OpValue` returned by a compiler operation.
        op_name: Diagnostic operation identifier for error reporting.

    Returns:
        `Ok(Tensor)` on successful narrowing or coercion, else `Err(TensorNarrowingFault)`.

    """
    from zero_mlx._types import ArrayProtocol

    if isinstance(val, Tensor):
        return Ok(val)
    if isinstance(val, ShapeProtocol):
        return Ok(ensure_tensor(val))
    if isinstance(val, ArrayProtocol):
        return Ok(sops.array(val.tolist()))
    if isinstance(val, (int, float, bool, complex, list, tuple)):
        return Ok(sops.array(val))
    return Err(
        TensorNarrowingFault(
            operation=op_name,
            expected="Tensor",
            actual_type=describe_type_name(val),
        )
    )


def require_tensor(val: OpValue, op_name: str = "compiler_op") -> Tensor:
    """Narrow `val` to a compiler `Tensor` or raise the projected MLX `TypeError` at the boundary.

    Args:
        val: Candidate `OpValue` returned by a compiler operation.
        op_name: Diagnostic operation identifier for error reporting.

    Returns:
        Verified compiler `Tensor` instance.

    """
    return raise_mlx_boundary(narrow_compiler_tensor(val, op_name=op_name))


def narrow_tensor_pair(
    val: OpValue,
    op_name: str = "compiler_op",
) -> Result[ZeroMlxDomainError, tuple[Tensor, Tensor]]:
    """Narrow a 2-element compiler decomposition result (`qr`, `eigh`, `eig`, `slogdet`) into `(Tensor, Tensor)`.

    Args:
        val: Candidate `OpValue` expected to hold two tensor elements.
        op_name: Diagnostic operation identifier for error reporting.

    Returns:
        `Ok((t0, t1))` when `val` is a 2-sequence of narrowable tensors, else `Err(TensorNarrowingFault)`.

    """
    if isinstance(val, (tuple, list)) and len(val) == 2:
        first = narrow_compiler_tensor(val[0], op_name=f"{op_name}[0]")
        if isinstance(first, Err):
            return first
        second = narrow_compiler_tensor(val[1], op_name=f"{op_name}[1]")
        if isinstance(second, Err):
            return second
        return Ok((first.value, second.value))
    return Err(
        TensorNarrowingFault(
            operation=op_name,
            expected="tuple[Tensor, Tensor]",
            actual_type=describe_type_name(val),
        )
    )


def require_tensor_pair(val: OpValue, op_name: str = "compiler_op") -> tuple[Tensor, Tensor]:
    """Narrow `val` to `(Tensor, Tensor)` or raise the projected MLX boundary exception.

    Args:
        val: Candidate `OpValue` expected to hold two tensor elements.
        op_name: Diagnostic operation identifier for error reporting.

    Returns:
        Verified 2-tuple of compiler `Tensor` instances.

    """
    return raise_mlx_boundary(narrow_tensor_pair(val, op_name=op_name))


def narrow_tensor_triple(
    val: OpValue,
    op_name: str = "compiler_op",
) -> Result[ZeroMlxDomainError, tuple[Tensor, Tensor, Tensor]]:
    """Narrow a 3-element compiler decomposition result (`svd`, `lu`) into `(Tensor, Tensor, Tensor)`.

    Args:
        val: Candidate `OpValue` expected to hold three tensor elements.
        op_name: Diagnostic operation identifier for error reporting.

    Returns:
        `Ok((t0, t1, t2))` when `val` is a 3-sequence of narrowable tensors, else `Err(TensorNarrowingFault)`.

    """
    if isinstance(val, (tuple, list)) and len(val) == 3:
        first = narrow_compiler_tensor(val[0], op_name=f"{op_name}[0]")
        if isinstance(first, Err):
            return first
        second = narrow_compiler_tensor(val[1], op_name=f"{op_name}[1]")
        if isinstance(second, Err):
            return second
        third = narrow_compiler_tensor(val[2], op_name=f"{op_name}[2]")
        if isinstance(third, Err):
            return third
        return Ok((first.value, second.value, third.value))
    return Err(
        TensorNarrowingFault(
            operation=op_name,
            expected="tuple[Tensor, Tensor, Tensor]",
            actual_type=describe_type_name(val),
        )
    )


def require_tensor_triple(
    val: OpValue,
    op_name: str = "compiler_op",
) -> tuple[Tensor, Tensor, Tensor]:
    """Narrow `val` to `(Tensor, Tensor, Tensor)` or raise the projected MLX boundary exception.

    Args:
        val: Candidate `OpValue` expected to hold three tensor elements.
        op_name: Diagnostic operation identifier for error reporting.

    Returns:
        Verified 3-tuple of compiler `Tensor` instances.

    """
    return raise_mlx_boundary(narrow_tensor_triple(val, op_name=op_name))


def narrow_static_dim(dim: DimensionEntry) -> Result[ZeroMlxDomainError, int]:
    """Narrow a concrete or constant symbolic tensor dimension into a non-boolean Python `int`.

    Args:
        dim: Dimension entry from `Tensor.shape` or `TensorShape.dims`.

    Returns:
        `Ok(int)` if `dim` evaluates to a concrete integer, else `Err(ShapeBroadcastFault)`.

    """
    if isinstance(dim, bool):
        return Err(ShapeBroadcastFault(shapes=(), reason=f"Boolean dimension {dim!r} is invalid"))
    if isinstance(dim, SymbolicDim):
        return Err(
            ShapeBroadcastFault(
                shapes=(), reason=f"Symbolic dimension {dim.symbol!r} is non-static"
            )
        )
    if isinstance(dim, int):
        return Ok(dim)
    if isinstance(dim, str):
        try:
            return Ok(int(dim))
        except ValueError:
            return Err(
                ShapeBroadcastFault(shapes=(), reason=f"Symbolic dimension {dim!r} is non-static")
            )
    try:
        return Ok(int(dim.eval({})))
    except (KeyError, ValueError, TypeError):
        return Err(
            ShapeBroadcastFault(shapes=(), reason=f"Symbolic dimension {dim!r} is non-static")
        )


def static_shape_tuple(dims: Sequence[DimensionEntry]) -> tuple[int, ...]:
    """Convert a sequence of compiler or IR dimension entries into a concrete `tuple[int, ...]`.

    Args:
        dims: Sequence of concrete or symbolic dimension entries.

    Returns:
        Tuple of concrete integer dimension sizes.

    """
    return tuple(raise_mlx_boundary(narrow_static_dim(d)) for d in dims)


def shape_tuple(dims: Sequence[DimensionEntry]) -> tuple[int, ...]:
    """Convert compiler or IR dimension entries into a `tuple[int, ...]`, preserving symbolic dims as `SymbolicDim`.

    Args:
        dims: Sequence of concrete or symbolic dimension entries.

    Returns:
        Tuple of concrete `int` and symbolic `SymbolicDim` entries.

    """
    out: list[int] = []
    for d in dims:
        if isinstance(d, SymbolicDim):
            out.append(d)
            continue
        static_res = narrow_static_dim(d)
        if isinstance(static_res, Ok):
            out.append(static_res.value)
        elif isinstance(d, bool):
            raise_mlx_boundary(static_res)
        else:
            out.append(SymbolicDim(str(d)))
    return tuple(out)


def array_from_op_value(
    val: OpValue,
    dtype: DTypeLike = None,
    op_name: str = "compiler_op",
) -> array:
    """Wrap a compiler `OpValue` into a `zero_mlx.array` via total tensor narrowing.

    Args:
        val: Compiler `OpValue` result.
        dtype: Optional target `DTypeLike`.
        op_name: Diagnostic operation identifier for error reporting.

    Returns:
        Constructed `zero_mlx.array` instance.

    """
    from zero_mlx.array import array

    return array(require_tensor(val, op_name=op_name), dtype=dtype)


def _interpreter_to_nested(val: InterpreterValue, op_name: str) -> Scalar | NestedSequence:
    """Convert a non-tensor `InterpreterValue` recursively into a `Scalar | NestedSequence`.

    Args:
        val: Scalar or nested list/tuple `InterpreterValue`.
        op_name: Diagnostic operation identifier for error reporting.

    Returns:
        Python `Scalar` or `NestedSequence` suitable for `zero_mlx.array`.

    """
    if isinstance(val, (int, float, bool, complex)):
        return val
    if isinstance(val, (list, tuple)):
        return [_interpreter_to_nested(item, op_name) for item in val]
    raise raise_mlx_boundary(
        Err(
            TensorNarrowingFault(
                operation=op_name,
                expected="Tensor | Scalar | Sequence",
                actual_type=describe_type_name(val),
            )
        )
    )


def array_from_interpreter_value(
    val: InterpreterValue,
    dtype: DTypeLike = None,
    op_name: str = "evaluate_graph",
) -> array:
    """Convert an IR interpreter `InterpreterValue` into a `zero_mlx.array`.

    Args:
        val: Evaluated node value returned by `evaluate_graph`.
        dtype: Optional target `DTypeLike`.
        op_name: Diagnostic operation identifier for error reporting.

    Returns:
        Constructed `zero_mlx.array` instance.

    """
    from zero_mlx.array import array

    if isinstance(val, Tensor):
        return array(val, dtype=dtype)
    if isinstance(val, ShapeProtocol):
        return array(ensure_tensor(val), dtype=dtype)
    return array(_interpreter_to_nested(val, op_name), dtype=dtype)


def array_from_pytree_leaf(leaf: PyTree, op_name: str = "pytree_leaf") -> array:
    """Coerce a `PyTree` leaf into a `zero_mlx.array` without untyped `Any` or `cast`.

    Args:
        leaf: Candidate `PyTree` node expected to hold an `array`, `Scalar`, or numeric sequence.
        op_name: Diagnostic operation identifier for error reporting.

    Returns:
        Coerced `zero_mlx.array` instance.

    """
    from zero_mlx.array import array
    import zero_mlx.ops as mx_ops

    if isinstance(leaf, array):
        return leaf
    if isinstance(leaf, (int, float, bool, complex)):
        return array(leaf)
    if isinstance(leaf, (list, tuple)):
        if not leaf:
            return array([])
        sub_arrs = [array_from_pytree_leaf(item, op_name=op_name) for item in leaf]
        return mx_ops.stack(sub_arrs, axis=0)
    raise raise_mlx_boundary(
        Err(
            TensorNarrowingFault(
                operation=op_name,
                expected="array | Scalar | Sequence",
                actual_type=describe_type_name(leaf),
            )
        )
    )


__all__ = [
    "DimensionEntry",
    "SymbolicDim",
    "array_from_interpreter_value",
    "array_from_op_value",
    "array_from_pytree_leaf",
    "narrow_compiler_tensor",
    "narrow_static_dim",
    "narrow_tensor_pair",
    "narrow_tensor_triple",
    "require_tensor",
    "require_tensor_pair",
    "require_tensor_triple",
    "shape_tuple",
    "static_shape_tuple",
]
