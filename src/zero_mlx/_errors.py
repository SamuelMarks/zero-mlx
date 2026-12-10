"""Closed algebraic domain error sum type (`ZeroMlxDomainError`) and boundary projectors for `zero_mlx`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar, Union

from ml_switcheroo_compiler import (
    CompilerDomainError,
    format_compiler_domain_error,
    to_compiler_boundary_exception,
)
from ml_switcheroo_ir.typeclasses import CodecError, Eq, Err, Ok, Pretty, Result

_T = TypeVar("_T")


@dataclass(frozen=True)
class DTypeResolutionFault:
    """Algebraic fault raised when a dtype specification cannot be resolved into an MLX `DType`."""

    raw_input: str
    reason: str


@dataclass(frozen=True)
class DeviceResolutionFault:
    """Algebraic fault raised when a device specification cannot be resolved into an MLX `Device`."""

    raw_input: str
    reason: str


@dataclass(frozen=True)
class ShapeBroadcastFault:
    """Algebraic fault raised when tensor shapes or dimensions violate static or broadcast invariants."""

    shapes: tuple[tuple[int, ...], ...]
    reason: str


@dataclass(frozen=True)
class TensorNarrowingFault:
    """Algebraic fault raised when a compiler `OpValue` or `InterpreterValue` fails tensor narrowing."""

    operation: str
    expected: str
    actual_type: str


@dataclass(frozen=True)
class ExportCodecFault:
    """Algebraic fault wrapping a Tier-1 `CodecError` encountered during `.mlxfn` serialization."""

    codec_error: CodecError


@dataclass(frozen=True)
class ExportFileNotFoundFault:
    """Algebraic fault raised when an exported `.mlxfn` archive path does not exist on disk."""

    path: str


@dataclass(frozen=True)
class ExportShapeMismatchFault:
    """Algebraic fault raised when imported `.mlxfn` inputs do not match any recorded fixed-shape trace."""

    file: str
    actual_shapes: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class UpstreamCompilerFault:
    """Algebraic fault lifting a Tier-2 `CompilerDomainError` into `ZeroMlxDomainError`."""

    compiler_error: CompilerDomainError


ZeroMlxDomainError = Union[
    DTypeResolutionFault,
    DeviceResolutionFault,
    ShapeBroadcastFault,
    TensorNarrowingFault,
    ExportCodecFault,
    ExportFileNotFoundFault,
    ExportShapeMismatchFault,
    UpstreamCompilerFault,
]


def format_zero_mlx_error(err: ZeroMlxDomainError) -> str:
    """Render a deterministic human-readable diagnostic string for any `ZeroMlxDomainError` variant.

    Args:
        err: Closed `ZeroMlxDomainError` variant to format.

    Returns:
        Formatted diagnostic message string.

    """
    if isinstance(err, DTypeResolutionFault):
        return f"Invalid MLX dtype {err.raw_input!r}: {err.reason}"
    if isinstance(err, DeviceResolutionFault):
        return f"Invalid device type: {err.raw_input} ({err.reason})"
    if isinstance(err, ShapeBroadcastFault):
        return f"Shape error across {err.shapes}: {err.reason}"
    if isinstance(err, TensorNarrowingFault):
        return f"{err.operation}: expected {err.expected}, got {err.actual_type}"
    if isinstance(err, ExportCodecFault):
        return err.codec_error.format_diagnostic()
    if isinstance(err, ExportFileNotFoundFault):
        return f"Exported function file not found: {err.path}"
    if isinstance(err, ExportShapeMismatchFault):
        shapes_list = [list(s) for s in err.actual_shapes]
        return f"Input shapes {shapes_list} do not match any exported trace in {err.file}"
    return format_compiler_domain_error(err.compiler_error)


def to_mlx_boundary_exception(err: ZeroMlxDomainError) -> Exception:
    """Project a `ZeroMlxDomainError` variant onto the exact upstream MLX Python exception type.

    Args:
        err: Closed `ZeroMlxDomainError` variant to convert.

    Returns:
        Concrete `Exception` instance matching upstream MLX error semantics.

    """
    msg: str = format_zero_mlx_error(err)
    if isinstance(
        err,
        (
            DTypeResolutionFault,
            DeviceResolutionFault,
            ShapeBroadcastFault,
            ExportCodecFault,
            ExportShapeMismatchFault,
        ),
    ):
        return ValueError(msg)
    if isinstance(err, TensorNarrowingFault):
        return TypeError(msg)
    if isinstance(err, ExportFileNotFoundFault):
        return FileNotFoundError(msg)
    return to_compiler_boundary_exception(err.compiler_error)


def raise_mlx_boundary(res: Result[ZeroMlxDomainError, _T]) -> _T:
    """Unwrap `Ok(value)` or raise the projected MLX boundary exception on `Err(fault)`.

    Args:
        res: Total `Result[ZeroMlxDomainError, _T]` value produced by an internal pipeline.

    Returns:
        Unwrapped success value of type `_T`.

    Raises:
        Exception: Projected Python exception corresponding to `res.error`.

    """
    if isinstance(res, Ok):
        return res.value
    raise to_mlx_boundary_exception(res.error)


ZERO_MLX_ERROR_EQ: Eq[ZeroMlxDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_MLX_ERROR_PRETTY: Pretty[ZeroMlxDomainError] = Pretty(render=format_zero_mlx_error)

__all__ = [
    "DeviceResolutionFault",
    "DTypeResolutionFault",
    "ExportCodecFault",
    "ExportFileNotFoundFault",
    "ExportShapeMismatchFault",
    "ShapeBroadcastFault",
    "TensorNarrowingFault",
    "UpstreamCompilerFault",
    "ZERO_MLX_ERROR_EQ",
    "ZERO_MLX_ERROR_PRETTY",
    "ZeroMlxDomainError",
    "format_zero_mlx_error",
    "raise_mlx_boundary",
    "to_mlx_boundary_exception",
]
