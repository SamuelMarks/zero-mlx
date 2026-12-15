"""Function transforms, compilation, serialization, and memory re-exports for zero_mlx."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import os
import pathlib
import struct
from typing import IO, Callable, Protocol, Sequence, Union
import uuid
import zipfile

from ml_switcheroo_compiler import FrontendLiftFault
from ml_switcheroo_compiler.backends.eager_registry import (
    BackendArg,
    ShapeProtocol,
    numpy_eager_registry,
)
from ml_switcheroo_compiler.backends.protocols import BackendModuleProtocol, adapt_backend_module
from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.config import ConfigContext, config as _compiler_config
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig, ensure_tensor
import ml_switcheroo_compiler.grad as cgrad
from ml_switcheroo_compiler.grad.utils import PrimalTree
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue, as_eval_value
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.ir.core import ensure_attr_val
import ml_switcheroo_compiler.ops as sops
import ml_switcheroo_compiler.tracing as tracing
from ml_switcheroo_compiler.tracing import ProxyTensor, TracerSession
from ml_switcheroo_compiler.transforms import (
    PassManager,
    common_subexpression_elimination_pass,
    constant_folding_pass,
    dead_code_elimination_pass,
)
from ml_switcheroo_compiler.transforms.autodiff import grad_proven, jvp_proven
from ml_switcheroo_compiler.transforms.autodiff_rules.common import UnconnectedGradients
from ml_switcheroo_compiler.transforms.autodiff_rules.jvp_registry import register_jvp
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import register_vjp
from ml_switcheroo_compiler.transforms.passes.vectorization import vectorize_graph
from ml_switcheroo_compiler.core.errors import AutodiffFault
from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    DType as IrDType,
    LogicalGraph,
    LogicalNode,
    ProvenGraph,
    TensorShape,
    TensorSpec,
    prove_acyclic_sorted,
    prove_fully_verified,
)
from ml_switcheroo_ir.typeclasses import Err, Result

from zero_mlx._errors import TensorNarrowingFault, UpstreamCompilerFault, raise_mlx_boundary
from zero_mlx._narrow import (
    SymbolicDim,
    array_from_interpreter_value,
    require_tensor,
)
from zero_mlx._types import ArrayInput, DTypeLike, PyTree, Scalar, StreamOrDevice
from zero_mlx.array import _to_tensor, array
from zero_mlx.convolutions import gather_qmm, gather_qqmm, qqmm, quantize, quantized_matmul
from zero_mlx.device import (
    Stream,
    clear_cache,
    get_active_memory,
    get_cache_memory,
    get_memory_limit,
    get_peak_memory,
    reset_peak_memory,
    set_cache_limit,
    set_default_stream,
    set_memory_limit,
    set_wired_limit,
    synchronize,
)
from zero_mlx.dtypes import DType, float32, resolve_dtype, to_switcheroo_dtype
from zero_mlx.export import export_to_dot, import_function

PathLike = Union[str, pathlib.Path]
FileOrPath = Union[str, pathlib.Path, IO[bytes]]
_COMPILE_ENABLED: bool = True

GradOutput = Union[
    array,
    tuple[array, ...],
    dict[str, array],
    tuple[Union[array, tuple[array, ...]], dict[str, array]],
]


class ArrayFn(Protocol):
    """Protocol for scalar/tensor functions differentiated by `grad` / `value_and_grad` / `vmap`."""

    def __call__(self, *args: array, **kwargs: array) -> array:
        """Evaluate the function on positional and keyword `array` arguments.

        Args:
            *args: Positional `array` arguments.
            **kwargs: Keyword `array` arguments.

        Returns:
            Output `array`.

        """


class GradFn(Protocol):
    """Protocol for the gradient function returned by `grad`."""

    def __call__(self, *args: ArrayInput, **kwargs: ArrayInput) -> GradOutput:
        """Compute gradients at `(*args, **kwargs)`.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            Gradient `array`, tuple of `array`, dict of `array`, or `(pos_grads, kw_grads)`.

        """


class ValueAndGradFn(Protocol):
    """Protocol for the function returned by `value_and_grad`."""

    def __call__(self, *args: ArrayInput, **kwargs: ArrayInput) -> tuple[array, GradOutput]:
        """Compute `(value, gradients)` at `(*args, **kwargs)`.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            Tuple `(value, gradients)`.

        """


class DiffFn(Protocol):
    """Protocol for functions passed to `vjp` and `jvp`."""

    def __call__(self, *primals: array) -> array | Sequence[array]:
        """Evaluate the function at `*primals`.

        Args:
            *primals: Primal input arrays.

        Returns:
            Output `array` or sequence of `array` objects.

        """


class CompiledFn(Protocol):
    """Protocol for functions passed to `compile` and `checkpoint`."""

    def __call__(self, *args: array, **kwargs: array) -> array | PyTree:
        """Invoke the compiled or checkpointed function.

        Args:
            *args: Positional `array` arguments.
            **kwargs: Keyword `array` arguments.

        Returns:
            Output `array` or `PyTree`.

        """


ArrayFnInput = ArrayFn
DiffFnInput = DiffFn
CompiledFnInput = CompiledFn


def _as_array(x: ArrayInput | Sequence[array]) -> array:
    """Convert `x` into a `zero_mlx.array` if not already one.

    Args:
        x: Input array or scalar/sequence.

    Returns:
        `zero_mlx.array` instance.

    """
    if isinstance(x, array):
        return x
    if isinstance(x, Sequence) and not isinstance(x, (str, bytes, bytearray)):
        if len(x) == 1 and isinstance(x[0], array):
            return x[0]
        return array(list(x))
    return array(x)


def _extract_int_dims_from_meta(graph: LogicalGraph, node_id: str) -> tuple[int, ...]:
    """Extract concrete integer shape dimensions from `graph.nodes[node_id].shape_metadata`.

    Args:
        graph: `LogicalGraph` containing `node_id`.
        node_id: Target node identifier.

    Returns:
        Tuple of concrete integer dimensions if available, else `()`.

    """
    target = graph.nodes.get(node_id)
    if target is None or target.shape_metadata is None:
        return ()
    out: list[int] = []
    for d in target.shape_metadata:
        if isinstance(d, int) and not isinstance(d, bool):
            out.append(int(d))
        else:
            return ()
    return tuple(out)


def _invert_perm(dims: Sequence[int]) -> tuple[int, ...]:
    """Compute the inverse permutation of `dims`.

    Args:
        dims: Permutation indices `0 .. n-1`.

    Returns:
        Inverse permutation tuple `inv` where `inv[dims[i]] == i`.

    """
    inv = [0] * len(dims)
    for pos, ax in enumerate(dims):
        inv[ax] = pos
    return tuple(inv)


@register_vjp("Permute")
def _permute_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP rule for `Permute` applying the exact inverse axis permutation.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Permute` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        1-tuple containing the inversely permuted cotangent node ID.

    """
    inp_id = node.inputs[0]
    inp_node = graph.nodes.get(inp_id)
    inp_meta = inp_node.shape_metadata if inp_node is not None else None
    raw_dims = node.attributes.get("dims")
    if isinstance(raw_dims, (list, tuple)):
        perm = [int(d) for d in raw_dims if isinstance(d, int)]
        inv_dims: tuple[int, ...] | None = _invert_perm(perm)
    else:
        inv_dims = None
    out_id = f"perm_vjp_{uuid.uuid4().hex[:6]}"
    graph.nodes[out_id] = LogicalNode(
        id=out_id,
        op_type="Transpose",
        inputs=[cotangent],
        attributes={"axes": inv_dims, "perm": inv_dims} if inv_dims is not None else {},
        shape_metadata=inp_meta,
    )
    return (out_id,)


@register_jvp("Permute")
def _permute_jvp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    tangents: Sequence[str] | str,
) -> str:
    """Forward-mode JVP rule for `Permute` applying the primal permutation to the tangent.

    Args:
        graph: Target forward-mode `LogicalGraph`.
        node: Primal `Permute` `LogicalNode`.
        tangents: Incoming tangent node ID(s).

    Returns:
        Permuted tangent node ID.

    """
    tan_id = tangents if isinstance(tangents, str) else tangents[0]
    out_id = f"perm_jvp_{uuid.uuid4().hex[:6]}"
    graph.nodes[out_id] = LogicalNode(
        id=out_id,
        op_type="Permute",
        inputs=[tan_id],
        attributes=dict(node.attributes),
        shape_metadata=node.shape_metadata,
    )
    return out_id


@register_vjp("Cast")
def _cast_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP rule for `Cast` passing floating cotangents back to the primal dtype.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Cast` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        1-tuple containing the cotangent node ID.

    """
    _ = (graph, node)
    return (cotangent,)


@register_jvp("Cast")
def _cast_jvp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    tangents: Sequence[str] | str,
) -> str:
    """Forward-mode JVP rule for `Cast`.

    Args:
        graph: Target forward-mode `LogicalGraph`.
        node: Primal `Cast` `LogicalNode`.
        tangents: Incoming tangent node ID(s).

    Returns:
        Cast tangent node ID.

    """
    tan_id = tangents if isinstance(tangents, str) else tangents[0]
    out_id = f"cast_jvp_{uuid.uuid4().hex[:6]}"
    graph.nodes[out_id] = LogicalNode(
        id=out_id,
        op_type="Cast",
        inputs=[tan_id],
        attributes=dict(node.attributes),
        shape_metadata=node.shape_metadata,
    )
    return out_id


def _reduce_broadcast_grad(
    graph: LogicalGraph,
    grad_id: str,
    grad_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
) -> str:
    """Sum `grad_id` over broadcasted leading or size-1 batch axes to match `target_shape`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        grad_id: Candidate gradient node ID.
        grad_shape: Current concrete shape of `grad_id`.
        target_shape: Desired primal tensor shape.

    Returns:
        Node ID whose shape matches `target_shape`.

    """
    if not grad_shape or not target_shape or grad_shape == target_shape:
        return grad_id
    extra_rank = len(grad_shape) - len(target_shape)
    red_axes: list[int] = list(range(max(0, extra_rank)))
    for idx, t_dim in enumerate(target_shape):
        g_pos = extra_rank + idx
        if g_pos >= 0 and t_dim == 1 and grad_shape[g_pos] > 1:
            red_axes.append(g_pos)
    cur_id = grad_id
    if red_axes:
        sum_id = f"mm_rsum_{uuid.uuid4().hex[:6]}"
        post_sum = tuple(d for i, d in enumerate(grad_shape) if i not in set(red_axes))
        graph.nodes[sum_id] = LogicalNode(
            id=sum_id,
            op_type="Sum",
            inputs=[cur_id],
            attributes={"axis": tuple(red_axes), "keepdims": False},
            shape_metadata=post_sum,
        )
        cur_id = sum_id
        if post_sum == target_shape:
            return cur_id
    rsh_id = f"mm_rsh_{uuid.uuid4().hex[:6]}"
    graph.nodes[rsh_id] = LogicalNode(
        id=rsh_id,
        op_type="Reshape",
        inputs=[cur_id],
        attributes={"shape": target_shape},
        shape_metadata=target_shape,
    )
    return rsh_id


@register_vjp("Matmul")
@register_vjp("MatMul")
def _matmul_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP rule for 1D, 2D, and batched N-D `Matmul` / `MatMul`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Matmul` or `MatMul` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        2-tuple `(d_lhs_id, d_rhs_id)` of analytical matrix-multiplication cotangent node IDs.

    """
    lhs_id, rhs_id = node.inputs[0], node.inputs[1]
    lhs_shape = _extract_int_dims_from_meta(graph, lhs_id)
    rhs_shape = _extract_int_dims_from_meta(graph, rhs_id)
    out_shape = (
        tuple(int(d) for d in node.shape_metadata if isinstance(d, int) and not isinstance(d, bool))
        if node.shape_metadata is not None
        else ()
    )
    if len(lhs_shape) == 1 and len(rhs_shape) == 1:
        dl_1d = f"mm_dl1_{uuid.uuid4().hex[:6]}"
        dr_1d = f"mm_dr1_{uuid.uuid4().hex[:6]}"
        graph.nodes[dl_1d] = LogicalNode(
            id=dl_1d, op_type="Mul", inputs=[cotangent, rhs_id], shape_metadata=lhs_shape
        )
        graph.nodes[dr_1d] = LogicalNode(
            id=dr_1d, op_type="Mul", inputs=[cotangent, lhs_id], shape_metadata=rhs_shape
        )
        return (dl_1d, dr_1d)

    work_lhs_id = lhs_id
    work_lhs_shape = lhs_shape
    work_rhs_id = rhs_id
    work_rhs_shape = rhs_shape
    work_cot_id = cotangent
    work_out_shape = out_shape

    if len(lhs_shape) == 1:
        work_lhs_id = f"mm_lexp_{uuid.uuid4().hex[:6]}"
        work_lhs_shape = (1, lhs_shape[0])
        graph.nodes[work_lhs_id] = LogicalNode(
            id=work_lhs_id,
            op_type="ExpandDims",
            inputs=[lhs_id],
            attributes={"axis": 0},
            shape_metadata=work_lhs_shape,
        )
        work_cot_id = f"mm_cexp_{uuid.uuid4().hex[:6]}"
        work_out_shape = (*out_shape[:-1], 1, out_shape[-1]) if out_shape else (1, rhs_shape[-1])
        graph.nodes[work_cot_id] = LogicalNode(
            id=work_cot_id,
            op_type="ExpandDims",
            inputs=[cotangent],
            attributes={"axis": max(0, len(work_out_shape) - 2)},
            shape_metadata=work_out_shape,
        )
    elif len(rhs_shape) == 1:
        work_rhs_id = f"mm_rexp_{uuid.uuid4().hex[:6]}"
        work_rhs_shape = (rhs_shape[0], 1)
        graph.nodes[work_rhs_id] = LogicalNode(
            id=work_rhs_id,
            op_type="ExpandDims",
            inputs=[rhs_id],
            attributes={"axis": 1},
            shape_metadata=work_rhs_shape,
        )
        work_cot_id = f"mm_cexp_{uuid.uuid4().hex[:6]}"
        work_out_shape = (*out_shape, 1)
        graph.nodes[work_cot_id] = LogicalNode(
            id=work_cot_id,
            op_type="ExpandDims",
            inputs=[cotangent],
            attributes={"axis": len(out_shape)},
            shape_metadata=work_out_shape,
        )

    r_rank = len(work_rhs_shape)
    perm_r = (*range(r_rank - 2), r_rank - 1, r_rank - 2)
    rhs_t_shape = tuple(work_rhs_shape[p] for p in perm_r)
    rhs_t_id = f"mm_rt_{uuid.uuid4().hex[:6]}"
    graph.nodes[rhs_t_id] = LogicalNode(
        id=rhs_t_id,
        op_type="Transpose",
        inputs=[work_rhs_id],
        attributes={"axes": perm_r, "perm": perm_r},
        shape_metadata=rhs_t_shape,
    )
    raw_dl_shape = (*work_out_shape[:-1], work_lhs_shape[-1]) if work_out_shape else work_lhs_shape
    raw_dl_id = f"mm_dl_{uuid.uuid4().hex[:6]}"
    graph.nodes[raw_dl_id] = LogicalNode(
        id=raw_dl_id,
        op_type="MatMul",
        inputs=[work_cot_id, rhs_t_id],
        shape_metadata=raw_dl_shape,
    )
    if len(lhs_shape) == 1 and len(raw_dl_shape) >= 2:
        sq_dl_shape = (*raw_dl_shape[:-2], raw_dl_shape[-1])
        sq_dl_id = f"mm_dlsq_{uuid.uuid4().hex[:6]}"
        graph.nodes[sq_dl_id] = LogicalNode(
            id=sq_dl_id,
            op_type="Reshape",
            inputs=[raw_dl_id],
            attributes={"shape": sq_dl_shape},
            shape_metadata=sq_dl_shape,
        )
        raw_dl_id = sq_dl_id
        raw_dl_shape = sq_dl_shape
    d_lhs = _reduce_broadcast_grad(graph, raw_dl_id, raw_dl_shape, lhs_shape)

    l_rank = len(work_lhs_shape)
    perm_l = (*range(l_rank - 2), l_rank - 1, l_rank - 2)
    lhs_t_shape = tuple(work_lhs_shape[p] for p in perm_l)
    lhs_t_id = f"mm_lt_{uuid.uuid4().hex[:6]}"
    graph.nodes[lhs_t_id] = LogicalNode(
        id=lhs_t_id,
        op_type="Transpose",
        inputs=[work_lhs_id],
        attributes={"axes": perm_l, "perm": perm_l},
        shape_metadata=lhs_t_shape,
    )
    raw_dr_shape = (
        (*work_out_shape[:-2], work_lhs_shape[-1], work_rhs_shape[-1])
        if len(work_out_shape) >= 2
        else work_rhs_shape
    )
    raw_dr_id = f"mm_dr_{uuid.uuid4().hex[:6]}"
    graph.nodes[raw_dr_id] = LogicalNode(
        id=raw_dr_id,
        op_type="MatMul",
        inputs=[lhs_t_id, work_cot_id],
        shape_metadata=raw_dr_shape,
    )
    if len(rhs_shape) == 1 and len(raw_dr_shape) >= 2:
        sq_dr_shape = raw_dr_shape[:-1]
        sq_dr_id = f"mm_drsq_{uuid.uuid4().hex[:6]}"
        graph.nodes[sq_dr_id] = LogicalNode(
            id=sq_dr_id,
            op_type="Reshape",
            inputs=[raw_dr_id],
            attributes={"shape": sq_dr_shape},
            shape_metadata=sq_dr_shape,
        )
        raw_dr_id = sq_dr_id
        raw_dr_shape = sq_dr_shape
    d_rhs = _reduce_broadcast_grad(graph, raw_dr_id, raw_dr_shape, rhs_shape)
    return (d_lhs, d_rhs)


_ = get_active_backend()


@numpy_eager_registry.register("Concatenate")
@numpy_eager_registry.register("Concat")
def _eager_concat_variadic(
    np_mod: BackendModuleProtocol | BackendArg,
    *args: BackendArg,
    **kwargs: BackendArg,
) -> BackendArg:
    """Execute `Concatenate` / `Concat` for both sequence and variadic graph-evaluator operands.

    Args:
        np_mod: Active backend array module.
        *args: Either `([a, b, ...],)` or variadic `(a, b, ...)` array operands.
        **kwargs: Keyword attributes including `axis`.

    Returns:
        Concatenated backend array.

    """
    raw_ax = kwargs.get("axis", 0)
    ax_int = int(raw_ax) if isinstance(raw_ax, int) and not isinstance(raw_ax, bool) else 0
    seq = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else list(args)
    res: BackendArg = adapt_backend_module(np_mod).require_symbol("concatenate")(seq, axis=ax_int)
    return res


@numpy_eager_registry.register("Permute")
@numpy_eager_registry.register("Transpose")
def _eager_transpose_dims(
    np_mod: BackendModuleProtocol | BackendArg,
    x: BackendArg,
    axes: Sequence[int] | None = None,
    *args: BackendArg,
    **kwargs: BackendArg,
) -> BackendArg:
    """Execute `Permute` / `Transpose` honoring `axes`, `perm`, and `dims` attributes.

    Args:
        np_mod: Active backend array module.
        x: Input backend array.
        axes: Optional positional permutation tuple.
        *args: Additional positional operands.
        **kwargs: Keyword attributes (`axes`, `perm`, or `dims`).

    Returns:
        Permuted backend array.

    """
    _ = args
    raw = (
        axes
        if axes is not None
        else kwargs.get("axes", kwargs.get("perm", kwargs.get("dims", kwargs.get("permutation"))))
    )
    perm: tuple[int, ...] | None = (
        tuple(int(a) for a in raw if isinstance(a, int) and not isinstance(a, bool))
        if isinstance(raw, (list, tuple))
        else None
    )
    res: BackendArg = adapt_backend_module(np_mod).require_symbol("transpose")(x, axes=perm)
    return res


@numpy_eager_registry.register("Squeeze")
def _eager_squeeze_axes(
    np_mod: BackendModuleProtocol | BackendArg,
    x: BackendArg,
    axis: int | Sequence[int] | None = None,
    *args: BackendArg,
    **kwargs: BackendArg,
) -> BackendArg:
    """Execute `Squeeze` honoring both `axis` and `axes` attributes without collapsing unspecified axes.

    Args:
        np_mod: Active backend array module.
        x: Input backend array.
        axis: Optional positional or keyword squeeze axis/axes.
        *args: Additional positional operands.
        **kwargs: Keyword attributes including `axes`.

    Returns:
        Squeezed backend array.

    """
    _ = args
    raw = axis if axis is not None else kwargs.get("axes")
    norm_axis: int | tuple[int, ...] | None
    if isinstance(raw, int) and not isinstance(raw, bool):
        norm_axis = int(raw)
    elif isinstance(raw, (list, tuple)):
        norm_axis = tuple(int(a) for a in raw if isinstance(a, int) and not isinstance(a, bool))
    else:
        norm_axis = None
    res: BackendArg = adapt_backend_module(np_mod).require_symbol("squeeze")(x, axis=norm_axis)
    return res


def _normalize_eager_reduce_axis(
    axis: int | Sequence[int] | None,
    kwargs: dict[str, BackendArg],
) -> tuple[int | tuple[int, ...] | None, bool]:
    """Normalize `axis`/`axes` and `keepdims` kwargs for backend `max`/`min` reductions.

    Args:
        axis: Optional positional reduction axis or sequence of axes.
        kwargs: Keyword attributes from IR graph evaluation.

    Returns:
        Tuple `(normalized_axis, keepdims_flag)` compatible with backend `max`/`min`.

    """
    raw = axis if axis is not None else kwargs.get("axis", kwargs.get("axes"))
    norm_ax: int | tuple[int, ...] | None
    if isinstance(raw, int) and not isinstance(raw, bool):
        norm_ax = int(raw)
    elif isinstance(raw, (list, tuple)):
        norm_ax = tuple(int(a) for a in raw if isinstance(a, int) and not isinstance(a, bool))
    else:
        norm_ax = None
    keepdims = bool(kwargs.get("keepdims", False))
    return norm_ax, keepdims


@numpy_eager_registry.register("Max")
@numpy_eager_registry.register("ReduceMax")
def _eager_max_reduce(
    np_mod: BackendModuleProtocol | BackendArg,
    x: BackendArg,
    axis: int | Sequence[int] | None = None,
    *args: BackendArg,
    **kwargs: BackendArg,
) -> BackendArg:
    """Execute `Max` / `ReduceMax` converting list `axis` attributes to tuples.

    Args:
        np_mod: Active backend array module.
        x: Input backend array.
        axis: Optional positional reduction axis or sequence of axes.
        *args: Unused extra positional arguments.
        **kwargs: Keyword attributes (`axis`, `axes`, `keepdims`).

    Returns:
        Reduced maximum backend array.

    """
    _ = args
    norm_ax, keepdims = _normalize_eager_reduce_axis(axis, kwargs)
    res: BackendArg = adapt_backend_module(np_mod).require_symbol("max")(
        x, axis=norm_ax, keepdims=keepdims
    )
    return res


@numpy_eager_registry.register("Min")
@numpy_eager_registry.register("ReduceMin")
def _eager_min_reduce(
    np_mod: BackendModuleProtocol | BackendArg,
    x: BackendArg,
    axis: int | Sequence[int] | None = None,
    *args: BackendArg,
    **kwargs: BackendArg,
) -> BackendArg:
    """Execute `Min` / `ReduceMin` converting list `axis` attributes to tuples.

    Args:
        np_mod: Active backend array module.
        x: Input backend array.
        axis: Optional positional reduction axis or sequence of axes.
        *args: Unused extra positional arguments.
        **kwargs: Keyword attributes (`axis`, `axes`, `keepdims`).

    Returns:
        Reduced minimum backend array.

    """
    _ = args
    norm_ax, keepdims = _normalize_eager_reduce_axis(axis, kwargs)
    res: BackendArg = adapt_backend_module(np_mod).require_symbol("min")(
        x, axis=norm_ax, keepdims=keepdims
    )
    return res


@numpy_eager_registry.register("PutAlongAxis")
def _eager_put_along_axis(
    np_mod: BackendModuleProtocol | BackendArg,
    arr: BackendArg,
    indices: BackendArg,
    values: BackendArg,
    axis: int | None = 0,
    *args: BackendArg,
    **kwargs: BackendArg,
) -> BackendArg:
    """Execute `PutAlongAxis` functionally by copying `arr`, updating along `axis`, and returning the copy.

    Args:
        np_mod: Active backend array module.
        arr: Destination backend array.
        indices: Index array along `axis`.
        values: Replacement values array.
        axis: Target axis (`None` flattens first).
        *args: Additional positional operands.
        **kwargs: Additional keyword attributes.

    Returns:
        Updated copy of `arr`.

    """
    _ = (args, kwargs)
    mod = adapt_backend_module(np_mod)
    copied: BackendArg = mod.require_symbol("copy")(mod.require_symbol("array")(arr))
    mod.require_symbol("put_along_axis")(copied, indices, values, axis)
    return copied


@numpy_eager_registry.register("ScatterElements")
def _eager_scatter_elements(
    np_mod: BackendModuleProtocol | BackendArg,
    data: BackendArg,
    indices: BackendArg,
    updates: BackendArg,
    *args: BackendArg,
    **kwargs: BackendArg,
) -> BackendArg:
    """Execute `ScatterElements` supporting both `Take`/`Gather` and same-rank `TakeAlongAxis` adjoints.

    Args:
        np_mod: Active backend array module.
        data: Destination base array.
        indices: Scatter index array.
        updates: Update array to scatter or accumulate into `data`.
        *args: Additional positional arguments.
        **kwargs: Keyword attributes (`axis`, `reduction`).

    Returns:
        Updated copy of `data`.

    """
    _ = args
    mod = adapt_backend_module(np_mod)
    out_arr = mod.require_symbol("copy")(mod.require_symbol("array")(data))
    idx_arr = mod.require_symbol("asarray")(indices)
    upd_arr = mod.require_symbol("asarray")(updates)
    out_shp = out_arr.shape if isinstance(out_arr, ShapeProtocol) else ()
    idx_shp = idx_arr.shape if isinstance(idx_arr, ShapeProtocol) else ()
    upd_shp = upd_arr.shape if isinstance(upd_arr, ShapeProtocol) else ()
    out_rank = len(out_shp)
    idx_rank = len(idx_shp)
    raw_ax = kwargs.get("axis", 0)
    ax = int(raw_ax) if isinstance(raw_ax, int) and not isinstance(raw_ax, bool) else 0
    norm_ax = ax if ax >= 0 else out_rank + ax
    reduction = str(kwargs.get("reduction", "none")).lower()
    add_op = adapt_backend_module(mod.require_symbol("add"))
    if len(upd_shp) == out_rank + idx_rank - 1:
        slc = (
            *(slice(None) for _ in range(norm_ax)),
            idx_arr,
            *(slice(None) for _ in range(max(0, out_rank - 1 - norm_ax))),
        )
        if reduction == "add":
            add_op.require_symbol("at")(out_arr, slc, upd_arr)
        else:
            out_arr[slc] = upd_arr
        return out_arr
    coords = list(mod.require_symbol("indices")(tuple(int(s) for s in idx_shp)))
    coords[norm_ax] = idx_arr
    if reduction == "add":
        add_op.require_symbol("at")(out_arr, tuple(coords), upd_arr)
    else:
        mod.require_symbol("put_along_axis")(out_arr, idx_arr, upd_arr, norm_ax)
    return out_arr


@register_vjp("Add")
def _add_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Broadcast-reducing reverse-mode VJP rule for `Add`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Add` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        2-tuple `(d_lhs, d_rhs)` reduced over any broadcasted dimensions.

    """
    out_shape = (
        tuple(int(d) for d in node.shape_metadata if isinstance(d, int) and not isinstance(d, bool))
        if node.shape_metadata is not None
        else ()
    )
    lhs_shape = _extract_int_dims_from_meta(graph, node.inputs[0])
    rhs_shape = _extract_int_dims_from_meta(graph, node.inputs[1])
    return (
        _reduce_broadcast_grad(graph, cotangent, out_shape, lhs_shape),
        _reduce_broadcast_grad(graph, cotangent, out_shape, rhs_shape),
    )


@register_vjp("Sub")
@register_vjp("Subtract")
def _sub_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Broadcast-reducing reverse-mode VJP rule for `Sub` / `Subtract`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Sub` or `Subtract` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        2-tuple `(d_lhs, d_rhs)` reduced over any broadcasted dimensions.

    """
    out_shape = (
        tuple(int(d) for d in node.shape_metadata if isinstance(d, int) and not isinstance(d, bool))
        if node.shape_metadata is not None
        else ()
    )
    lhs_shape = _extract_int_dims_from_meta(graph, node.inputs[0])
    rhs_shape = _extract_int_dims_from_meta(graph, node.inputs[1])
    neg_id = f"sub_neg_{uuid.uuid4().hex[:6]}"
    graph.nodes[neg_id] = LogicalNode(
        id=neg_id,
        op_type="Neg",
        inputs=[cotangent],
        shape_metadata=out_shape or None,
    )
    return (
        _reduce_broadcast_grad(graph, cotangent, out_shape, lhs_shape),
        _reduce_broadcast_grad(graph, neg_id, out_shape, rhs_shape),
    )


@register_vjp("Mul")
@register_vjp("Multiply")
def _mul_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Broadcast-reducing reverse-mode VJP rule for `Mul` / `Multiply`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Mul` or `Multiply` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        2-tuple `(d_lhs, d_rhs)` reduced over any broadcasted dimensions.

    """
    out_shape = (
        tuple(int(d) for d in node.shape_metadata if isinstance(d, int) and not isinstance(d, bool))
        if node.shape_metadata is not None
        else ()
    )
    lhs_id, rhs_id = node.inputs[0], node.inputs[1]
    lhs_shape = _extract_int_dims_from_meta(graph, lhs_id)
    rhs_shape = _extract_int_dims_from_meta(graph, rhs_id)
    dl_raw = f"mul_dl_{uuid.uuid4().hex[:6]}"
    dr_raw = f"mul_dr_{uuid.uuid4().hex[:6]}"
    graph.nodes[dl_raw] = LogicalNode(
        id=dl_raw, op_type="Mul", inputs=[cotangent, rhs_id], shape_metadata=out_shape or None
    )
    graph.nodes[dr_raw] = LogicalNode(
        id=dr_raw, op_type="Mul", inputs=[cotangent, lhs_id], shape_metadata=out_shape or None
    )
    return (
        _reduce_broadcast_grad(graph, dl_raw, out_shape, lhs_shape),
        _reduce_broadcast_grad(graph, dr_raw, out_shape, rhs_shape),
    )


@register_vjp("Div")
@register_vjp("Divide")
@register_vjp("TrueDivide")
def _div_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Broadcast-reducing reverse-mode VJP rule for `Div` / `Divide` / `TrueDivide`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal division `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        2-tuple `(d_lhs, d_rhs)` reduced over any broadcasted dimensions.

    """
    out_shape = (
        tuple(int(d) for d in node.shape_metadata if isinstance(d, int) and not isinstance(d, bool))
        if node.shape_metadata is not None
        else ()
    )
    lhs_id, rhs_id = node.inputs[0], node.inputs[1]
    lhs_shape = _extract_int_dims_from_meta(graph, lhs_id)
    rhs_shape = _extract_int_dims_from_meta(graph, rhs_id)
    dl_raw = f"div_dl_{uuid.uuid4().hex[:6]}"
    rhs_sq = f"div_rsq_{uuid.uuid4().hex[:6]}"
    num_id = f"div_num_{uuid.uuid4().hex[:6]}"
    neg_num = f"div_neg_{uuid.uuid4().hex[:6]}"
    dr_raw = f"div_dr_{uuid.uuid4().hex[:6]}"
    graph.nodes[dl_raw] = LogicalNode(
        id=dl_raw, op_type="Div", inputs=[cotangent, rhs_id], shape_metadata=out_shape or None
    )
    graph.nodes[rhs_sq] = LogicalNode(
        id=rhs_sq, op_type="Mul", inputs=[rhs_id, rhs_id], shape_metadata=rhs_shape or None
    )
    graph.nodes[num_id] = LogicalNode(
        id=num_id, op_type="Mul", inputs=[cotangent, lhs_id], shape_metadata=out_shape or None
    )
    graph.nodes[neg_num] = LogicalNode(
        id=neg_num, op_type="Neg", inputs=[num_id], shape_metadata=out_shape or None
    )
    graph.nodes[dr_raw] = LogicalNode(
        id=dr_raw, op_type="Div", inputs=[neg_num, rhs_sq], shape_metadata=out_shape or None
    )
    return (
        _reduce_broadcast_grad(graph, dl_raw, out_shape, lhs_shape),
        _reduce_broadcast_grad(graph, dr_raw, out_shape, rhs_shape),
    )


@register_vjp("Where")
def _where_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP rule for 3-input `Where(condition, x, y)`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Where` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        3-tuple `(ZERO, d_x, d_y)` of analytical cotangents.

    """
    out_shape = (
        tuple(int(d) for d in node.shape_metadata if isinstance(d, int) and not isinstance(d, bool))
        if node.shape_metadata is not None
        else ()
    )
    cond_id, x_id, y_id = node.inputs[0], node.inputs[1], node.inputs[2]
    x_shape = _extract_int_dims_from_meta(graph, x_id)
    y_shape = _extract_int_dims_from_meta(graph, y_id)
    zero_id = f"wh_z_{uuid.uuid4().hex[:6]}"
    dx_raw = f"wh_dx_{uuid.uuid4().hex[:6]}"
    dy_raw = f"wh_dy_{uuid.uuid4().hex[:6]}"
    graph.nodes[zero_id] = LogicalNode(
        id=zero_id, op_type="ZerosLike", inputs=[cotangent], shape_metadata=out_shape or None
    )
    graph.nodes[dx_raw] = LogicalNode(
        id=dx_raw,
        op_type="Where",
        inputs=[cond_id, cotangent, zero_id],
        shape_metadata=out_shape or None,
    )
    graph.nodes[dy_raw] = LogicalNode(
        id=dy_raw,
        op_type="Where",
        inputs=[cond_id, zero_id, cotangent],
        shape_metadata=out_shape or None,
    )
    return (
        UnconnectedGradients.ZERO,
        _reduce_broadcast_grad(graph, dx_raw, out_shape, x_shape),
        _reduce_broadcast_grad(graph, dy_raw, out_shape, y_shape),
    )


@register_vjp("Rsqrt")
def _rsqrt_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Exact reverse-mode VJP rule for `Rsqrt` (`-0.5 * out^3 * cotangent`).

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Rsqrt` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        1-tuple containing the analytical `Rsqrt` cotangent node ID.

    """
    meta = node.shape_metadata
    c_id = f"rsq_c_{uuid.uuid4().hex[:6]}"
    sq_id = f"rsq_2_{uuid.uuid4().hex[:6]}"
    cu_id = f"rsq_3_{uuid.uuid4().hex[:6]}"
    sc_id = f"rsq_s_{uuid.uuid4().hex[:6]}"
    out_id = f"rsq_g_{uuid.uuid4().hex[:6]}"
    graph.nodes[c_id] = LogicalNode(
        id=c_id, op_type="Constant", inputs=[], attributes={"value": -0.5}, shape_metadata=()
    )
    graph.nodes[sq_id] = LogicalNode(
        id=sq_id, op_type="Mul", inputs=[node.id, node.id], shape_metadata=meta
    )
    graph.nodes[cu_id] = LogicalNode(
        id=cu_id, op_type="Mul", inputs=[sq_id, node.id], shape_metadata=meta
    )
    graph.nodes[sc_id] = LogicalNode(
        id=sc_id, op_type="Mul", inputs=[c_id, cu_id], shape_metadata=meta
    )
    graph.nodes[out_id] = LogicalNode(
        id=out_id, op_type="Mul", inputs=[cotangent, sc_id], shape_metadata=meta
    )
    return (out_id,)


@register_vjp("Erf")
def _erf_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Exact reverse-mode VJP rule for `Erf` (`(2 / sqrt(pi)) * exp(-x^2) * cotangent`).

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Erf` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        1-tuple containing the analytical `Erf` cotangent node ID.

    """
    inp_id = node.inputs[0]
    meta = node.shape_metadata
    c_id = f"erf_c_{uuid.uuid4().hex[:6]}"
    sq_id = f"erf_sq_{uuid.uuid4().hex[:6]}"
    neg_id = f"erf_ng_{uuid.uuid4().hex[:6]}"
    exp_id = f"erf_ex_{uuid.uuid4().hex[:6]}"
    drv_id = f"erf_dv_{uuid.uuid4().hex[:6]}"
    out_id = f"erf_g_{uuid.uuid4().hex[:6]}"
    graph.nodes[c_id] = LogicalNode(
        id=c_id,
        op_type="Constant",
        inputs=[],
        attributes={"value": 1.1283791670955126},
        shape_metadata=(),
    )
    graph.nodes[sq_id] = LogicalNode(
        id=sq_id, op_type="Mul", inputs=[inp_id, inp_id], shape_metadata=meta
    )
    graph.nodes[neg_id] = LogicalNode(id=neg_id, op_type="Neg", inputs=[sq_id], shape_metadata=meta)
    graph.nodes[exp_id] = LogicalNode(
        id=exp_id, op_type="Exp", inputs=[neg_id], shape_metadata=meta
    )
    graph.nodes[drv_id] = LogicalNode(
        id=drv_id, op_type="Mul", inputs=[c_id, exp_id], shape_metadata=meta
    )
    graph.nodes[out_id] = LogicalNode(
        id=out_id, op_type="Mul", inputs=[cotangent, drv_id], shape_metadata=meta
    )
    return (out_id,)


@register_vjp("Sum")
@register_vjp("ReduceSum")
def _sum_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Exact reverse-mode VJP rule for `Sum` / `ReduceSum` expanding and broadcasting `cotangent` to `inp_shape`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Sum` or `ReduceSum` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        1-tuple containing the input-shaped cotangent node ID.

    """
    inp_id = node.inputs[0]
    inp_shape = _extract_int_dims_from_meta(graph, inp_id)
    if not inp_shape:
        return (cotangent,)
    keepdims = bool(node.attributes.get("keepdims", False))
    raw_ax = node.attributes.get("axis", node.attributes.get("axes"))
    norm_axes: list[int]
    if raw_ax is None:
        norm_axes = list(range(len(inp_shape)))
    elif isinstance(raw_ax, int) and not isinstance(raw_ax, bool):
        norm_axes = [raw_ax if raw_ax >= 0 else len(inp_shape) + raw_ax]
    elif isinstance(raw_ax, (list, tuple)):
        norm_axes = [
            int(a) if int(a) >= 0 else len(inp_shape) + int(a)
            for a in raw_ax
            if isinstance(a, int) and not isinstance(a, bool)
        ]
    else:
        norm_axes = list(range(len(inp_shape)))
    kept_shape = tuple(1 if i in set(norm_axes) else d for i, d in enumerate(inp_shape))
    cot_exp = cotangent
    if not keepdims:
        cot_exp = f"sum_ce_{uuid.uuid4().hex[:6]}"
        graph.nodes[cot_exp] = LogicalNode(
            id=cot_exp,
            op_type="Reshape",
            inputs=[cotangent],
            attributes={"shape": kept_shape},
            shape_metadata=kept_shape,
        )
    z_const = f"sum_zc_{uuid.uuid4().hex[:6]}"
    z_inp = f"sum_zi_{uuid.uuid4().hex[:6]}"
    out_id = f"sum_g_{uuid.uuid4().hex[:6]}"
    graph.nodes[z_const] = LogicalNode(
        id=z_const, op_type="Constant", inputs=[], attributes={"value": 0.0}, shape_metadata=()
    )
    graph.nodes[z_inp] = LogicalNode(
        id=z_inp, op_type="Mul", inputs=[inp_id, z_const], shape_metadata=inp_shape
    )
    graph.nodes[out_id] = LogicalNode(
        id=out_id, op_type="Add", inputs=[z_inp, cot_exp], shape_metadata=inp_shape
    )
    return (out_id,)


@register_vjp("Max")
@register_vjp("Min")
def _reduce_extrema_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP rule for unary `Max` / `Min` reductions distributing cotangents across ties.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Max` or `Min` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        1-tuple containing the input-shaped subgradient node ID.

    """
    inp_id = node.inputs[0]
    inp_shape = _extract_int_dims_from_meta(graph, inp_id)
    keepdims = bool(node.attributes.get("keepdims", False))
    raw_ax = node.attributes.get("axis")
    norm_axes: list[int]
    if raw_ax is None:
        norm_axes = list(range(len(inp_shape)))
    elif isinstance(raw_ax, int) and not isinstance(raw_ax, bool):
        norm_axes = [raw_ax if raw_ax >= 0 else len(inp_shape) + raw_ax]
    elif isinstance(raw_ax, (list, tuple)):
        norm_axes = [
            int(a) if int(a) >= 0 else len(inp_shape) + int(a)
            for a in raw_ax
            if isinstance(a, int) and not isinstance(a, bool)
        ]
    else:
        norm_axes = []
    kept_shape = tuple(1 if i in set(norm_axes) else d for i, d in enumerate(inp_shape))
    out_exp = node.id
    cot_exp = cotangent
    if not keepdims and inp_shape:
        out_exp = f"ext_oe_{uuid.uuid4().hex[:6]}"
        cot_exp = f"ext_ce_{uuid.uuid4().hex[:6]}"
        graph.nodes[out_exp] = LogicalNode(
            id=out_exp,
            op_type="Reshape",
            inputs=[node.id],
            attributes={"shape": kept_shape},
            shape_metadata=kept_shape,
        )
        graph.nodes[cot_exp] = LogicalNode(
            id=cot_exp,
            op_type="Reshape",
            inputs=[cotangent],
            attributes={"shape": kept_shape},
            shape_metadata=kept_shape,
        )
    eq_id = f"ext_eq_{uuid.uuid4().hex[:6]}"
    msk_id = f"ext_mk_{uuid.uuid4().hex[:6]}"
    cnt_id = f"ext_ct_{uuid.uuid4().hex[:6]}"
    nrm_id = f"ext_nm_{uuid.uuid4().hex[:6]}"
    out_id = f"ext_g_{uuid.uuid4().hex[:6]}"
    graph.nodes[eq_id] = LogicalNode(
        id=eq_id, op_type="Equal", inputs=[inp_id, out_exp], shape_metadata=inp_shape or None
    )
    graph.nodes[msk_id] = LogicalNode(
        id=msk_id,
        op_type="Cast",
        inputs=[eq_id],
        attributes={"dtype": "float32"},
        shape_metadata=inp_shape or None,
    )
    graph.nodes[cnt_id] = LogicalNode(
        id=cnt_id,
        op_type="Sum",
        inputs=[msk_id],
        attributes={"axis": tuple(norm_axes) if norm_axes else None, "keepdims": True},
        shape_metadata=kept_shape or None,
    )
    graph.nodes[nrm_id] = LogicalNode(
        id=nrm_id, op_type="Div", inputs=[msk_id, cnt_id], shape_metadata=inp_shape or None
    )
    graph.nodes[out_id] = LogicalNode(
        id=out_id, op_type="Mul", inputs=[cot_exp, nrm_id], shape_metadata=inp_shape or None
    )
    return (out_id,)


@register_vjp("Reshape")
def _reshape_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP rule for `Reshape` restoring `cotangent` to the primal input shape.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Reshape` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        1-tuple containing the reshaped cotangent node ID.

    """
    inp_shape = _extract_int_dims_from_meta(graph, node.inputs[0])
    out_id = f"rsh_vjp_{uuid.uuid4().hex[:6]}"
    graph.nodes[out_id] = LogicalNode(
        id=out_id,
        op_type="Reshape",
        inputs=[cotangent],
        attributes={"shape": inp_shape},
        shape_metadata=inp_shape,
    )
    return (out_id,)


@register_vjp("BitwiseAnd")
@register_vjp("BitwiseOr")
@register_vjp("BitwiseXor")
@register_vjp("FloorDivide")
@register_vjp("LeftShift")
@register_vjp("RightShift")
def _discrete_zero_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Zero reverse-mode VJP rule for discrete piecewise-constant integer/bitwise operations.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal discrete `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        Tuple of `UnconnectedGradients.ZERO` matching `len(node.inputs)`.

    """
    _ = (graph, cotangent)
    return tuple(UnconnectedGradients.ZERO for _ in node.inputs)


@register_vjp("Concatenate")
@register_vjp("Concat")
def _concat_vjp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Reverse-mode VJP rule for N-ary `Concatenate` / `Concat` slicing `cotangent` along `axis`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Concatenate` or `Concat` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        Tuple of sliced cotangent node IDs matching each input's shape along `axis`.

    """
    raw_ax = node.attributes.get("axis", 0)
    ax_val = int(raw_ax) if isinstance(raw_ax, int) and not isinstance(raw_ax, bool) else 0
    grads: list[str | UnconnectedGradients] = []
    offset = 0
    for inp_id in node.inputs:
        inp_shape = _extract_int_dims_from_meta(graph, inp_id)
        norm_ax = ax_val if ax_val >= 0 else len(inp_shape) + ax_val
        seg_len = inp_shape[norm_ax]
        sl_id = f"cat_vjp_{uuid.uuid4().hex[:6]}"
        graph.nodes[sl_id] = LogicalNode(
            id=sl_id,
            op_type="Slice",
            inputs=[cotangent],
            attributes={
                "starts": [offset],
                "ends": [offset + seg_len],
                "axes": [norm_ax],
                "steps": [1],
            },
            shape_metadata=inp_shape,
        )
        grads.append(sl_id)
        offset += seg_len
    return tuple(grads)


@register_jvp("Concatenate")
@register_jvp("Concat")
def _concat_jvp_rule(
    graph: LogicalGraph,
    node: LogicalNode,
    tangents: Sequence[str] | str,
) -> str:
    """Forward-mode JVP rule for N-ary `Concatenate` / `Concat`.

    Args:
        graph: Target forward-mode `LogicalGraph`.
        node: Primal `Concatenate` or `Concat` `LogicalNode`.
        tangents: Incoming tangent node IDs for each concatenated input.

    Returns:
        Concatenated tangent node ID.

    """
    tan_list = [tangents] if isinstance(tangents, str) else list(tangents)
    out_id = f"cat_jvp_{uuid.uuid4().hex[:6]}"
    graph.nodes[out_id] = LogicalNode(
        id=out_id,
        op_type="Concatenate",
        inputs=tan_list,
        attributes=dict(node.attributes),
        shape_metadata=node.shape_metadata,
    )
    return out_id


def eval(*args: PyTree) -> None:
    """Evaluate one or more `array` or `PyTree` objects.

    Args:
        *args: Arrays or nested PyTree structures of arrays to evaluate.

    """
    if not tracing.global_tracing_state.is_tracing or not tracing.global_tracing_state.active_graph:
        return None
    from zero_mlx.utils import tree_flatten

    graph = tracing.global_tracing_state.active_graph
    if graph.inputs:
        return None
    flat = tree_flatten(list(args))
    proxy_leaves: list[tuple[array, ProxyTensor]] = [
        (leaf, leaf._tensor.data)
        for _, leaf in (flat if isinstance(flat, list) else [])
        if isinstance(leaf, array) and isinstance(leaf._tensor.data, ProxyTensor)
    ]
    if proxy_leaves:
        graph.outputs = list({node.id for _, node in proxy_leaves})
        results = evaluate_graph(graph, {})
        for leaf, node in proxy_leaves:
            leaf._tensor._data = results.get(node.id, node)
    return None


def async_eval(*args: PyTree) -> None:
    """Asynchronously evaluate one or more `array` or `PyTree` objects.

    Args:
        *args: Arrays or nested PyTree structures of arrays to evaluate.

    """
    eval(*args)


def _is_differentiable_dtype(dt: DType) -> bool:
    """Check whether `dt` is a floating-point or complex differentiable `DType`.

    Args:
        dt: Candidate MLX `DType`.

    Returns:
        `True` if `dt` is float, bfloat, or complex; `False` otherwise.

    """
    return dt.value.startswith(("float", "bfloat", "complex"))


def _zeros_matching(template: array) -> array:
    """Construct a zero `array` with the exact shape and `DType` of `template`.

    Args:
        template: Reference `array` whose shape and `DType` are matched.

    Returns:
        Zero-filled `array` matching `template`.

    """
    import zero_mlx.ops as _ops

    return _ops.zeros_like(template)


def _align_tangent_to_template(grad_arr: array, template: array) -> array:
    """Align a computed gradient or tangent `array` to `template`'s shape and `DType`.

    Args:
        grad_arr: Raw gradient or tangent `array` returned by compiler autodiff.
        template: Primal or output `array` defining target shape and `DType`.

    Returns:
        Shape- and dtype-aligned `array`.

    """
    import zero_mlx.ops as _ops

    casted = grad_arr.astype(template.dtype) if grad_arr.dtype != template.dtype else grad_arr
    if casted.shape == template.shape:
        return casted
    if casted.ndim == 0 and template.ndim > 0:
        return _ops.broadcast_to(casted, template.shape)
    if casted.ndim >= template.ndim:
        extra_rank = casted.ndim - template.ndim
        red_axes: list[int] = list(range(extra_rank))
        for idx, t_dim in enumerate(template.shape):
            if t_dim == 1 and casted.shape[extra_rank + idx] > 1:
                red_axes.append(extra_rank + idx)
        if red_axes:
            casted = _ops.sum(casted, axis=tuple(red_axes), keepdims=False).astype(template.dtype)
            if casted.shape == template.shape:
                return casted
    return casted.reshape(template.shape)


def _primal_leaf_to_array(val: PrimalTree | OpValue, dtype: DType, op_name: str) -> array:
    """Convert a single compiler `PrimalTree` or `OpValue` leaf into a `zero_mlx.array`.

    Args:
        val: Compiler tensor, backend buffer, or scalar value.
        dtype: Target MLX `DType`.
        op_name: Operation name for boundary diagnostics.

    Returns:
        Wrapped `zero_mlx.array`.

    """
    if isinstance(val, Tensor):
        return array(val, dtype=dtype)
    if isinstance(val, ShapeProtocol):
        return array(ensure_tensor(val), dtype=dtype)
    if isinstance(val, (int, float, bool, complex)):
        return array(val, dtype=dtype)
    raise raise_mlx_boundary(
        Err(
            TensorNarrowingFault(
                operation=op_name,
                expected="Tensor | ShapeProtocol | Scalar",
                actual_type=describe_type_name(val),
            )
        )
    )


def _primal_seq_to_arrays(
    raw: PrimalTree | OpValue,
    templates: Sequence[array],
    op_name: str,
) -> list[array]:
    """Unpack a single or sequence `PrimalTree` result against `templates` into `list[array]`.

    Args:
        raw: Single leaf or sequence of leaves returned by `ml_switcheroo_compiler.grad`.
        templates: Ordered reference `array`s defining target shapes and `DType`s.
        op_name: Operation name for boundary diagnostics.

    Returns:
        List of aligned `zero_mlx.array` objects matching `templates`.

    """
    if isinstance(raw, (tuple, list)) and len(raw) == len(templates):
        return [
            _align_tangent_to_template(_primal_leaf_to_array(item, tmpl.dtype, op_name), tmpl)
            for item, tmpl in zip(raw, templates, strict=False)
        ]
    first_tmpl = templates[0]
    return [
        _align_tangent_to_template(
            _primal_leaf_to_array(raw, first_tmpl.dtype, op_name), first_tmpl
        )
    ]


def _narrow_vng_pair(raw: OpValue) -> tuple[OpValue, OpValue]:
    """Narrow a `(value, grads)` pair returned by `cgrad.value_and_grad`.

    Args:
        raw: `OpValue` returned by `cgrad.value_and_grad(...)(*args)`.

    Returns:
        Two-element tuple `(raw_val, raw_grads)`.

    """
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return raw[0], raw[1]
    raise raise_mlx_boundary(
        Err(
            TensorNarrowingFault(
                operation="value_and_grad",
                expected="tuple[OpValue, PrimalTree]",
                actual_type=describe_type_name(raw),
            )
        )
    )


def _unwrap_proven_ad(
    res: Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]],
) -> ProvenGraph[AcyclicSortedPhase]:
    """Unwrap `Ok(ProvenGraph)` from `grad_proven` / `jvp_proven` or raise `ValueError`.

    Args:
        res: `Result` returned by `grad_proven` or `jvp_proven`.

    Returns:
        Certified `ProvenGraph[AcyclicSortedPhase]`.

    Raises:
        ValueError: If `res` is `Err(AutodiffFault)`.

    """
    if isinstance(res, Err):
        raise ValueError(res.error.reason)
    return res.value


def _prove_dag_or_raise(graph: LogicalGraph, node_type: str) -> ProvenGraph[AcyclicSortedPhase]:
    """Certify `graph` with `prove_acyclic_sorted` or raise a boundary `RuntimeError`.

    Args:
        graph: Candidate `LogicalGraph` to verify acyclic and topologically sort.
        node_type: Operation context label (`'mx.compile'`, `'mx.vmap'`).

    Returns:
        Certified `ProvenGraph[AcyclicSortedPhase]`.

    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        raise raise_mlx_boundary(
            Err(
                UpstreamCompilerFault(
                    FrontendLiftFault(
                        source_span=None,
                        node_type=node_type,
                        reason=f"{node_type} graph failed DAG verification: {acyclic_res.error}",
                    )
                )
            )
        )
    return acyclic_res.value


def _ensure_outer_node_id(arr: array, active_graph: LogicalGraph, prefix: str) -> str:
    """Return `arr`'s `ProxyTensor` node ID in `active_graph`, emitting a `Constant` node if concrete.

    Args:
        arr: Input `array` in an active tracing context.
        active_graph: Active outer `LogicalGraph`.
        prefix: Node ID prefix for materialized constants.

    Returns:
        Node identifier present in `active_graph`.

    """
    if isinstance(arr._tensor.data, ProxyTensor):
        return str(arr._tensor.data.id)
    cid = f"{prefix}_const_{uuid.uuid4().hex[:6]}"
    c_node = LogicalNode(
        id=cid,
        op_type="Constant",
        inputs=[],
        attributes={"value": ensure_attr_val(arr.tolist()), "dtype": arr.dtype.value},
        shape_metadata=tuple(int(d) if isinstance(d, int) else str(d) for d in arr._tensor.shape),
    )
    active_graph.nodes[cid] = c_node
    return cid


def _register_symbolic_input(graph: LogicalGraph, node_id: str, template: array) -> array:
    """Register an `Input` node in `graph` matching `template` and return its proxy `array`.

    Args:
        graph: Target `LogicalGraph` under construction.
        node_id: Unique input node identifier.
        template: Reference `array` defining shape and dtype.

    Returns:
        `ProxyTensor`-backed `array` bound to `node_id`.

    """
    raw_shape: tuple[int | str, ...] = tuple(
        int(d) if isinstance(d, int) else str(d) for d in template._tensor.shape
    )
    sw_dt = to_switcheroo_dtype(template.dtype)
    node = LogicalNode(
        id=node_id,
        op_type="Input",
        inputs=[],
        attributes={"dtype": template.dtype.value},
        shape_metadata=raw_shape,
    )
    graph.nodes[node_id] = node
    graph.inputs.append(node_id)
    graph.input_specs[node_id] = TensorSpec(
        dtype=IrDType(sw_dt.value),
        shape=TensorShape(raw_shape),
    )
    proxy = ProxyTensor(id=node_id, shape=raw_shape, dtype=template.dtype.value)
    return array(Tensor(proxy, TensorConfig(raw_shape, sw_dt)), dtype=template.dtype)


def _inline_proven_ad_graph(
    proven_ad: ProvenGraph[AcyclicSortedPhase],
    outer_graph: LogicalGraph,
    id_map: dict[str, str],
    templates: Sequence[array],
    prefix: str,
) -> list[array]:
    """Inline a `ProvenGraph[AcyclicSortedPhase]` autodiff graph into `outer_graph`.

    Args:
        proven_ad: Certified reverse- or forward-mode autodiff `ProvenGraph`.
        outer_graph: Active outer `LogicalGraph` receiving cloned nodes.
        id_map: Mapping from `proven_ad` `Input` node IDs to `outer_graph` node IDs.
        templates: Reference `array`s defining expected output shapes and `DType`s.
        prefix: Unique prefix for inlined node identifiers.

    Returns:
        List of `ProxyTensor`-backed `array`s wired into `outer_graph`.

    """
    ad_graph = proven_ad.graph
    local_map: dict[str, str] = dict(id_map)
    for node in ad_graph.nodes.values():
        if node.op_type == "Input" and node.id in local_map:
            continue
        new_id = f"{prefix}_{uuid.uuid4().hex[:6]}_{node.id}"
        local_map[node.id] = new_id
        cloned = LogicalNode(
            id=new_id,
            op_type=node.op_type,
            inputs=[local_map.get(inp, inp) for inp in node.inputs],
            attributes=dict(node.attributes),
            shape_metadata=tuple(node.shape_metadata) if node.shape_metadata is not None else None,
            subgraphs=dict(node.subgraphs),
        )
        outer_graph.nodes[new_id] = cloned

    results: list[array] = []
    for out_id, tmpl in zip(ad_graph.outputs, templates, strict=False):
        mapped_id = local_map.get(out_id, out_id)
        out_node = ad_graph.nodes.get(out_id)
        meta_shape: tuple[int | str, ...] = (
            tuple(int(d) if isinstance(d, int) else str(d) for d in out_node.shape_metadata)
            if out_node is not None and out_node.shape_metadata
            else tuple(int(d) if isinstance(d, int) else str(d) for d in tmpl._tensor.shape)
        )
        sw_dt = to_switcheroo_dtype(tmpl.dtype)
        raw_arr = array(
            Tensor(
                ProxyTensor(id=mapped_id, shape=meta_shape, dtype=tmpl.dtype.value),
                TensorConfig(meta_shape, sw_dt),
            ),
            dtype=tmpl.dtype,
        )
        results.append(_align_tangent_to_template(raw_arr, tmpl))
    return results


def _reverse_ad_scalar(
    objective: Callable[[Sequence[array]], array],
    primals: Sequence[array],
) -> tuple[array, list[array]]:
    """Compute scalar objective value and analytical gradients wrt `primals` in eager or AoT mode.

    Args:
        objective: Scalar-valued callable mapping `Sequence[array]` to a 0-D `array`.
        primals: Ordered primal `array`s to differentiate with respect to.

    Returns:
        Pair `(scalar_value, primal_gradients)` matching `primals`.

    Raises:
        ValueError: If `objective` returns a non-scalar (`ndim != 0`) `array`.

    """
    diff_indices: list[int] = [
        idx for idx, p in enumerate(primals) if _is_differentiable_dtype(p.dtype)
    ]
    if not diff_indices:
        val_only = objective(primals)
        if val_only.ndim != 0:
            raise ValueError(
                f"grad requires a scalar-valued function, but got output with shape {val_only.shape}"
            )
        return val_only, [_zeros_matching(p) for p in primals]

    diff_primals: list[array] = [primals[idx] for idx in diff_indices]
    in_trace = (
        not _compiler_config.eager_mode
        or tracing.global_tracing_state.is_tracing
        or any(isinstance(p._tensor.data, ProxyTensor) for p in diff_primals)
    )
    if in_trace and tracing.global_tracing_state.active_graph is not None:
        outer_graph = tracing.global_tracing_state.active_graph
        primal_val = objective(primals)
        if primal_val.ndim != 0:
            raise ValueError(
                f"grad requires a scalar-valued function, but got output with shape {primal_val.shape}"
            )
        outer_primal_ids = [
            _ensure_outer_node_id(p, outer_graph, f"grad_p{i}") for i, p in enumerate(diff_primals)
        ]
        with ConfigContext(eager_mode=False), TracerSession("mlx_grad_fwd") as child_sess:
            wrt_ids: list[str] = []
            sym_diff: list[array] = []
            for i, p in enumerate(diff_primals):
                pid = f"wrt_{i}"
                wrt_ids.append(pid)
                sym_diff.append(_register_symbolic_input(child_sess.graph, pid, p))
            full_sym = list(primals)
            for slot_pos, orig_idx in enumerate(diff_indices):
                full_sym[orig_idx] = sym_diff[slot_pos]
            sym_loss = objective(full_sym)
            loss_id = _ensure_outer_node_id(sym_loss, child_sess.graph, "loss")
            child_sess.graph.outputs = [loss_id]
        proven_ad = _unwrap_proven_ad(grad_proven(child_sess.graph, wrt_ids, loss_id))
        id_map = dict(zip(wrt_ids, outer_primal_ids, strict=False))
        diff_grads = _inline_proven_ad_graph(
            proven_ad,
            outer_graph,
            id_map,
            diff_primals,
            "grad",
        )
    else:
        val_dt_box: list[DType] = [float32]

        def _compiler_obj(*t_args: OpValue) -> OpValue:
            """Adapter bridging compiler `Tensor` arguments to `objective`.

            Args:
                *t_args: Compiler `Tensor` inputs for `diff_primals`.

            Returns:
                Scalar output compiler `Tensor`.

            """
            cur_primals = list(primals)
            for slot_pos, t_in in enumerate(t_args):
                orig_idx = diff_indices[slot_pos]
                orig_p = primals[orig_idx]
                cur_primals[orig_idx] = array(
                    require_tensor(t_in, op_name="grad_primal"),
                    dtype=orig_p.dtype,
                )
            loss_arr = objective(cur_primals)
            if loss_arr.ndim != 0:
                raise ValueError(
                    f"grad requires a scalar-valued function, but got output with shape {loss_arr.shape}"
                )
            val_dt_box[0] = loss_arr.dtype
            return loss_arr._tensor

        argnums_opt: int | tuple[int, ...] = (
            tuple(range(len(diff_primals))) if len(diff_primals) > 1 else 0
        )
        c_vng = cgrad.value_and_grad(_compiler_obj, cgrad.GradOptions(argnums=argnums_opt))
        raw_val, raw_grads = _narrow_vng_pair(c_vng(*(p._tensor for p in diff_primals)))
        primal_val = _primal_leaf_to_array(raw_val, val_dt_box[0], "value_and_grad")
        diff_grads = _primal_seq_to_arrays(raw_grads, diff_primals, "value_and_grad")

    all_grads: list[array] = [_zeros_matching(p) for p in primals]
    for slot_pos, orig_idx in enumerate(diff_indices):
        all_grads[orig_idx] = diff_grads[slot_pos]
    return primal_val, all_grads


def grad(
    fun: ArrayFnInput,
    argnums: int | Sequence[int] | None = None,
    argnames: str | Sequence[str] = (),
) -> GradFn:
    """Return a function that computes the gradient of scalar-valued `fun`.

    Args:
        fun: Function returning a scalar `array`.
        argnums: Positional argument index or indices to differentiate with respect to.
        argnames: Keyword argument name(s) to differentiate with respect to.

    Returns:
        Callable computing the gradient(s) of `fun`.

    """
    vng = value_and_grad(fun, argnums=argnums, argnames=argnames)

    def _grad_fn(*args: ArrayInput, **kwargs: ArrayInput) -> GradOutput:
        """Compute gradients at `(*args, **kwargs)`.

        Args:
            *args: Positional arguments to `fun`.
            **kwargs: Keyword arguments to `fun`.

        Returns:
            Computed gradient `array`, tuple of `array`, or dict of `array`.

        """
        _, grads = vng(*args, **kwargs)
        return grads

    return _grad_fn


def value_and_grad(
    fun: ArrayFnInput,
    argnums: int | Sequence[int] | None = None,
    argnames: str | Sequence[str] = (),
) -> ValueAndGradFn:
    """Return a function that computes both the value and gradient of `fun`.

    Args:
        fun: Scalar-valued function to differentiate.
        argnums: Positional argument index or sequence of indices.
        argnames: Keyword argument name or sequence of names.

    Returns:
        Callable returning `(value, gradients)`.

    """
    names_tuple: tuple[str, ...] = (argnames,) if isinstance(argnames, str) else tuple(argnames)
    target_fun: ArrayFnInput = fun

    def _vng_fn(*args: ArrayInput, **kwargs: ArrayInput) -> tuple[array, GradOutput]:
        """Evaluate `fun` and its gradients at `(*args, **kwargs)`.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            Tuple of `(value, grads)`.

        Raises:
            ValueError: If `fun` does not return a scalar (0-D) `array`.

        """
        arr_args: list[array] = [_as_array(a) for a in args]
        arr_kwargs: dict[str, array] = {k: _as_array(v) for k, v in kwargs.items()}

        if (
            isinstance(target_fun, CustomFunction)
            and target_fun._vjp_fun is not None
            and not names_tuple
            and (argnums is None or isinstance(argnums, int))
        ):
            val_c: array = _as_array(target_fun(*arr_args, **arr_kwargs))
            if val_c.ndim != 0:
                raise ValueError(
                    f"grad requires a scalar-valued function, but got output with shape {val_c.shape}"
                )
            cotan = array(1.0, dtype=val_c.dtype)
            vjp_out = _as_array(target_fun._vjp_fun(*arr_args, cotan, val_c, **arr_kwargs))
            return val_c, vjp_out

        pos_indices: tuple[int, ...]
        if names_tuple:
            pos_indices = (
                ()
                if argnums is None
                else ((argnums,) if isinstance(argnums, int) else tuple(argnums))
            )
        else:
            eff_pos = 0 if argnums is None else argnums
            pos_indices = (eff_pos,) if isinstance(eff_pos, int) else tuple(eff_pos)

        selected_primals: list[array] = [arr_args[idx] for idx in pos_indices] + [
            arr_kwargs[k_name] for k_name in names_tuple
        ]

        def _objective(cur_selected: Sequence[array]) -> array:
            """Evaluate `target_fun` with `cur_selected` substituted at target slots.

            Args:
                cur_selected: Current primal `array`s for `pos_indices` and `names_tuple`.

            Returns:
                Output `array` of `target_fun`.

            """
            call_args = list(arr_args)
            call_kwargs = dict(arr_kwargs)
            for offset, p_idx in enumerate(pos_indices):
                call_args[p_idx] = cur_selected[offset]
            base = len(pos_indices)
            for k_off, k_name in enumerate(names_tuple):
                call_kwargs[k_name] = cur_selected[base + k_off]
            return _as_array(target_fun(*call_args, **call_kwargs))

        val, all_grads = _reverse_ad_scalar(_objective, selected_primals)
        pos_grads_list = all_grads[: len(pos_indices)]
        kw_grads: dict[str, array] = {
            k_name: all_grads[len(pos_indices) + k_off] for k_off, k_name in enumerate(names_tuple)
        }

        if names_tuple:
            if argnums is None:
                return val, kw_grads
            pos_part: array | tuple[array, ...] = (
                pos_grads_list[0] if isinstance(argnums, int) else tuple(pos_grads_list)
            )
            return val, (pos_part, kw_grads)

        if argnums is None or isinstance(argnums, int):
            return val, pos_grads_list[0]
        return val, tuple(pos_grads_list)

    return _vng_fn


def vjp(
    fun: DiffFnInput,
    primals: Sequence[ArrayInput],
    cotangents: Sequence[ArrayInput],
) -> tuple[list[array], list[array]]:
    """Compute the vector-Jacobian product of `fun` at `primals` with `cotangents`.

    Args:
        fun: Differentiable function.
        primals: Sequence of primal input arrays.
        cotangents: Sequence of cotangent arrays matching outputs.

    Returns:
        Tuple `(outputs, vjp_grads)`.

    """
    target_fun: DiffFnInput = fun
    arr_primals: list[array] = [_as_array(p) for p in primals]
    arr_cotangents: list[array] = [_as_array(c) for c in cotangents]

    if isinstance(fun, CustomFunction) and fun._vjp_fun is not None:
        raw_out_c = target_fun(*arr_primals)
        outs_c: list[array] = (
            [_as_array(o) for o in raw_out_c]
            if isinstance(raw_out_c, (list, tuple))
            else [_as_array(raw_out_c)]
        )
        vjp_custom = fun._vjp_fun(*arr_primals, *arr_cotangents, *outs_c)
        return outs_c, [_as_array(vjp_custom)]

    in_trace = (
        not _compiler_config.eager_mode
        or tracing.global_tracing_state.is_tracing
        or any(isinstance(p._tensor.data, ProxyTensor) for p in arr_primals)
        or any(isinstance(c._tensor.data, ProxyTensor) for c in arr_cotangents)
    )
    if in_trace and tracing.global_tracing_state.active_graph is not None:
        outer_graph = tracing.global_tracing_state.active_graph
        raw_out_t = target_fun(*arr_primals)
        outs_t: list[array] = (
            [_as_array(o) for o in raw_out_t]
            if isinstance(raw_out_t, (list, tuple))
            else [_as_array(raw_out_t)]
        )
        outer_p_ids = [
            _ensure_outer_node_id(p, outer_graph, f"vjp_p{i}") for i, p in enumerate(arr_primals)
        ]
        outer_c_ids = [
            _ensure_outer_node_id(c, outer_graph, f"vjp_c{i}") for i, c in enumerate(arr_cotangents)
        ]
        with ConfigContext(eager_mode=False), TracerSession("mlx_vjp_fwd") as child_sess:
            p_ids: list[str] = []
            sym_p: list[array] = []
            for i, p in enumerate(arr_primals):
                pid = f"p_{i}"
                p_ids.append(pid)
                sym_p.append(_register_symbolic_input(child_sess.graph, pid, p))
            sym_raw = target_fun(*sym_p)
            sym_outs: list[array] = (
                [_as_array(o) for o in sym_raw]
                if isinstance(sym_raw, (list, tuple))
                else [_as_array(sym_raw)]
            )
            out_ids: list[str] = []
            cot_ids: list[str] = []
            for j, (s_out, c_arr) in enumerate(zip(sym_outs, arr_cotangents, strict=False)):
                oid = _ensure_outer_node_id(s_out, child_sess.graph, f"vjp_y{j}")
                out_ids.append(oid)
                cid = f"cot_{j}"
                cot_ids.append(cid)
                _ = _register_symbolic_input(child_sess.graph, cid, c_arr)
            child_sess.graph.outputs = list(out_ids)
        proven_vjp = _unwrap_proven_ad(
            grad_proven(child_sess.graph, p_ids, out_ids, cotangent_id=cot_ids)
        )
        id_map = {
            **dict(zip(p_ids, outer_p_ids, strict=False)),
            **dict(zip(cot_ids, outer_c_ids, strict=False)),
        }
        grads_t = _inline_proven_ad_graph(proven_vjp, outer_graph, id_map, arr_primals, "vjp")
        return outs_t, grads_t

    out_templates: list[array] = []

    def _compiler_vjp_fn(*t_primals: OpValue) -> PrimalTree:
        """Bridge compiler `Tensor` primals into `target_fun` for `cgrad.vjp`.

        Args:
            *t_primals: Compiler `Tensor` primal arguments.

        Returns:
            Single output `Tensor` or tuple of output `Tensor`s.

        """
        mlx_in = [
            array(require_tensor(tp, op_name="vjp_primal"), dtype=orig.dtype)
            for tp, orig in zip(t_primals, arr_primals, strict=False)
        ]
        res = target_fun(*mlx_in)
        res_list: list[array] = (
            [_as_array(o) for o in res] if isinstance(res, (list, tuple)) else [_as_array(res)]
        )
        if not out_templates:
            out_templates.extend(res_list)
        if len(res_list) == 1:
            return res_list[0]._tensor
        return tuple(r._tensor for r in res_list)

    raw_outs, vjp_pullback = cgrad.vjp(_compiler_vjp_fn, *(p._tensor for p in arr_primals))
    cot_arg: PrimalTree = (
        arr_cotangents[0]._tensor
        if len(arr_cotangents) == 1
        else tuple(c._tensor for c in arr_cotangents)
    )
    raw_grads = vjp_pullback(cot_arg)
    outs = _primal_seq_to_arrays(raw_outs, out_templates, "vjp_out")
    vjp_grads = _primal_seq_to_arrays(raw_grads, arr_primals, "vjp_grad")
    return outs, vjp_grads


def jvp(
    fun: DiffFnInput,
    primals: Sequence[ArrayInput],
    tangents: Sequence[ArrayInput],
) -> tuple[list[array], list[array]]:
    """Compute the Jacobian-vector product of `fun` at `primals` along `tangents`.

    Args:
        fun: Differentiable function.
        primals: Sequence of primal input arrays.
        tangents: Sequence of tangent vectors matching `primals`.

    Returns:
        Tuple `(outputs, jvp_tangents)`.

    """
    target_fun: DiffFnInput = fun
    arr_primals: list[array] = [_as_array(p) for p in primals]
    arr_tangents: list[array] = [_as_array(t) for t in tangents]

    if isinstance(fun, CustomFunction) and fun._jvp_fun is not None:
        raw_out_c = target_fun(*arr_primals)
        outs_c: list[array] = (
            [_as_array(o) for o in raw_out_c]
            if isinstance(raw_out_c, (list, tuple))
            else [_as_array(raw_out_c)]
        )
        jvp_custom = fun._jvp_fun(*arr_primals, *arr_tangents)
        return outs_c, [_as_array(jvp_custom)]

    in_trace = (
        not _compiler_config.eager_mode
        or tracing.global_tracing_state.is_tracing
        or any(isinstance(p._tensor.data, ProxyTensor) for p in arr_primals)
        or any(isinstance(t._tensor.data, ProxyTensor) for t in arr_tangents)
    )
    if in_trace and tracing.global_tracing_state.active_graph is not None:
        outer_graph = tracing.global_tracing_state.active_graph
        raw_out_t = target_fun(*arr_primals)
        outs_t: list[array] = (
            [_as_array(o) for o in raw_out_t]
            if isinstance(raw_out_t, (list, tuple))
            else [_as_array(raw_out_t)]
        )
        outer_p_ids = [
            _ensure_outer_node_id(p, outer_graph, f"jvp_p{i}") for i, p in enumerate(arr_primals)
        ]
        outer_t_ids = [
            _ensure_outer_node_id(t, outer_graph, f"jvp_t{i}") for i, t in enumerate(arr_tangents)
        ]
        with ConfigContext(eager_mode=False), TracerSession("mlx_jvp_fwd") as child_sess:
            p_ids: list[str] = []
            t_ids: list[str] = []
            sym_p: list[array] = []
            for i, (p, t) in enumerate(zip(arr_primals, arr_tangents, strict=False)):
                pid = f"p_{i}"
                tid = f"t_{i}"
                p_ids.append(pid)
                t_ids.append(tid)
                sym_p.append(_register_symbolic_input(child_sess.graph, pid, p))
                _ = _register_symbolic_input(child_sess.graph, tid, t)
            sym_raw = target_fun(*sym_p)
            sym_outs: list[array] = (
                [_as_array(o) for o in sym_raw]
                if isinstance(sym_raw, (list, tuple))
                else [_as_array(sym_raw)]
            )
            out_ids = [
                _ensure_outer_node_id(s_out, child_sess.graph, f"jvp_y{j}")
                for j, s_out in enumerate(sym_outs)
            ]
            child_sess.graph.outputs = list(out_ids)
        proven_jvp = _unwrap_proven_ad(jvp_proven(child_sess.graph, p_ids, t_ids, out_ids))
        id_map = {
            **dict(zip(p_ids, outer_p_ids, strict=False)),
            **dict(zip(t_ids, outer_t_ids, strict=False)),
        }
        tans_t = _inline_proven_ad_graph(proven_jvp, outer_graph, id_map, outs_t, "jvp")
        return outs_t, tans_t

    out_templates: list[array] = []

    def _compiler_jvp_fn(*t_primals: OpValue) -> PrimalTree:
        """Bridge compiler `Tensor` primals into `target_fun` for `cgrad.jvp`.

        Args:
            *t_primals: Compiler `Tensor` primal arguments.

        Returns:
            Single output `Tensor` or tuple of output `Tensor`s.

        """
        mlx_in = [
            array(require_tensor(tp, op_name="jvp_primal"), dtype=orig.dtype)
            for tp, orig in zip(t_primals, arr_primals, strict=False)
        ]
        res = target_fun(*mlx_in)
        res_list: list[array] = (
            [_as_array(o) for o in res] if isinstance(res, (list, tuple)) else [_as_array(res)]
        )
        if not out_templates:
            out_templates.extend(res_list)
        if len(res_list) == 1:
            return res_list[0]._tensor
        return tuple(r._tensor for r in res_list)

    raw_outs, raw_tans = cgrad.jvp(
        _compiler_jvp_fn,
        [p._tensor for p in arr_primals],
        [t._tensor for t in arr_tangents],
    )
    outs = _primal_seq_to_arrays(raw_outs, out_templates, "jvp_out")
    jvps = _primal_seq_to_arrays(raw_tans, out_templates, "jvp_tan")
    return outs, jvps


def vmap(
    fun: ArrayFnInput,
    in_axes: int | Sequence[int | None] | None = 0,
    out_axes: int | Sequence[int | None] | None = 0,
) -> ArrayFn:
    """Return a vectorized version of `fun` mapping over `in_axes` and stacking along `out_axes`.

    Args:
        fun: Function to vectorize.
        in_axes: Input axis or sequence of axes to map over.
        out_axes: Output axis or sequence of axes along which mapped results are stacked.

    Returns:
        Vectorized callable.

    """
    target_fun: ArrayFnInput = fun

    def _vmapped(*args: array, **kwargs: array) -> array:
        """Execute vectorized `fun` over `*args` and `**kwargs`.

        Args:
            *args: Positional array arguments.
            **kwargs: Keyword array arguments.

        Returns:
            Stacked output `array`.

        Raises:
            ValueError: If mapped input dimensions do not match in size.

        """
        arrs = [_as_array(a) for a in args]
        arr_kwargs = {k: _as_array(v) for k, v in kwargs.items()}
        if isinstance(fun, CustomFunction) and fun._vmap_fun is not None:
            return _as_array(fun._vmap_fun(*arrs, **arr_kwargs))

        axes_seq: list[int | None] = (
            [in_axes] * len(arrs) if isinstance(in_axes, int) or in_axes is None else list(in_axes)
        )
        batch_sizes: list[int] = []
        mapped_positions: list[int] = []
        mapped_tensors: list[Tensor] = []
        mapped_dtypes: list[DType] = []
        for pos, (a, ax) in enumerate(zip(arrs, axes_seq, strict=False)):
            if ax is not None:
                norm_ax = ax if ax >= 0 else a.ndim + ax
                batch_sizes.append(a.shape[norm_ax])
                moved_a = a.moveaxis(norm_ax, 0) if norm_ax != 0 else a
                mapped_positions.append(pos)
                mapped_tensors.append(moved_a._tensor)
                mapped_dtypes.append(a.dtype)
        if len(set(batch_sizes)) > 1:
            raise ValueError(f"vmap in_axes have mismatched dimension sizes: {batch_sizes}")
        if not mapped_tensors:
            return _as_array(target_fun(*arrs, **arr_kwargs))

        batch_size = batch_sizes[0]
        moved_arrays: list[array] = []
        for orig_pos in mapped_positions:
            src_arr = arrs[orig_pos]
            ax_spec = axes_seq[orig_pos]
            norm_ax = (
                (ax_spec if ax_spec >= 0 else src_arr.ndim + ax_spec) if ax_spec is not None else 0
            )
            moved_arrays.append(src_arr.moveaxis(norm_ax, 0) if norm_ax != 0 else src_arr)

        in_trace = (
            not _compiler_config.eager_mode
            or tracing.global_tracing_state.is_tracing
            or any(isinstance(m._tensor.data, ProxyTensor) for m in moved_arrays)
        )
        outer_graph = tracing.global_tracing_state.active_graph if in_trace else None

        with ConfigContext(eager_mode=False), TracerSession("vmap_body") as session:
            step_args = list(arrs)
            vmap_in_ids: list[str] = []
            for slot_i, m_arr in enumerate(moved_arrays):
                inp_id = f"vmap_in_{slot_i}"
                vmap_in_ids.append(inp_id)
                slice_shape = m_arr.shape[1:]
                slice_tmpl = array(
                    sops.zeros(slice_shape, dtype=to_switcheroo_dtype(m_arr.dtype)),
                    dtype=m_arr.dtype,
                )
                step_args[mapped_positions[slot_i]] = _register_symbolic_input(
                    session.graph, inp_id, slice_tmpl
                )
            slice_out = _as_array(target_fun(*step_args, **arr_kwargs))
            out_dt = slice_out.dtype
            out_slice_shape = slice_out.shape
            out_node_id = _ensure_outer_node_id(slice_out, session.graph, "vmap_out")
            session.graph.outputs = [out_node_id]

        in_axes_zero: int | tuple[int, ...] = (
            0 if len(vmap_in_ids) == 1 else tuple(0 for _ in vmap_in_ids)
        )
        vec_graph = vectorize_graph(
            session.graph,
            in_axes=in_axes_zero,
            batch_size=batch_size,
            out_axes=0,
        )
        for v_node in vec_graph.nodes.values():
            if v_node.op_type == "BroadcastTo" and v_node.id.endswith("_broadcast_batch"):
                src_node = vec_graph.nodes.get(v_node.inputs[0]) if v_node.inputs else None
                if src_node is not None and src_node.shape_metadata == ():
                    v_node.op_type = "Identity"
                    v_node.attributes = {}
                    v_node.shape_metadata = ()

        proven_vec = _prove_dag_or_raise(vec_graph, "mx.vmap")
        batched_tmpl_shape = (batch_size, *out_slice_shape)

        if in_trace and outer_graph is not None:
            id_map = {
                inp_id: _ensure_outer_node_id(m_arr, outer_graph, "vmap_arg")
                for inp_id, m_arr in zip(vmap_in_ids, moved_arrays, strict=False)
            }
            tmpl = array(
                Tensor(
                    ProxyTensor("vmap_tmpl", batched_tmpl_shape, out_dt.value),
                    TensorConfig(batched_tmpl_shape, to_switcheroo_dtype(out_dt)),
                ),
                dtype=out_dt,
            )
            res_arr = _inline_proven_ad_graph(proven_vec, outer_graph, id_map, [tmpl], "vmap")[0]
        else:
            env_in: dict[str, InterpreterValue] = {
                inp_id: as_eval_value(m_arr._tensor.data)
                for inp_id, m_arr in zip(vmap_in_ids, moved_arrays, strict=False)
            }
            eval_out = evaluate_graph(proven_vec, env_in)
            res_arr = array_from_interpreter_value(
                eval_out[proven_vec.graph.outputs[0]], dtype=out_dt, op_name="vmap"
            )

        single_out_ax: int | None = (
            out_axes if isinstance(out_axes, int) or out_axes is None else out_axes[0]
        )
        if single_out_ax is None:
            return res_arr[0]
        norm_out_ax = single_out_ax if single_out_ax >= 0 else res_arr.ndim + single_out_ax
        return res_arr.moveaxis(0, norm_out_ax) if norm_out_ax != 0 else res_arr

    return _vmapped


@dataclass(frozen=True)
class _CompileNodeSlot:
    """Output slot binding a compiled PyTree leaf to a `ProvenGraph` output index."""

    output_index: int
    dtype: DType


@dataclass(frozen=True)
class _CompileConstSlot:
    """Output slot preserving a constant non-traced `array` or scalar leaf."""

    value: array | Scalar


@dataclass(frozen=True)
class _CompileListSpec:
    """Recursive output PyTree specification for a `list` or `tuple` container."""

    is_tuple: bool
    items: tuple[_CompileOutSpec, ...]


@dataclass(frozen=True)
class _CompileDictSpec:
    """Recursive output PyTree specification for a `dict` container."""

    entries: tuple[tuple[str, _CompileOutSpec], ...]


_CompileOutSpec = Union[
    _CompileNodeSlot,
    _CompileConstSlot,
    _CompileListSpec,
    _CompileDictSpec,
    None,
]


@dataclass(frozen=True)
class _CompiledCacheEntry:
    """Cached AoT-compiled `ProvenGraph` and output reconstruction specification."""

    proven_graph: ProvenGraph[AcyclicSortedPhase]
    input_ids: tuple[str, ...]
    out_spec: _CompileOutSpec


def _build_compile_out_spec(tree: PyTree, graph: LogicalGraph) -> _CompileOutSpec:
    """Record output `ProxyTensor` node slots in `graph.outputs` and build `_CompileOutSpec`.

    Args:
        tree: Traced output `array` or `PyTree`.
        graph: Traced `LogicalGraph` whose `outputs` list is populated.

    Returns:
        `_CompileOutSpec` describing how to reconstruct the output `PyTree`.

    """
    if tree is None:
        return None
    if isinstance(tree, array):
        if isinstance(tree._tensor.data, ProxyTensor):
            out_idx = len(graph.outputs)
            graph.outputs.append(str(tree._tensor.data.id))
            return _CompileNodeSlot(output_index=out_idx, dtype=tree.dtype)
        return _CompileConstSlot(value=tree)
    if isinstance(tree, (int, float, bool, complex)):
        return _CompileConstSlot(value=tree)
    if isinstance(tree, tuple):
        return _CompileListSpec(
            is_tuple=True,
            items=tuple(_build_compile_out_spec(item, graph) for item in tree),
        )
    if isinstance(tree, list):
        return _CompileListSpec(
            is_tuple=False,
            items=tuple(_build_compile_out_spec(item, graph) for item in tree),
        )
    if isinstance(tree, dict):
        return _CompileDictSpec(
            entries=tuple((k, _build_compile_out_spec(v, graph)) for k, v in tree.items()),
        )
    return _CompileConstSlot(value=0)


def _materialize_compile_output(
    spec: _CompileOutSpec,
    graph_outputs: Sequence[str],
    evaluated: dict[str, InterpreterValue],
) -> PyTree:
    """Reconstruct an evaluated `array` or `PyTree` from `spec` and `evaluated`.

    Args:
        spec: Output structural specification.
        graph_outputs: Canonical surviving output node IDs of the optimized `ProvenGraph`.
        evaluated: Interpreter evaluation mapping from node IDs to `InterpreterValue`s.

    Returns:
        Reconstructed `array` or `PyTree`.

    """
    if spec is None:
        return None
    if isinstance(spec, _CompileNodeSlot):
        node_id = graph_outputs[spec.output_index]
        return array_from_interpreter_value(
            evaluated[node_id],
            dtype=spec.dtype,
            op_name="mx.compile",
        )
    if isinstance(spec, _CompileConstSlot):
        return spec.value.copy() if isinstance(spec.value, array) else spec.value
    if isinstance(spec, _CompileListSpec):
        built = [_materialize_compile_output(item, graph_outputs, evaluated) for item in spec.items]
        return tuple(built) if spec.is_tuple else built
    return {k: _materialize_compile_output(v, graph_outputs, evaluated) for k, v in spec.entries}


def _optimize_and_prove_compiled_graph(graph: LogicalGraph) -> ProvenGraph[AcyclicSortedPhase]:
    """Optimize `graph` with `PassManager` and certify it into a `ProvenGraph`.

    Args:
        graph: Traced `LogicalGraph` from `mx.compile`.

    Returns:
        Certified `ProvenGraph` ready for `evaluate_graph`.

    """
    pm = PassManager()
    pm.add_pass(constant_folding_pass)
    pm.add_pass(common_subexpression_elimination_pass)
    pm.add_pass(dead_code_elimination_pass)
    opt_graph = pm.run(graph)
    _ = prove_fully_verified(opt_graph)
    return _prove_dag_or_raise(opt_graph, "mx.compile")


def compile(
    fun: CompiledFnInput,
    inputs: PyTree = None,
    outputs: PyTree = None,
    shapeless: bool = False,
) -> CompiledFn:
    """Compile a function via AoT `TracerSession` -> `PassManager` -> `ProvenGraph` -> `evaluate_graph`.

    Args:
        fun: Function to compile.
        inputs: Optional input state tree.
        outputs: Optional output state tree.
        shapeless: Whether to compile with symbolic dimension sizes without fixed shape specialization.

    Returns:
        Compiled callable with identical signature.

    """
    _ = (inputs, outputs)
    compiled_cache: dict[tuple[str, ...], _CompiledCacheEntry] = {}

    def _compiled(*args: array, **kwargs: array) -> array | PyTree:
        """Execute compiled function `fun`.

        Args:
            *args: Positional array arguments.
            **kwargs: Keyword array arguments.

        Returns:
            Output `array` or `PyTree`.

        """
        if not _COMPILE_ENABLED:
            return fun(*args, **kwargs)

        pos_arrs: list[array] = [_as_array(a) for a in args]
        kw_keys: tuple[str, ...] = tuple(sorted(kwargs.keys()))
        kw_arrs: dict[str, array] = {k: _as_array(kwargs[k]) for k in kw_keys}
        leaf_arrays: list[array] = [*pos_arrs, *(kw_arrs[k] for k in kw_keys)]

        if (
            not _compiler_config.eager_mode
            or tracing.global_tracing_state.is_tracing
            or any(isinstance(a._tensor.data, ProxyTensor) for a in leaf_arrays)
        ):
            return fun(*pos_arrs, **kw_arrs)

        sig_tokens: list[str] = [f"pos:{len(pos_arrs)}", f"kw:{','.join(kw_keys)}"]
        for i, leaf in enumerate(leaf_arrays):
            shape_tok = f"ndim={leaf.ndim}" if shapeless else f"shape={leaf.shape}"
            sig_tokens.append(f"in_{i}:{shape_tok}:{leaf.dtype.value}")
        sig_key = tuple(sig_tokens)

        entry = compiled_cache.get(sig_key)
        if entry is None:
            with ConfigContext(eager_mode=False), TracerSession("mx_compile") as session:
                input_ids: list[str] = []
                proxies: list[array] = []
                for idx, leaf in enumerate(leaf_arrays):
                    inp_id = f"in_{idx}"
                    input_ids.append(inp_id)
                    if shapeless:
                        proxy_dims: tuple[int, ...] = tuple(
                            SymbolicDim(f"s_{idx}_{ax}", sentinel=max(2, int(d)))
                            for ax, d in enumerate(leaf.shape)
                        )
                        spec_dims: tuple[int | str, ...] = tuple(
                            f"s_{idx}_{ax}" for ax in range(leaf.ndim)
                        )
                        node_meta: tuple[int, ...] = tuple(int(d) for d in proxy_dims)
                    else:
                        proxy_dims = leaf.shape
                        spec_dims = leaf.shape
                        node_meta = leaf.shape
                    sw_dt = to_switcheroo_dtype(leaf.dtype)
                    inp_node = LogicalNode(
                        id=inp_id,
                        op_type="Input",
                        inputs=[],
                        attributes={"dtype": leaf.dtype.value},
                        shape_metadata=node_meta,
                    )
                    session.graph.nodes[inp_id] = inp_node
                    session.graph.inputs.append(inp_id)
                    session.graph.input_specs[inp_id] = TensorSpec(
                        dtype=IrDType(sw_dt.value),
                        shape=TensorShape(spec_dims),
                    )
                    proxies.append(
                        array(
                            Tensor(
                                ProxyTensor(id=inp_id, shape=proxy_dims, dtype=leaf.dtype.value),
                                TensorConfig(proxy_dims, sw_dt),
                            ),
                            dtype=leaf.dtype,
                        )
                    )
                n_pos = len(pos_arrs)
                proxy_pos = proxies[:n_pos]
                proxy_kw = {k: proxies[n_pos + i] for i, k in enumerate(kw_keys)}
                traced_out = fun(*proxy_pos, **proxy_kw)
                out_spec = _build_compile_out_spec(traced_out, session.graph)

            proven = _optimize_and_prove_compiled_graph(session.graph)
            entry = _CompiledCacheEntry(
                proven_graph=proven,
                input_ids=tuple(input_ids),
                out_spec=out_spec,
            )
            compiled_cache[sig_key] = entry

        active_inputs = set(entry.proven_graph.graph.inputs)
        env_inputs: dict[str, InterpreterValue] = {
            inp_id: as_eval_value(leaf._tensor.data)
            for inp_id, leaf in zip(entry.input_ids, leaf_arrays, strict=False)
            if inp_id in active_inputs
        }
        evaluated: dict[str, InterpreterValue] = (
            dict(evaluate_graph(entry.proven_graph, env_inputs))
            if entry.proven_graph.graph.outputs
            else {}
        )
        return _materialize_compile_output(
            entry.out_spec,
            entry.proven_graph.graph.outputs,
            evaluated,
        )

    return _compiled


def disable_compile() -> None:
    """Globally disable function compilation."""
    global _COMPILE_ENABLED
    _COMPILE_ENABLED = False


def enable_compile() -> None:
    """Globally enable function compilation."""
    global _COMPILE_ENABLED
    _COMPILE_ENABLED = True


def checkpoint(fun: CompiledFnInput) -> CompiledFn:
    """Transform `fun` to recompute intermediate activations during backward pass via `ml_switcheroo_compiler.grad.checkpoint`.

    Args:
        fun: Function to checkpoint.

    Returns:
        Checkpointed callable.

    """

    def _checkpointed(*args: array, **kwargs: array) -> array | PyTree:
        """Execute checkpointed function `fun` via compiler rematerialization.

        Args:
            *args: Positional array arguments.
            **kwargs: Keyword array arguments.

        Returns:
            Output `array` or `PyTree`.

        """
        arrs = [_as_array(a) for a in args]
        arr_kwargs = {k: _as_array(v) for k, v in kwargs.items()}
        kw_keys = tuple(sorted(arr_kwargs.keys()))
        all_inputs: list[array] = [*arrs, *(arr_kwargs[k] for k in kw_keys)]
        n_pos = len(arrs)
        out_dt_box: list[DType] = [all_inputs[0].dtype if all_inputs else float32]
        non_array_box: list[PyTree] = []

        def _compiler_ckpt(*t_args: OpValue) -> OpValue:
            """Bridge compiler `Tensor` arguments into `fun` for `cgrad.checkpoint`.

            Args:
                *t_args: Compiler `Tensor` arguments corresponding to `all_inputs`.

            Returns:
                Output compiler `Tensor`.

            """
            rebuilt = [
                array(require_tensor(t_val, op_name="checkpoint_in"), dtype=orig.dtype)
                for t_val, orig in zip(t_args, all_inputs, strict=False)
            ]
            pos_part = rebuilt[:n_pos]
            kw_part = {k: rebuilt[n_pos + i] for i, k in enumerate(kw_keys)}
            raw_res = fun(*pos_part, **kw_part)
            if isinstance(raw_res, array):
                out_dt_box[0] = raw_res.dtype
                return raw_res._tensor
            non_array_box.append(raw_res)
            return array(0.0)._tensor

        ckpt_fn = cgrad.checkpoint(_compiler_ckpt)
        raw_ckpt = ckpt_fn(*(inp._tensor for inp in all_inputs))
        if non_array_box:
            return non_array_box[0]
        return _primal_leaf_to_array(raw_ckpt, out_dt_box[0], "checkpoint")

    return _checkpointed


class CustomFunction:
    """Wrapper class supporting `.vjp`, `.jvp`, and `.vmap` custom transform registrations."""

    def __init__(self, fun: ArrayFn) -> None:
        """Initialize `CustomFunction` wrapping `fun`.

        Args:
            fun: Forward callable.

        """
        self._fun: ArrayFn = fun
        self._vjp_fun: ArrayFn | None = None
        self._jvp_fun: ArrayFn | None = None
        self._vmap_fun: ArrayFn | None = None

    def __call__(self, *args: ArrayInput, **kwargs: ArrayInput) -> array:
        """Execute the forward function.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            Output `array`.

        """
        arr_args = tuple(_as_array(a) for a in args)
        arr_kwargs = {k: _as_array(v) for k, v in kwargs.items()}
        return _as_array(self._fun(*arr_args, **arr_kwargs))

    def vjp(self, fun: ArrayFn) -> ArrayFn:
        """Register a custom vector-Jacobian product function.

        Args:
            fun: Custom VJP function.

        Returns:
            The registered `fun`.

        """
        self._vjp_fun = fun
        return fun

    def jvp(self, fun: ArrayFn) -> ArrayFn:
        """Register a custom Jacobian-vector product function.

        Args:
            fun: Custom JVP function.

        Returns:
            The registered `fun`.

        """
        self._jvp_fun = fun
        return fun

    def vmap(self, fun: ArrayFn) -> ArrayFn:
        """Register a custom vectorization (`vmap`) rule.

        Args:
            fun: Custom vmap function.

        Returns:
            The registered `fun`.

        """
        self._vmap_fun = fun
        return fun


def custom_function(fun: ArrayFn) -> CustomFunction:
    """Decorate `fun` to support custom `.vjp`, `.jvp`, and `.vmap` rules.

    Args:
        fun: Forward function to wrap.

    Returns:
        `CustomFunction` wrapper instance.

    """
    return CustomFunction(fun)


_DTYPE_TO_NPY_DESCR: dict[DType, tuple[str, str]] = {
    DType.bool_: ("|b1", "B"),
    DType.uint8: ("|u1", "B"),
    DType.int8: ("|i1", "b"),
    DType.uint16: ("<u2", "H"),
    DType.int16: ("<i2", "h"),
    DType.uint32: ("<u4", "I"),
    DType.int32: ("<i4", "i"),
    DType.uint64: ("<u8", "Q"),
    DType.int64: ("<i8", "q"),
    DType.float16: ("<f2", "e"),
    DType.bfloat16: ("<V2", "e"),
    DType.float32: ("<f4", "f"),
    DType.float64: ("<f8", "d"),
    DType.complex64: ("<c8", "f"),
}

_NPY_DESCR_TO_DTYPE: dict[str, tuple[DType, str]] = {
    "|b1": (DType.bool_, "B"),
    "|u1": (DType.uint8, "B"),
    "<u1": (DType.uint8, "B"),
    "|i1": (DType.int8, "b"),
    "<i1": (DType.int8, "b"),
    "<u2": (DType.uint16, "H"),
    "<i2": (DType.int16, "h"),
    "<u4": (DType.uint32, "I"),
    "<i4": (DType.int32, "i"),
    "<u8": (DType.uint64, "Q"),
    "<i8": (DType.int64, "q"),
    "<f2": (DType.float16, "e"),
    "<V2": (DType.bfloat16, "e"),
    "<f4": (DType.float32, "f"),
    "<f8": (DType.float64, "d"),
    "<c8": (DType.complex64, "f"),
}

_DTYPE_TO_ST_NAME: dict[DType, str] = {
    DType.bool_: "BOOL",
    DType.uint8: "U8",
    DType.int8: "I8",
    DType.uint16: "U16",
    DType.int16: "I16",
    DType.uint32: "U32",
    DType.int32: "I32",
    DType.uint64: "U64",
    DType.int64: "I64",
    DType.float16: "F16",
    DType.bfloat16: "BF16",
    DType.float32: "F32",
    DType.float64: "F64",
    DType.complex64: "C64",
}

_ST_NAME_TO_DTYPE: dict[str, DType] = {v: k for k, v in _DTYPE_TO_ST_NAME.items()}


def _pack_array_bytes(a: array) -> bytes:
    """Pack `a` into little-endian raw bytes matching its native `DType`.

    Args:
        a: Array to pack.

    Returns:
        Packed binary bytes.

    """
    _, fmt_char = _DTYPE_TO_NPY_DESCR[a.dtype]
    flat = a.reshape(-1).tolist()
    items = flat if isinstance(flat, list) else [flat]
    if a.dtype == DType.complex64:
        c_floats: list[float] = []
        for v in items:
            c = complex(v) if isinstance(v, (int, float, complex, bool)) else 0j
            c_floats.extend([float(c.real), float(c.imag)])
        return struct.pack(f"<{len(c_floats)}f", *c_floats)
    if fmt_char in ("e", "f", "d"):
        f_vals = [
            float(v.real) if isinstance(v, (int, float, complex, bool)) else 0.0 for v in items
        ]
        return struct.pack(f"<{len(f_vals)}{fmt_char}", *f_vals)
    i_vals = [int(v.real) if isinstance(v, (int, float, complex, bool)) else 0 for v in items]
    return struct.pack(f"<{len(i_vals)}{fmt_char}", *i_vals)


def _unpack_array_bytes(buf: bytes, dt: DType, shape: tuple[int, ...]) -> array:
    """Unpack little-endian raw bytes `buf` into an `array` of `dt` and `shape`.

    Args:
        buf: Raw binary tensor payload.
        dt: Target `DType`.
        shape: Target shape tuple.

    Returns:
        Unpacked `zero_mlx.array`.

    """
    _, fmt_char = _DTYPE_TO_NPY_DESCR[dt]
    count = 1
    for d in shape:
        count *= d
    if dt == DType.complex64:
        floats = struct.unpack(f"<{count * 2}f", buf[: count * 8])
        c_list = [complex(floats[2 * i], floats[2 * i + 1]) for i in range(count)]
        return array(c_list, dtype=dt).reshape(shape)
    item_sz = struct.calcsize(f"<{fmt_char}")
    vals = struct.unpack(f"<{count}{fmt_char}", buf[: count * item_sz])
    if dt == DType.bool_:
        return array([bool(v) for v in vals], dtype=dt).reshape(shape)
    return array(list(vals), dtype=dt).reshape(shape)


def _encode_npy_bytes(a: array) -> bytes:
    """Serialize a `zero_mlx.array` into standard `.npy` v1.0 binary bytes in pure Python.

    Args:
        a: Array to serialize.

    Returns:
        Binary `.npy` byte buffer.

    """
    descr, _ = _DTYPE_TO_NPY_DESCR[a.dtype]
    raw_data = _pack_array_bytes(a)
    shape_str = (
        "()"
        if a.ndim == 0
        else (f"({a.shape[0]},)" if a.ndim == 1 else "(" + ", ".join(str(d) for d in a.shape) + ")")
    )
    header_dict = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    header_bytes = header_dict.encode("latin1")
    pad_len = (64 - ((10 + len(header_bytes) + 1) % 64)) % 64
    padded_header = header_bytes + (b" " * pad_len) + bytes([10])
    magic = bytes([0x93]) + b"NUMPY" + bytes([1, 0]) + struct.pack("<H", len(padded_header))
    return magic + padded_header + raw_data


def _decode_npy_bytes(buf: bytes) -> array:
    """Deserialize a `zero_mlx.array` from standard `.npy` v1.0 binary bytes.

    Args:
        buf: Raw `.npy` bytes.

    Returns:
        Reconstructed `zero_mlx.array`.

    """
    hlen = struct.unpack("<H", buf[8:10])[0]
    header_str = buf[10 : 10 + hlen].decode("latin1").strip()
    data_offset = 10 + hlen
    descr = header_str.split("'descr': '", 1)[1].split("'", 1)[0]
    dt, _ = _NPY_DESCR_TO_DTYPE.get(descr, (DType.float32, "f"))
    shape_part = header_str.split("'shape': (", 1)[1].split(")", 1)[0].strip()
    shape: tuple[int, ...] = (
        tuple(int(s.strip()) for s in shape_part.split(",") if s.strip()) if shape_part else ()
    )
    return _unpack_array_bytes(buf[data_offset:], dt, shape)


def save(file: FileOrPath, arr: ArrayInput) -> None:
    """Save an array to a binary file or stream in `.npy` format.

    Args:
        file: Destination file path or binary stream.
        arr: Array to save.

    """
    a = _as_array(arr)
    npy_bytes = _encode_npy_bytes(a)
    if isinstance(file, (str, pathlib.Path)):
        path_str = os.path.abspath(str(file))
        path_str_with_ext = path_str if path_str.endswith(".npy") else path_str + ".npy"
        with open(path_str_with_ext, "wb") as f:
            f.write(npy_bytes)
    else:
        file.write(npy_bytes)


def savez(file: FileOrPath, *args: ArrayInput, **kwargs: ArrayInput) -> None:
    """Save multiple arrays to an uncompressed `.npz` archive.

    Args:
        file: Destination file path or binary stream.
        *args: Positional arrays (saved as `arr_0`, `arr_1`, ...).
        **kwargs: Named arrays.

    """
    bundle: dict[str, array] = {f"arr_{i}": _as_array(a) for i, a in enumerate(args)}
    for k, v in kwargs.items():
        bundle[k] = _as_array(v)
    target: str | IO[bytes] = (
        (
            os.path.abspath(str(file))
            if str(file).endswith(".npz")
            else os.path.abspath(str(file)) + ".npz"
        )
        if isinstance(file, (str, pathlib.Path))
        else file
    )
    with zipfile.ZipFile(target, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for k, v in bundle.items():
            zf.writestr(f"{k}.npy", _encode_npy_bytes(v))


def savez_compressed(file: FileOrPath, *args: ArrayInput, **kwargs: ArrayInput) -> None:
    """Save multiple arrays to a compressed `.npz` archive.

    Args:
        file: Destination file path or binary stream.
        *args: Positional arrays.
        **kwargs: Named arrays.

    """
    bundle: dict[str, array] = {f"arr_{i}": _as_array(a) for i, a in enumerate(args)}
    for k, v in kwargs.items():
        bundle[k] = _as_array(v)
    target: str | IO[bytes] = (
        (
            os.path.abspath(str(file))
            if str(file).endswith(".npz")
            else os.path.abspath(str(file)) + ".npz"
        )
        if isinstance(file, (str, pathlib.Path))
        else file
    )
    with zipfile.ZipFile(target, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k, v in bundle.items():
            zf.writestr(f"{k}.npy", _encode_npy_bytes(v))


def save_safetensors(
    file: FileOrPath,
    arrays: dict[str, ArrayInput],
    metadata: dict[str, str] | None = None,
) -> None:
    """Save a dictionary of arrays and optional string metadata in binary `.safetensors` format.

    Args:
        file: Destination file path or binary stream.
        arrays: Dictionary mapping tensor names to arrays.
        metadata: Optional dictionary of string metadata.

    """
    bundle: dict[str, array] = {k: _as_array(v) for k, v in arrays.items()}
    meta: dict[str, str] = dict(metadata) if metadata is not None else {}

    header: dict[str, dict[str, str | list[int]] | dict[str, str]] = {"__metadata__": meta}
    data_chunks: list[bytes] = []
    offset: int = 0
    for k, v in bundle.items():
        chunk = _pack_array_bytes(v)
        shape_list: list[int] = list(v.shape)
        offsets_list: list[int] = [offset, offset + len(chunk)]
        entry_dict: dict[str, str | list[int]] = {
            "dtype": _DTYPE_TO_ST_NAME[v.dtype],
            "shape": shape_list,
            "data_offsets": offsets_list,
        }
        header[k] = entry_dict
        data_chunks.append(chunk)
        offset += len(chunk)

    header_bytes = json.dumps(header).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(data_chunks)
    if isinstance(file, (str, pathlib.Path)):
        path_str = os.path.abspath(str(file))
        st_path = path_str if path_str.endswith(".safetensors") else path_str + ".safetensors"
        with open(st_path, "wb") as f:
            f.write(payload)
    else:
        file.write(payload)


def save_gguf(
    file: FileOrPath,
    arrays: dict[str, ArrayInput],
    metadata: dict[str, array | str | Sequence[str]] | None = None,
) -> None:
    """Save a dictionary of arrays and metadata in binary `.gguf` format.

    Args:
        file: Destination file path or binary stream.
        arrays: Dictionary mapping tensor names to arrays.
        metadata: Optional GGUF metadata dictionary.

    """
    bundle: dict[str, array] = {k: _as_array(v) for k, v in arrays.items()}
    meta_str: dict[str, str] = (
        {k: str(v) for k, v in metadata.items()} if metadata is not None else {}
    )
    tensor_headers: list[dict[str, str | list[int]]] = []
    chunks: list[bytes] = []
    offset = 0
    for k, v in bundle.items():
        raw = _pack_array_bytes(v)
        tensor_headers.append(
            {
                "name": k,
                "dtype": v.dtype.value,
                "shape": list(v.shape),
                "offset": [offset, offset + len(raw)],
            }
        )
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps({"tensors": tensor_headers, "metadata": meta_str}).encode("utf-8")
    payload = (
        b"GGUF"
        + bytes([3, 0, 0, 0])
        + struct.pack("<QQ", len(tensor_headers), len(meta_str))
        + struct.pack("<Q", len(header_bytes))
        + header_bytes
        + b"".join(chunks)
    )
    if isinstance(file, (str, pathlib.Path)):
        path_str = os.path.abspath(str(file))
        gguf_path = path_str if path_str.endswith(".gguf") else path_str + ".gguf"
        with open(gguf_path, "wb") as f:
            f.write(payload)
    else:
        file.write(payload)


def _decode_raw_bytes(
    raw_bytes: bytes,
) -> tuple[dict[str, array] | array, dict[str, str]]:
    """Decode raw binary bytes from `.npy`, `.npz`, `.safetensors`, `.gguf`, or JSON format.

    Args:
        raw_bytes: Complete binary content of the file or stream.

    Returns:
        Tuple `(loaded_array_or_dict, metadata_dict)`.

    """
    if raw_bytes.startswith(bytes([0x93]) + b"NUMPY"):
        return _decode_npy_bytes(raw_bytes), {}

    if raw_bytes.startswith(b"PK" + bytes([3, 4])):
        bundle: dict[str, array] = {}
        with zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r") as zf:
            for name in zf.namelist():
                key = name[:-4] if name.endswith(".npy") else name
                bundle[key] = _decode_npy_bytes(zf.read(name))
        return bundle, {}

    if raw_bytes.startswith(b"GGUF"):
        hlen = struct.unpack("<Q", raw_bytes[24:32])[0]
        raw_gguf = json.loads(raw_bytes[32 : 32 + hlen].decode("utf-8"))
        data_section = raw_bytes[32 + hlen :]
        arrs_gguf: dict[str, array] = {}
        for t_info in raw_gguf.get("tensors", []):
            name = str(t_info["name"])
            dt = DType(str(t_info["dtype"]))
            shp = tuple(int(d) for d in t_info["shape"])
            start, end = int(t_info["offset"][0]), int(t_info["offset"][1])
            arrs_gguf[name] = _unpack_array_bytes(data_section[start:end], dt, shp)
        meta_gguf: dict[str, str] = {
            str(k): str(v) for k, v in raw_gguf.get("metadata", {}).items()
        }
        return arrs_gguf, meta_gguf

    if not raw_bytes.startswith(b"{"):
        hlen = struct.unpack("<Q", raw_bytes[:8])[0]
        header_obj = json.loads(raw_bytes[8 : 8 + hlen].decode("utf-8"))
        data_buf = raw_bytes[8 + hlen :]
        raw_meta_st = header_obj.get("__metadata__", {})
        meta_st: dict[str, str] = (
            {str(mk): str(mv) for mk, mv in raw_meta_st.items()}
            if isinstance(raw_meta_st, dict)
            else {}
        )
        arrs_st: dict[str, array] = {}
        for k, info in header_obj.items():
            if k != "__metadata__" and isinstance(info, dict):
                offs = info["data_offsets"]
                start, end = int(offs[0]), int(offs[1])
                shp = tuple(int(d) for d in info.get("shape", []))
                st_dt_str = str(info.get("dtype", "F32"))
                dt = _ST_NAME_TO_DTYPE.get(st_dt_str, DType.float32)
                arrs_st[k] = _unpack_array_bytes(data_buf[start:end], dt, shp)
        return arrs_st, meta_st

    raw_json = json.loads(raw_bytes.decode("utf-8"))
    if "dtype" in raw_json and "data" in raw_json:
        return array(raw_json["data"], dtype=DType(raw_json["dtype"])), {}
    if "arrays" in raw_json:
        arrs_j = {
            k: array(v["data"], dtype=DType(v["dtype"])) for k, v in raw_json["arrays"].items()
        }
        meta_j = {str(k): str(v) for k, v in raw_json.get("metadata", {}).items()}
        return arrs_j, meta_j
    return {k: array(v["data"], dtype=DType(v["dtype"])) for k, v in raw_json.items()}, {}


_VALID_LOAD_FORMATS: frozenset[str] = frozenset({"npy", "npz", "safetensors", "gguf"})


def load(
    file: FileOrPath,
    format: str | None = None,
    return_metadata: bool = False,
    *,
    stream: StreamOrDevice = None,
) -> array | dict[str, array] | tuple[dict[str, array], dict[str, str]]:
    """Load array(s) from a `.npy`, `.npz`, `.safetensors`, or `.gguf` file or binary stream.

    Args:
        file: Input file path or binary stream.
        format: Optional explicit format (`'npy'`, `'npz'`, `'safetensors'`, `'gguf'`).
        return_metadata: Whether to return `(arrays, metadata)` tuple.
        stream: Optional stream or device.

    Returns:
        Loaded `array`, dictionary of `array` objects, or `(dict, metadata)` tuple.

    Raises:
        ValueError: If `format` is not one of `'npy'`, `'npz'`, `'safetensors'`, `'gguf'`.
        FileNotFoundError: If `file` is a path that does not exist on disk.

    """
    _ = stream
    if format is not None and format not in _VALID_LOAD_FORMATS:
        raise ValueError(
            f"Unsupported load format '{format}'. Expected one of {sorted(_VALID_LOAD_FORMATS)}"
        )

    if not isinstance(file, (str, pathlib.Path)):
        loaded_payload, loaded_meta = _decode_raw_bytes(file.read())
        if return_metadata:
            res_s = (
                loaded_payload if isinstance(loaded_payload, dict) else {"array": loaded_payload}
            )
            return res_s, loaded_meta
        return loaded_payload

    path_str = os.path.abspath(str(file))
    candidates = (
        [path_str, f"{path_str}.{format}"]
        if format is not None
        else [
            path_str,
            f"{path_str}.npy",
            f"{path_str}.npz",
            f"{path_str}.safetensors",
            f"{path_str}.gguf",
        ]
    )
    for cand in candidates:
        if os.path.exists(cand):
            with open(cand, "rb") as f:
                raw_bytes = f.read()
            loaded_payload, loaded_meta = _decode_raw_bytes(raw_bytes)
            if return_metadata:
                res_d = (
                    loaded_payload
                    if isinstance(loaded_payload, dict)
                    else {"array": loaded_payload}
                )
                return res_d, loaded_meta
            return loaded_payload
    raise FileNotFoundError(f"No such file or archive found for '{file}'")
