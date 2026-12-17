"""GHC Core-style typeclass witnesses and `FrontendDialectContract` implementation for `zero_mlx`."""

from __future__ import annotations

import copy
import math
from typing import Mapping, Sequence, TypeVar

from ml_switcheroo_compiler import (
    CheckedIso,
    CompilerDomainError,
    ConvKernelLayout,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FrontendLiftFault,
    FrozenTensorArchive,
    FunctionalizedModule,
    InvariantViolationFault,
    RNGDisciplineWitness,
    ShapeDTypeFault,
    SpatialLayout,
    StateParadigm,
    Tensor,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import TensorTree, permute_4d_conv_kernel
from ml_switcheroo_compiler.core.config import ConfigContext
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.device import DeviceType as CompilerDeviceType
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import TensorConfig
import ml_switcheroo_compiler.ops.shape.api as sf
from ml_switcheroo_compiler.tracing import ProxyTensor, global_tracing_state
from ml_switcheroo_compiler.verification import build_float_tensor
from ml_switcheroo_ir import (
    AttributeValue,
    DType as IrDType,
    LogicalEdge,
    LogicalGraph,
    LogicalNode,
    OpName,
)
from ml_switcheroo_ir.typeclasses import (
    Codec,
    CodecError,
    Eq,
    Err,
    HashableWitness,
    Monoid,
    NonEmpty,
    Ok,
    Ord,
    Ordering,
    Pretty,
    Result,
    Semigroup,
    Validation,
)

from zero_mlx._narrow import SymbolicDim
from zero_mlx._types import PyTree
from zero_mlx.array import array
from zero_mlx.device import Device, DeviceType
from zero_mlx.dtypes import (
    _PROMOTION_ORDER,
    DType,
    promote_dtypes,
    to_mlx_dtype,
    to_switcheroo_dtype,
)
from zero_mlx.mlx_random import key as prng_key
from zero_mlx.mlx_random import split as prng_split
from zero_mlx.nn.base import CallableModuleProtocol, Module, ModuleAttrValue, _is_param_container
from zero_mlx.nn.normalization import _allow_traced_buffer_mutation
import zero_mlx.ops as mx_ops
from zero_mlx.utils import tree_flatten, tree_merge

_ModT = TypeVar("_ModT", bound=Module)


def _dtype_compare(lhs: DType, rhs: DType) -> Ordering:
    """Compare two MLX `DType` values totally along `_PROMOTION_ORDER`.

    Args:
        lhs: Left-hand MLX `DType`.
        rhs: Right-hand MLX `DType`.

    Returns:
        `Ordering.LT`, `Ordering.EQ`, or `Ordering.GT`.

    """
    idx_l: int = _PROMOTION_ORDER.index(lhs)
    idx_r: int = _PROMOTION_ORDER.index(rhs)
    if idx_l < idx_r:
        return Ordering.LT
    if idx_l > idx_r:
        return Ordering.GT
    return Ordering.EQ


def _array_exact_eq(lhs: array, rhs: array) -> bool:
    """Test structural shape, dtype, and value equivalence between two `zero_mlx.array` values.

    Args:
        lhs: First `zero_mlx.array`.
        rhs: Second `zero_mlx.array`.

    Returns:
        True iff shape, dtype, and all elements match identically.

    """
    if lhs.dtype != rhs.dtype or lhs.shape != rhs.shape:
        return False
    return bool(mx_ops.array_equal(lhs, rhs).item())


def _compiler_tensor_exact_eq(lhs: Tensor, rhs: Tensor) -> bool:
    """Test structural shape, dtype, and value equivalence between two compiler `Tensor` values.

    Args:
        lhs: First compiler `Tensor`.
        rhs: Second compiler `Tensor`.

    Returns:
        True iff canonical MLX projections of both tensors match in shape, dtype, and elements.

    """
    if tuple(lhs.shape) != tuple(rhs.shape) or lhs.dtype.value != rhs.dtype.value:
        return False
    return array(lhs).tolist() == array(rhs).tolist()


MLX_DTYPE_EQ: Eq[DType] = Eq(eq=lambda lhs, rhs: lhs == rhs)
MLX_DTYPE_ORD: Ord[DType] = Ord(eq_witness=MLX_DTYPE_EQ, compare=_dtype_compare)
MLX_DTYPE_HASH: HashableWitness[DType] = HashableWitness(
    eq_witness=MLX_DTYPE_EQ,
    hash_value=lambda dt: hash(dt.value),
)
MLX_DTYPE_PRETTY: Pretty[DType] = Pretty(render=repr)

MLX_DTYPE_PROMOTION_SEMIGROUP: Semigroup[DType] = Semigroup(combine=promote_dtypes)
MLX_DTYPE_PROMOTION_MONOID: Monoid[DType] = Monoid(
    empty=lambda: DType.bool_,
    semigroup=MLX_DTYPE_PROMOTION_SEMIGROUP,
)

MLX_DEVICE_EQ: Eq[Device] = Eq(eq=lambda lhs, rhs: lhs.type == rhs.type and lhs.index == rhs.index)
MLX_DEVICE_HASH: HashableWitness[Device] = HashableWitness(
    eq_witness=MLX_DEVICE_EQ,
    hash_value=hash,
)
MLX_DEVICE_PRETTY: Pretty[Device] = Pretty(render=repr)

MLX_ARRAY_EQ: Eq[array] = Eq(eq=_array_exact_eq)
MLX_PRNG_EQ: Eq[array] = Eq(eq=_array_exact_eq)
COMPILER_TENSOR_EXACT_EQ: Eq[Tensor] = Eq(eq=_compiler_tensor_exact_eq)


def _decode_compiler_dtype(wire_dt: CompilerDType) -> Result[CodecError, DType]:
    """Decode a Tier-2 compiler `DType` into a canonical `zero_mlx.dtypes.DType`.

    Args:
        wire_dt: Compiler `DType` enum member.

    Returns:
        `Ok(DType)` for numeric/boolean dtypes supported by MLX, else `Err(CodecError)`.

    """
    try:
        return Ok(to_mlx_dtype(wire_dt))
    except ValueError as exc:
        return Err(
            CodecError(
                path=("dtype",),
                expected="MLX numeric or boolean DType",
                actual_description=wire_dt.value,
                message=str(exc),
            )
        )


MLX_DTYPE_CODEC: Codec[CompilerDType, DType] = Codec(
    encode=to_switcheroo_dtype,
    decode=_decode_compiler_dtype,
)


def _encode_mlx_device(dev: Device) -> CompilerDevice:
    """Encode a `zero_mlx.Device` into a canonical compiler `Device`.

    Args:
        dev: Frontend `zero_mlx.Device` instance.

    Returns:
        Corresponding compiler `Device` instance.

    """
    comp_kind = CompilerDeviceType.CPU if dev.type == DeviceType.cpu else CompilerDeviceType.GPU
    return CompilerDevice(comp_kind, dev.index)


def _decode_compiler_device(wire_dev: CompilerDevice) -> Result[CodecError, Device]:
    """Decode a compiler `Device` into a frontend `zero_mlx.Device`.

    Args:
        wire_dev: Compiler `Device` instance.

    Returns:
        `Ok(Device)` for `cpu`/`gpu` devices, else `Err(CodecError)`.

    """
    raw_kind = wire_dev.device_type
    kind_name: str = (
        raw_kind.value if isinstance(raw_kind, CompilerDeviceType) else str(raw_kind)
    ).lower()
    if kind_name == "cpu":
        return Ok(Device(DeviceType.cpu, wire_dev.index or 0))
    if kind_name in ("gpu", "cuda", "metal", "rocm"):
        return Ok(Device(DeviceType.gpu, wire_dev.index or 0))
    return Err(
        CodecError(
            path=("device",),
            expected="cpu or gpu device",
            actual_description=kind_name,
            message=f"Unsupported MLX device kind: {kind_name}",
        )
    )


MLX_DEVICE_CODEC: Codec[CompilerDevice, Device] = Codec(
    encode=_encode_mlx_device,
    decode=_decode_compiler_device,
)


def _mlx_array_to_compiler_tensor(arr: array) -> Result[CompilerDomainError, Tensor]:
    """Lift a `zero_mlx.array` into its underlying canonical compiler `Tensor`.

    Args:
        arr: Frontend `zero_mlx.array` instance.

    Returns:
        `Ok(Tensor)` wrapping the array's backing compiler tensor.

    """
    return Ok(arr._tensor)


def _compiler_tensor_to_mlx_array(tensor: Tensor) -> Result[CompilerDomainError, array]:
    """Project a canonical compiler `Tensor` into a `zero_mlx.array` preserving exact dtype.

    Args:
        tensor: Canonical compiler `Tensor` instance.

    Returns:
        `Ok(array)` on supported MLX dtypes, or `Err(ShapeDTypeFault)` on unsupported dtypes.

    """
    dt_res = _decode_compiler_dtype(tensor.dtype)
    if isinstance(dt_res, Err):
        return Err(
            ShapeDTypeFault(
                node_id=None,
                op_type=OpName("mlx_tensor_from_target"),
                expected="MLX numeric or boolean DType",
                actual=tensor.dtype.value,
                reason=dt_res.error.message,
            )
        )
    return Ok(array(tensor, dtype=dt_res.value))


MLX_TENSOR_ISO: CheckedIso[array, Tensor] = CheckedIso(
    to_target=_mlx_array_to_compiler_tensor,
    from_target=_compiler_tensor_to_mlx_array,
)


def _split_mlx_prng_key(
    rng_key: array,
    num: int,
) -> Result[CompilerDomainError, tuple[array, ...]]:
    """Deterministically split an MLX `uint32[2]` PRNG key into `num` subkeys.

    Args:
        rng_key: MLX PRNG key `array` of shape `(2,)` and dtype `uint32`.
        num: Number of subkeys requested (`>= 1`).

    Returns:
        `Ok(tuple[array, ...])` of `num` subkeys, or `Err(CompilerDomainError)` on invalid key/arity.

    """
    if num < 1:
        return Err(
            InvariantViolationFault(
                subsystem="zero_mlx.rng",
                invariant="positive_split_arity",
                context=f"split_key requires num >= 1, got {num}",
            )
        )
    if rng_key.shape != (2,) or rng_key.dtype != DType.uint32:
        return Err(
            ShapeDTypeFault(
                node_id=None,
                op_type=OpName("mlx.random.split"),
                expected="uint32[2]",
                actual=f"{rng_key.dtype.value}{list(rng_key.shape)}",
                reason="MLX PRNG key must have shape (2,) and dtype uint32",
            )
        )
    stacked = prng_split(rng_key, num=num)
    return Ok(tuple(stacked[i] for i in range(num)))


def _prng_to_canonical_seed(rng_key: array) -> Result[CompilerDomainError, Tensor]:
    """Convert an MLX `uint32[2]` PRNG key into a canonical compiler seed `Tensor`.

    Args:
        rng_key: Frontend MLX PRNG key `array`.

    Returns:
        `Ok(Tensor)` of shape `(2,)` and dtype `uint32`, or `Err(ShapeDTypeFault)`.

    """
    if rng_key.shape != (2,) or rng_key.dtype != DType.uint32:
        return Err(
            ShapeDTypeFault(
                node_id=None,
                op_type=OpName("mlx.random.to_seed"),
                expected="uint32[2]",
                actual=f"{rng_key.dtype.value}{list(rng_key.shape)}",
                reason="MLX PRNG key must have shape (2,) and dtype uint32",
            )
        )
    return Ok(rng_key._tensor)


def _prng_from_canonical_seed(seed_tensor: Tensor) -> Result[CompilerDomainError, array]:
    """Reconstruct an MLX `uint32[2]` PRNG key from a canonical compiler seed `Tensor`.

    Args:
        seed_tensor: Canonical compiler seed `Tensor`.

    Returns:
        `Ok(array)` of shape `(2,)` and dtype `uint32`, or `Err(ShapeDTypeFault)`.

    """
    cand = array(seed_tensor, dtype=DType.uint32)
    if cand.shape != (2,):
        return Err(
            ShapeDTypeFault(
                node_id=None,
                op_type=OpName("mlx.random.from_seed"),
                expected="uint32[2]",
                actual=f"{cand.dtype.value}{list(cand.shape)}",
                reason="Canonical MLX seed tensor must have shape (2,)",
            )
        )
    return Ok(cand)


MLX_RNG_DISCIPLINE: RNGDisciplineWitness[array] = RNGDisciplineWitness(
    split_key=_split_mlx_prng_key,
    to_canonical_seed=_prng_to_canonical_seed,
    from_canonical_seed=_prng_from_canonical_seed,
)


def _pytree_to_tensor_tree(tree: PyTree) -> TensorTree:
    """Convert a `zero_mlx` parameter `PyTree` into a canonical compiler `TensorTree`.

    Args:
        tree: Nested `dict`, `list`, `tuple`, or `zero_mlx.array` parameter structure.

    Returns:
        Isomorphic `TensorTree` with compiler `Tensor` leaves.

    """
    if isinstance(tree, array):
        return tree._tensor
    if isinstance(tree, Mapping):
        return {str(k): _pytree_to_tensor_tree(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return [_pytree_to_tensor_tree(item) for item in tree]
    return array(0.0)._tensor


def _tensor_tree_to_pytree(tree: TensorTree) -> PyTree:
    """Convert a canonical compiler `TensorTree` back into a `zero_mlx` `PyTree` of `array` leaves.

    Args:
        tree: Canonical compiler `TensorTree`.

    Returns:
        Isomorphic `PyTree` with `zero_mlx.array` leaves.

    """
    if isinstance(tree, Tensor):
        dt = to_mlx_dtype(tree.dtype)
        return array(tree, dtype=dt)
    if isinstance(tree, Mapping):
        return {str(k): _tensor_tree_to_pytree(v) for k, v in tree.items()}
    return [_tensor_tree_to_pytree(item) for item in tree]


def _wrap_traced_input_tensor(t: Tensor) -> array:
    """Wrap a compiler `Tensor` into a `zero_mlx.array`, lifting any string symbolic dims to `SymbolicDim`.

    Args:
        t: Canonical input `Tensor` passed to `pure_forward`.

    Returns:
        Wrapped `zero_mlx.array` whose `ProxyTensor` carries `SymbolicDim` integer sentinels.

    """
    mlx_dt = to_mlx_dtype(t.dtype)
    if isinstance(t.data, ProxyTensor) and any(not isinstance(d, int) for d in t.shape):
        sym_dims: tuple[int, ...] = tuple(
            d if isinstance(d, int) else SymbolicDim(str(d), sentinel=2) for d in t.shape
        )
        node_id = str(t.data.id)
        lifted = Tensor(
            ProxyTensor(node_id, sym_dims, t.data.dtype),
            TensorConfig(sym_dims, t.dtype, t.device),
        )
        return array(lifted, dtype=mlx_dt)
    return array(t, dtype=mlx_dt)


_ONNX_DTYPE_CODES: dict[str, int] = {
    "float32": 1,
    "uint8": 2,
    "int8": 3,
    "uint16": 4,
    "int16": 5,
    "int32": 6,
    "int64": 7,
    "bool": 9,
    "bool_": 9,
    "float16": 10,
    "float64": 11,
    "uint32": 12,
    "uint64": 13,
    "complex64": 14,
    "complex128": 15,
    "bfloat16": 16,
}


def _resolve_node_alias(ref: str, alias_map: Mapping[str, str]) -> str:
    """Resolve an SSA node reference `ref` transitively through `alias_map`.

    Args:
        ref: Raw input or output node reference (optionally suffixed with `:port`).
        alias_map: Mapping from elided node IDs to their replacement SSA references.

    Returns:
        Canonical surviving SSA node reference.

    """
    parts = ref.split(":", 1)
    base = parts[0]
    suffix = f":{parts[1]}" if len(parts) == 2 else ""
    cur = base
    while cur in alias_map:
        mapped = alias_map[cur]
        if ":" in mapped:
            return mapped
        cur = mapped
    return f"{cur}{suffix}"


def _infer_constant_onnx_dtype_code(val: AttributeValue) -> int | None:
    """Infer an ONNX `TensorProto.DataType` integer code from a `Constant` node's `value` attribute.

    Args:
        val: Scalar or nested list `AttributeValue` on a `Constant` node.

    Returns:
        ONNX integer dtype code (`9` for bool, `6` for int32, `1` for float32), or `None` if empty.

    """
    cur: AttributeValue = val
    while isinstance(cur, (list, tuple)):
        if not cur:
            return None
        cur = cur[0]
    if isinstance(cur, bool):
        return 9
    if isinstance(cur, int):
        return 6
    if isinstance(cur, float):
        return 1
    return None


def _canonicalize_traced_graph_nodes(graph: LogicalGraph) -> None:
    """Canonicalize compiler-emitted `LogicalNode` op names, domains, and attributes to ONNX IR spellings.

    Args:
        graph: Active traced `LogicalGraph` whose nodes are normalized in-place before verification.

    """
    op_renames: dict[str, str] = {
        "Matmul": "MatMul",
        "Multiply": "Mul",
        "Subtract": "Sub",
        "TrueDivide": "Div",
        "Divide": "Div",
        "Negative": "Neg",
        "Power": "Pow",
        "Take": "Gather",
        "ExpandDims": "Unsqueeze",
        "Concatenate": "Concat",
        "Maximum": "Max",
        "Minimum": "Min",
    }
    unary_reductions: dict[str, str] = {
        "Sum": "ReduceSum",
        "Mean": "ReduceMean",
        "Max": "ReduceMax",
        "Min": "ReduceMin",
        "Prod": "ReduceProd",
    }

    inferred_dtypes: dict[str, int] = {}
    inferred_shapes: dict[str, tuple[int, ...]] = {}
    for inp_id, spec in graph.input_specs.items():
        dt_key = spec.dtype.value.lower().split(".")[-1]
        if dt_key in _ONNX_DTYPE_CODES:
            inferred_dtypes[inp_id] = _ONNX_DTYPE_CODES[dt_key]
        if all(isinstance(d, int) and not isinstance(d, bool) for d in spec.shape):
            inferred_shapes[inp_id] = tuple(
                int(d) for d in spec.shape if isinstance(d, int) and not isinstance(d, bool)
            )

    alias_map: dict[str, str] = {}
    elided_cast_ids: list[str] = []
    edges_dirty: bool = False

    for node in list(graph.nodes.values()):
        if alias_map and node.inputs:
            node.inputs = [_resolve_node_alias(inp, alias_map) for inp in node.inputs]

        if node.op_type == "Square" and len(node.inputs) == 1:
            src_in = node.inputs[0]
            node.op_type = "Mul"
            node.inputs = [src_in, src_in]
            node.attributes = {}
            node.domain = "ai.onnx"
            edges_dirty = True
        elif node.op_type in ("Permute", "Transpose"):
            raw_perm = node.attributes.get(
                "perm",
                node.attributes.get("dims", node.attributes.get("axes")),
            )
            node.op_type = "Transpose"
            node.domain = "ai.onnx"
            if isinstance(raw_perm, (list, tuple)):
                node.attributes = {
                    "perm": [
                        int(d) for d in raw_perm if isinstance(d, int) and not isinstance(d, bool)
                    ]
                }
            else:
                node.attributes = {}
        elif node.op_type in op_renames:
            node.op_type = op_renames[node.op_type]
            node.domain = "ai.onnx"
        elif node.op_type in unary_reductions and len(node.inputs) == 1:
            node.op_type = unary_reductions[node.op_type]
            node.domain = "ai.onnx"
            node.attributes.pop("dtype", None)
            raw_ax = node.attributes.pop("axis", None)
            if isinstance(raw_ax, int) and not isinstance(raw_ax, bool):
                node.attributes["axes"] = [raw_ax]
            elif isinstance(raw_ax, (list, tuple)):
                node.attributes["axes"] = list(raw_ax)
            node.attributes["keepdims"] = 1 if bool(node.attributes.get("keepdims", False)) else 0
        elif node.op_type in (
            "ReduceSum",
            "ReduceMean",
            "ReduceMax",
            "ReduceMin",
            "ReduceProd",
        ):
            node.domain = "ai.onnx"

        if node.op_type == "Cast":
            node.domain = "ai.onnx"
            if "to" not in node.attributes:
                raw_dt = node.attributes.pop("dtype", "float32")
                dt_str = (
                    raw_dt.value
                    if isinstance(raw_dt, (CompilerDType, IrDType, DType))
                    else str(raw_dt).lower().split(".")[-1]
                )
                node.attributes["to"] = _ONNX_DTYPE_CODES.get(dt_str, 1)
        elif node.op_type == "Reshape":
            node.domain = "ai.onnx"
            if "newshape" in node.attributes:
                new_shp = node.attributes.pop("newshape")
                node.attributes["shape"] = new_shp
        elif node.op_type in ("Squeeze", "Unsqueeze"):
            node.domain = "ai.onnx"
            if "axis" in node.attributes:
                sq_ax = node.attributes.pop("axis")
                node.attributes["axes"] = (
                    [sq_ax] if isinstance(sq_ax, int) and not isinstance(sq_ax, bool) else sq_ax
                )
        elif node.op_type == "Slice" and node.inputs:
            node.domain = "ai.onnx"
            sl_in_shape = inferred_shapes.get(node.inputs[0].split(":", 1)[0])
            raw_st = node.attributes.get("starts")
            raw_en = node.attributes.get("ends")
            raw_ax_sl = node.attributes.get("axes")
            raw_sp = node.attributes.get("steps")
            if (
                sl_in_shape
                and isinstance(raw_st, (list, tuple))
                and isinstance(raw_en, (list, tuple))
                and isinstance(raw_ax_sl, (list, tuple))
                and len(raw_ax_sl) < len(sl_in_shape)
            ):
                rank = len(sl_in_shape)
                full_st = [0] * rank
                full_en = [int(d) for d in sl_in_shape]
                full_sp = [1] * rank
                for k_i, ax_item in enumerate(raw_ax_sl):
                    ax_int = (
                        int(ax_item)
                        if isinstance(ax_item, int) and not isinstance(ax_item, bool)
                        else 0
                    )
                    norm_a = ax_int if ax_int >= 0 else rank + ax_int
                    dim_sz = sl_in_shape[norm_a]
                    st_v = (
                        int(raw_st[k_i])
                        if k_i < len(raw_st)
                        and isinstance(raw_st[k_i], int)
                        and not isinstance(raw_st[k_i], bool)
                        else 0
                    )
                    en_v = (
                        int(raw_en[k_i])
                        if k_i < len(raw_en)
                        and isinstance(raw_en[k_i], int)
                        and not isinstance(raw_en[k_i], bool)
                        else dim_sz
                    )
                    sp_v = (
                        int(raw_sp[k_i])
                        if isinstance(raw_sp, (list, tuple))
                        and k_i < len(raw_sp)
                        and isinstance(raw_sp[k_i], int)
                        and not isinstance(raw_sp[k_i], bool)
                        else 1
                    )
                    if st_v < 0:
                        st_v = max(0, dim_sz + st_v)
                    if en_v < 0:
                        en_v = max(0, dim_sz + en_v)
                    if en_v > dim_sz:
                        en_v = dim_sz
                    full_st[norm_a] = st_v
                    full_en[norm_a] = en_v
                    full_sp[norm_a] = sp_v
                node.attributes = {
                    "starts": full_st,
                    "ends": full_en,
                    "axes": list(range(rank)),
                    "steps": full_sp,
                }

        if node.shape_metadata is not None and all(
            isinstance(d, int) and not isinstance(d, bool) for d in node.shape_metadata
        ):
            inferred_shapes[node.id] = tuple(
                int(d)
                for d in node.shape_metadata
                if isinstance(d, int) and not isinstance(d, bool)
            )

        # Propagate known ONNX dtype codes and elide no-op identity Cast nodes
        if node.op_type == "Input":
            raw_in_dt = node.attributes.get("dtype")
            if isinstance(raw_in_dt, str):
                dt_k = raw_in_dt.lower().split(".")[-1]
                if dt_k in _ONNX_DTYPE_CODES:
                    inferred_dtypes[node.id] = _ONNX_DTYPE_CODES[dt_k]
        elif node.op_type == "Constant":
            raw_c_dt = node.attributes.get("dtype")
            if isinstance(raw_c_dt, str) and raw_c_dt.lower() in _ONNX_DTYPE_CODES:
                inferred_dtypes[node.id] = _ONNX_DTYPE_CODES[raw_c_dt.lower()]
            else:
                val_code = _infer_constant_onnx_dtype_code(node.attributes.get("value"))
                if val_code is not None:
                    inferred_dtypes[node.id] = val_code
        elif node.op_type == "Cast" and len(node.inputs) == 1:
            to_attr = node.attributes.get("to")
            to_code: int | None = (
                to_attr
                if isinstance(to_attr, int) and not isinstance(to_attr, bool)
                else _ONNX_DTYPE_CODES.get(str(to_attr).lower())
            )
            src_base = node.inputs[0].split(":", 1)[0]
            src_code = inferred_dtypes.get(src_base)
            if to_code is not None and src_code is not None and to_code == src_code:
                alias_map[node.id] = node.inputs[0]
                elided_cast_ids.append(node.id)
                edges_dirty = True
                continue
            if to_code is not None:
                inferred_dtypes[node.id] = to_code
        elif node.op_type in (
            "Equal",
            "NotEqual",
            "Less",
            "LessOrEqual",
            "Greater",
            "GreaterOrEqual",
            "And",
            "Or",
            "Xor",
            "Not",
            "IsNaN",
            "IsInf",
        ):
            inferred_dtypes[node.id] = 9
        elif node.op_type == "Where" and len(node.inputs) >= 2:
            x_base = node.inputs[1].split(":", 1)[0]
            if x_base in inferred_dtypes:
                inferred_dtypes[node.id] = inferred_dtypes[x_base]
        elif node.op_type in ("ArgMax", "ArgMin", "Shape", "NonZero"):
            inferred_dtypes[node.id] = 7
        elif node.inputs:
            in0_base = node.inputs[0].split(":", 1)[0]
            if in0_base in inferred_dtypes:
                inferred_dtypes[node.id] = inferred_dtypes[in0_base]

    if elided_cast_ids:
        for dead_id in elided_cast_ids:
            graph.nodes.pop(dead_id, None)
        for surv_node in graph.nodes.values():
            if surv_node.inputs:
                surv_node.inputs = [_resolve_node_alias(inp, alias_map) for inp in surv_node.inputs]
        graph.outputs = [_resolve_node_alias(out_id, alias_map) for out_id in graph.outputs]

    rank_sensitive_ops: frozenset[str] = frozenset(
        {
            "Add",
            "Sub",
            "Mul",
            "Div",
            "Max",
            "Min",
            "Pow",
            "Equal",
            "NotEqual",
            "Less",
            "LessOrEqual",
            "Greater",
            "GreaterOrEqual",
            "Where",
        }
    )
    rank_pad_cache: dict[tuple[str, tuple[int, ...]], str] = {}
    rebuilt_nodes: dict[str, LogicalNode] = {}
    pad_idx = 0
    rank_padded = False
    for nid, surv_node in graph.nodes.items():
        target_shape = inferred_shapes.get(nid, ())
        target_rank = len(target_shape)
        if surv_node.op_type == "Concat" and target_rank >= 2 and surv_node.inputs:
            raw_c_ax = surv_node.attributes.get("axis", 0)
            c_ax = (
                int(raw_c_ax) if isinstance(raw_c_ax, int) and not isinstance(raw_c_ax, bool) else 0
            )
            norm_c_ax = c_ax if c_ax >= 0 else target_rank + c_ax
            if 0 < norm_c_ax < target_rank and all(
                len(inferred_shapes.get(inp.split(":", 1)[0], ())) == target_rank
                for inp in surv_node.inputs
            ):
                perm_front = [norm_c_ax, *[idx for idx in range(target_rank) if idx != norm_c_ax]]
                perm_back = [*range(1, norm_c_ax + 1), 0, *range(norm_c_ax + 1, target_rank)]
                front_inputs: list[str] = []
                for inp_ref in surv_node.inputs:
                    in_s = inferred_shapes[inp_ref.split(":", 1)[0]]
                    front_in_s = tuple(in_s[p] for p in perm_front)
                    pad_idx += 1
                    tr_in_id = f"concat_tr_{pad_idx}"
                    rebuilt_nodes[tr_in_id] = LogicalNode(
                        id=tr_in_id,
                        op_type="Transpose",
                        domain="ai.onnx",
                        inputs=[inp_ref],
                        outputs=[tr_in_id],
                        attributes={"perm": perm_front},
                        shape_metadata=front_in_s,
                    )
                    inferred_shapes[tr_in_id] = front_in_s
                    front_inputs.append(tr_in_id)
                front_out_s = tuple(target_shape[p] for p in perm_front)
                pad_idx += 1
                cat0_id = f"concat_ax0_{pad_idx}"
                rebuilt_nodes[cat0_id] = LogicalNode(
                    id=cat0_id,
                    op_type="Concat",
                    domain="ai.onnx",
                    inputs=front_inputs,
                    outputs=[cat0_id],
                    attributes={"axis": 0},
                    shape_metadata=front_out_s,
                )
                inferred_shapes[cat0_id] = front_out_s
                surv_node.op_type = "Transpose"
                surv_node.domain = "ai.onnx"
                surv_node.inputs = [cat0_id]
                surv_node.attributes = {"perm": perm_back}
                rebuilt_nodes[nid] = surv_node
                rank_padded = True
                continue
        if surv_node.op_type in rank_sensitive_ops and target_rank >= 1 and surv_node.inputs:
            updated_inputs: list[str] = []
            for inp_ref in surv_node.inputs:
                base_ref = inp_ref.split(":", 1)[0]
                in_shape = inferred_shapes.get(base_ref)
                if in_shape is not None and len(in_shape) < target_rank:
                    pad_shape = (1,) * (target_rank - len(in_shape)) + in_shape
                    cache_key = (inp_ref, pad_shape)
                    cached_pad = rank_pad_cache.get(cache_key)
                    if cached_pad is None:
                        pad_idx += 1
                        cached_pad = f"bcast_pad_{pad_idx}"
                        rank_pad_cache[cache_key] = cached_pad
                        rebuilt_nodes[cached_pad] = LogicalNode(
                            id=cached_pad,
                            op_type="Reshape",
                            domain="ai.onnx",
                            inputs=[inp_ref],
                            outputs=[cached_pad],
                            attributes={"shape": list(pad_shape)},
                            shape_metadata=pad_shape,
                        )
                        inferred_shapes[cached_pad] = pad_shape
                        rank_padded = True
                    updated_inputs.append(cached_pad)
                else:
                    updated_inputs.append(inp_ref)
            surv_node.inputs = updated_inputs
        rebuilt_nodes[nid] = surv_node

    if rank_padded:
        graph.nodes.clear()
        graph.nodes.update(rebuilt_nodes)
        edges_dirty = True

    if edges_dirty:
        graph.edges = [
            LogicalEdge(source=inp.split(":", 1)[0], target=nid, target_idx=in_idx)
            for nid, surv_node in graph.nodes.items()
            for in_idx, inp in enumerate(surv_node.inputs)
        ]


def _extract_non_trainable_list(
    all_list: Sequence[PyTree],
    trainable_list: Sequence[PyTree],
) -> list[PyTree]:
    """Extract non-trainable subtrees from aligned container sequences `all_list` and `trainable_list`.

    Args:
        all_list: Sequence from `mod.parameters()`.
        trainable_list: Sequence from `mod.trainable_parameters()`.

    Returns:
        Aligned list containing non-trainable subtrees if any element holds non-trainable buffers,
        else an empty list.

    """
    out_items: list[PyTree] = []
    has_any = False
    for idx, val in enumerate(all_list):
        tr_sub: PyTree = trainable_list[idx] if idx < len(trainable_list) else {}
        if isinstance(val, dict) and isinstance(tr_sub, dict):
            sub_buf = _extract_non_trainable_pytree(val, tr_sub)
            if sub_buf:
                has_any = True
            out_items.append(sub_buf)
        elif isinstance(val, (list, tuple)) and isinstance(tr_sub, (list, tuple)):
            sub_list = _extract_non_trainable_list(val, tr_sub)
            if sub_list:
                has_any = True
            out_items.append(sub_list)
        else:
            out_items.append({})
    return out_items if has_any else []


def _extract_non_trainable_pytree(
    all_params: dict[str, PyTree],
    trainable_params: dict[str, PyTree],
) -> dict[str, PyTree]:
    """Compute the complementary non-trainable/frozen parameter `PyTree` of a `Module`.

    Args:
        all_params: Full `mod.parameters()` dictionary.
        trainable_params: Filtered `mod.trainable_parameters()` dictionary.

    Returns:
        Nested dictionary containing only frozen or non-trainable `array` leaves.

    """
    buffers: dict[str, PyTree] = {}
    for k, val in all_params.items():
        if k not in trainable_params:
            buffers[k] = val
        else:
            tr_sub = trainable_params[k]
            if isinstance(val, dict) and isinstance(tr_sub, dict):
                sub_buf = _extract_non_trainable_pytree(val, tr_sub)
                if sub_buf:
                    buffers[k] = sub_buf
            elif isinstance(val, (list, tuple)) and isinstance(tr_sub, (list, tuple)):
                sub_list = _extract_non_trainable_list(val, tr_sub)
                if sub_list:
                    buffers[k] = sub_list
    return buffers


def _extract_container_registered_buffers(container: ModuleAttrValue) -> PyTree:
    """Recursively extract registered `_buffers` from nested `list`, `tuple`, or `dict` module containers.

    Args:
        container: Candidate sequence or mapping of `Module` or nested containers.

    Returns:
        Nested `list` or `dict` of registered buffer `array`s, or empty container when none exist.

    """
    if isinstance(container, (list, tuple)):
        out_seq: list[PyTree] = []
        has_any = False
        for item in container:
            if isinstance(item, Module):
                sub = _extract_registered_buffers(item)
                if sub:
                    has_any = True
                out_seq.append(sub)
            elif isinstance(item, (list, tuple, dict)) and _is_param_container(item):
                sub_c = _extract_container_registered_buffers(item)
                if sub_c:
                    has_any = True
                out_seq.append(sub_c)
            else:
                out_seq.append({})
        return out_seq if has_any else []

    if isinstance(container, dict):
        out_dict: dict[str, PyTree] = {}
        for k, v in container.items():
            if isinstance(v, Module):
                sub_d = _extract_registered_buffers(v)
                if sub_d:
                    out_dict[k] = sub_d
            elif isinstance(v, (list, tuple, dict)) and _is_param_container(v):
                sub_cd = _extract_container_registered_buffers(v)
                if sub_cd:
                    out_dict[k] = sub_cd
        return out_dict
    return {}


def _extract_registered_buffers(mod: Module) -> dict[str, PyTree]:
    """Recursively collect private/registered buffer `array`s (`_cos_cache`, `_sin_cache`, `_causal_bias`) from `mod`.

    Args:
        mod: Target `zero_mlx.nn.Module` instance.

    Returns:
        Nested dictionary containing registered buffer `array` leaves.

    """
    buf_keys = mod._get_buffer_set()
    state = mod._state_dict()
    out: dict[str, PyTree] = {}
    for k in sorted(buf_keys):
        val = state.get(k)
        if isinstance(val, array):
            out[k] = val
    for k, val in state.items():
        if k.startswith("_") or k == "training":
            continue
        if isinstance(val, Module):
            sub = _extract_registered_buffers(val)
            if sub:
                out[k] = sub
        elif isinstance(val, (list, tuple, dict)) and _is_param_container(val):
            sub_c = _extract_container_registered_buffers(val)
            if sub_c:
                out[k] = sub_c
    return out


def _extract_all_non_trainable_buffers(mod: Module) -> dict[str, PyTree]:
    """Extract the complete non-trainable buffer `PyTree` (frozen public parameters + registered buffers) of `mod`.

    Args:
        mod: Target `zero_mlx.nn.Module` instance.

    Returns:
        Merged nested dictionary of all non-trainable `array` leaves on `mod`.

    """
    pub_non_train = _extract_non_trainable_pytree(mod.parameters(), mod.trainable_parameters())
    reg_buffers = _extract_registered_buffers(mod)
    merged = tree_merge(pub_non_train, reg_buffers)
    return merged if isinstance(merged, dict) else {}


def functionalize_mlx_module(
    mod: Module,
) -> Result[CompilerDomainError, FunctionalizedModule[Module]]:
    """Decompose a stateful `zero_mlx.nn.Module` into a pure `FunctionalizedModule[Module]`.

    Args:
        mod: Frontend `zero_mlx.nn.Module` instance to functionalize.

    Returns:
        `Ok(FunctionalizedModule)` separating trainable parameters, frozen buffers, pure forward, and
        pure reconstruction, or `Err(FrontendLiftFault)` if `mod` is not callable.

    """
    if not isinstance(mod, CallableModuleProtocol):
        return Err(
            FrontendLiftFault(
                source_span=None,
                node_type=type(mod).__name__,
                reason="Module does not implement __call__",
            )
        )

    train_p = mod.trainable_parameters()
    non_train_p = _extract_all_non_trainable_buffers(mod)

    trainable_tt: TensorTree = _pytree_to_tensor_tree(train_p)
    buffers_tt: TensorTree = _pytree_to_tensor_tree(non_train_p)

    def _clone_with_trees(
        new_trainable: TensorTree,
        new_buffers: TensorTree,
    ) -> Module:
        """Clone `mod` and apply `new_buffers` and `new_trainable` without mutating `mod`.

        Args:
            new_trainable: Trainable parameter `TensorTree`.
            new_buffers: Non-trainable buffer `TensorTree`.

        Returns:
            Cloned `Module` instance populated with the provided trees.

        """
        cloned: Module = copy.deepcopy(mod)
        buf_py = _tensor_tree_to_pytree(new_buffers)
        if isinstance(buf_py, dict) and buf_py:
            cloned.update(buf_py, strict=False)
        tr_py = _tensor_tree_to_pytree(new_trainable)
        if isinstance(tr_py, dict) and tr_py:
            cloned.update(tr_py, strict=False)
        return cloned

    def _reconstruct(
        new_trainable: TensorTree,
        new_buffers: TensorTree,
    ) -> Result[CompilerDomainError, Module]:
        """Reconstruct a fresh `Module` copy populated with `new_trainable` and `new_buffers`.

        Args:
            new_trainable: Trainable parameter `TensorTree`.
            new_buffers: Non-trainable buffer `TensorTree`.

        Returns:
            `Ok(Module)` holding the reconstructed state without mutating `mod`.

        """
        cloned_mod = _clone_with_trees(new_trainable, new_buffers)
        return Ok(cloned_mod)

    def _pure_forward(
        params_in: TensorTree,
        buffers_in: TensorTree,
        inputs: tuple[Tensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute `mod` purely on `(params_in, buffers_in, inputs)` without side effects.

        Args:
            params_in: Trainable parameter `TensorTree`.
            buffers_in: Non-trainable buffer `TensorTree`.
            inputs: Tuple of canonical input `Tensor` arguments.

        Returns:
            `Ok((outputs_tree, updated_buffers_tree))`.

        """
        rebuilt_mod = _clone_with_trees(params_in, buffers_in)
        mlx_inputs = tuple(_wrap_traced_input_tensor(t) for t in inputs)
        with _allow_traced_buffer_mutation():
            raw_out = rebuilt_mod._call_forward(*mlx_inputs)
        if global_tracing_state.active_graph is not None:
            _canonicalize_traced_graph_nodes(global_tracing_state.active_graph)
        out_tree: TensorTree = (
            tuple(item._tensor for item in raw_out)
            if isinstance(raw_out, tuple)
            else raw_out._tensor
        )
        updated_non_train = _extract_all_non_trainable_buffers(rebuilt_mod)
        return Ok((out_tree, _pytree_to_tensor_tree(updated_non_train)))

    return Ok(
        FunctionalizedModule(
            trainable_params=trainable_tt,
            non_trainable_buffers=buffers_tt,
            pure_forward=_pure_forward,
            reconstruct=_reconstruct,
        )
    )


_GQA_PROJ_SEGMENT_ALIASES: dict[str, str] = {
    "q_proj": "query_proj",
    "k_proj": "key_proj",
    "v_proj": "value_proj",
    "o_proj": "out_proj",
}


def _collect_module_leaf_arrays(mod: Module) -> dict[str, array]:
    """Collect all dotted parameter and registered-buffer leaf `array`s present on `mod`.

    Args:
        mod: Target `zero_mlx.nn.Module` instance.

    Returns:
        Mapping from dotted parameter/buffer path to its current `zero_mlx.array` leaf.

    """
    combined = tree_merge(mod.parameters(), _extract_registered_buffers(mod))
    raw_flat = tree_flatten(combined)
    pairs = raw_flat if isinstance(raw_flat, list) else []
    return {k: v for k, v in pairs if k and isinstance(v, array)}


def _normalize_mlx_param_path(path: str, existing_leaves: Mapping[str, array]) -> str:
    """Normalize `q_proj`/`k_proj`/`v_proj`/`o_proj` segment aliases in `path` when needed.

    Args:
        path: Candidate dotted parameter or buffer path.
        existing_leaves: Known leaf paths on the target `Module`.

    Returns:
        Resolved path matching `existing_leaves` if an alias applies, else `path`.

    """
    if path in existing_leaves:
        return path
    remapped = ".".join(_GQA_PROJ_SEGMENT_ALIASES.get(seg, seg) for seg in path.split("."))
    return remapped if remapped in existing_leaves else path


def _assign_container_path_leaf(
    container: ModuleAttrValue,
    parts: Sequence[str],
    new_arr: array,
) -> ModuleAttrValue:
    """Recursively update a single leaf `array` inside a `Module`, `dict`, `list`, or `tuple`.

    Args:
        container: Current `Module` or container node along `parts`.
        parts: Remaining path segments to the target leaf.
        new_arr: Hydrated `zero_mlx.array` leaf value.

    Returns:
        Updated container or `Module` storing `new_arr` at `parts`.

    """
    head = parts[0]
    rest = parts[1:]
    if isinstance(container, Module):
        if not rest:
            container[head] = new_arr
        else:
            container[head] = _assign_container_path_leaf(container.get(head), rest, new_arr)
        return container
    if isinstance(container, dict):
        updated_dict: dict[str, ModuleAttrValue] = dict(container)
        updated_dict[head] = (
            new_arr
            if not rest
            else _assign_container_path_leaf(updated_dict.get(head), rest, new_arr)
        )
        return updated_dict
    if isinstance(container, (list, tuple)):
        idx = int(head)
        items: list[ModuleAttrValue] = list(container)
        items[idx] = new_arr if not rest else _assign_container_path_leaf(items[idx], rest, new_arr)
        if isinstance(container, list):
            container[:] = items
            return container
        return tuple(items)
    return new_arr


def hydrate_mlx_module_from_archive(
    module: _ModT,
    archive: FrozenTensorArchive,
    mapping: Mapping[str, str],
    *,
    transpose_linear: Sequence[str] = (),
    permute_conv_hwio_to_ohwi: Sequence[str] = (),
) -> Result[CompilerDomainError, _ModT]:
    """Populate nested `zero_mlx.nn.Module` weights and buffers directly from a `FrozenTensorArchive`.

    Args:
        module: Target `zero_mlx.nn.Module` instance whose parameters/buffers are hydrated.
        archive: Canonical `FrozenTensorArchive` holding flat `float` payloads.
        mapping: Mapping from dotted module parameter/buffer paths to archive entry keys
            (also accepts `{archive_key: module_path}` when unambiguous).
        transpose_linear: Module paths or archive keys whose 2-D `(in, out)` archive weights
            should be transposed to MLX `Linear` `(out, in)` layout.
        permute_conv_hwio_to_ohwi: Module paths or archive keys whose 4-D `HWIO` archive kernels
            should be permuted via `permute_4d_conv_kernel` into MLX `Conv2d` `OHWI` layout.

    Returns:
        `Ok(module)` after atomic hydration, or `Err(CompilerDomainError)` on missing keys or shape mismatches.

    """
    existing_leaves = _collect_module_leaf_arrays(module)
    archive_dict = archive.to_dict()
    transpose_set = set(transpose_linear)
    conv_perm_set = set(permute_conv_hwio_to_ohwi)
    staged_updates: list[tuple[str, array]] = []

    for raw_k, raw_v in mapping.items():
        norm_k = _normalize_mlx_param_path(raw_k, existing_leaves)
        norm_v = _normalize_mlx_param_path(raw_v, existing_leaves)
        if norm_k in existing_leaves:
            target_path = norm_k
            archive_key = raw_v
        elif norm_v in existing_leaves and raw_k in archive_dict:
            target_path = norm_v
            archive_key = raw_k
        else:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_mlx.hydrate",
                    invariant="valid_module_parameter_path",
                    context=f"Module '{type(module).__name__}' has no parameter or buffer '{raw_k}'",
                )
            )

        if archive_key not in archive_dict:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_mlx.hydrate",
                    invariant="archive_key_present",
                    context=f"Archive missing key '{archive_key}' mapped to '{target_path}'",
                )
            )

        target_arr = existing_leaves[target_path]
        target_shape = tuple(int(d) for d in target_arr.shape)
        expected_numel = math.prod(target_shape)
        flat_vals = archive_dict[archive_key]
        if len(flat_vals) != expected_numel:
            return Err(
                ShapeDTypeFault(
                    node_id=None,
                    op_type=OpName("hydrate_mlx_module_from_archive"),
                    expected=f"numel={expected_numel} for shape {list(target_shape)}",
                    actual=f"numel={len(flat_vals)}",
                    reason=f"Archive entry '{archive_key}' size mismatch for '{target_path}'",
                )
            )

        do_transpose = bool({raw_k, raw_v, target_path, archive_key} & transpose_set)
        do_conv_perm = bool({raw_k, raw_v, target_path, archive_key} & conv_perm_set)
        with ConfigContext(eager_mode=True):
            if do_transpose:
                if len(target_shape) != 2:
                    return Err(
                        ShapeDTypeFault(
                            node_id=None,
                            op_type=OpName("hydrate_mlx_module_from_archive"),
                            expected="2-D linear weight",
                            actual=f"shape {list(target_shape)}",
                            reason=f"transpose_linear requires a 2-D parameter at '{target_path}'",
                        )
                    )
                src_2d = build_float_tensor(flat_vals, (target_shape[1], target_shape[0]))
                built_t = sf.permute(src_2d, dims=(1, 0))
            elif do_conv_perm:
                if len(target_shape) != 4:
                    return Err(
                        ShapeDTypeFault(
                            node_id=None,
                            op_type=OpName("hydrate_mlx_module_from_archive"),
                            expected="4-D conv kernel",
                            actual=f"shape {list(target_shape)}",
                            reason=f"permute_conv_hwio_to_ohwi requires a 4-D parameter at '{target_path}'",
                        )
                    )
                hwio_shape = (target_shape[1], target_shape[2], target_shape[3], target_shape[0])
                src_4d = build_float_tensor(flat_vals, hwio_shape)
                built_t = permute_4d_conv_kernel(
                    src_4d,
                    ConvKernelLayout.HWIO,
                    ConvKernelLayout.OHWI,
                )
            else:
                built_t = build_float_tensor(flat_vals, target_shape)
            staged_updates.append((target_path, array(built_t, dtype=target_arr.dtype)))

    for target_path, hydrated_arr in staged_updates:
        _ = _assign_container_path_leaf(module, target_path.split("."), hydrated_arr)

    return Ok(module)


ZERO_MLX_DIALECT_CONTRACT: FrontendDialectContract[array, DType, Device, Module, array] = (
    FrontendDialectContract(
        dialect_name="mlx",
        spatial_layout=SpatialLayout.NHWC,
        state_paradigm=StateParadigm.TREE_MODULE,
        tensor_iso=MLX_TENSOR_ISO,
        dtype_codec=MLX_DTYPE_CODEC,
        device_codec=MLX_DEVICE_CODEC,
        functionalize_module=functionalize_mlx_module,
        rng_discipline=MLX_RNG_DISCIPLINE,
    )
)

ZERO_MLX_EQUALITY_WITNESSES: DialectEqualityWitnesses[array, DType, Device, array] = (
    DialectEqualityWitnesses(
        frontend_tensor_eq=MLX_ARRAY_EQ,
        compiler_tensor_eq=COMPILER_TENSOR_EXACT_EQ,
        dtype_eq=MLX_DTYPE_EQ,
        device_eq=MLX_DEVICE_EQ,
        rng_eq=MLX_PRNG_EQ,
    )
)


def build_default_mlx_law_samples(
    sample_modules: Sequence[Module],
    sample_input: array,
) -> DialectLawSamples[array, DType, Device, Module, array]:
    """Build a `DialectLawSamples` bundle covering representative MLX tensors, dtypes, devices, modules, and PRNG keys.

    Args:
        sample_modules: Sequence of `zero_mlx.nn.Module` instances accepting `sample_input`.
        sample_input: Sample input `zero_mlx.array` matching `sample_modules`.

    Returns:
        Populated `DialectLawSamples` record ready for `verify_frontend_dialect_laws`.

    """
    f_tensors: tuple[array, ...] = (
        array([1.0, -2.5], dtype=DType.float32),
        array([[1, 2], [3, 4]], dtype=DType.int32),
        array([True, False], dtype=DType.bool_),
    )
    c_tensors: tuple[Tensor, ...] = tuple(t._tensor for t in f_tensors)
    f_dtypes: tuple[DType, ...] = (
        DType.bool_,
        DType.int32,
        DType.float16,
        DType.float32,
        DType.uint32,
    )
    c_dtypes: tuple[CompilerDType, ...] = tuple(to_switcheroo_dtype(d) for d in f_dtypes)
    f_devices: tuple[Device, ...] = (Device(DeviceType.cpu, 0), Device(DeviceType.gpu, 0))
    c_devices: tuple[CompilerDevice, ...] = (
        CompilerDevice(CompilerDeviceType.CPU, 0),
        CompilerDevice(CompilerDeviceType.GPU, 0),
    )
    rng_samples: tuple[array, ...] = (prng_key(0), prng_key(42))
    return DialectLawSamples(
        frontend_tensors=f_tensors,
        compiler_tensors=c_tensors,
        frontend_dtypes=f_dtypes,
        compiler_dtypes=c_dtypes,
        frontend_devices=f_devices,
        compiler_devices=c_devices,
        sample_modules=tuple(sample_modules),
        sample_inputs=(sample_input._tensor,),
        sample_rngs=rng_samples,
    )


def verify_zero_mlx_dialect_laws(
    sample_modules: Sequence[Module],
    sample_input: array,
) -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify all 5 algebraic axes of `ZERO_MLX_DIALECT_CONTRACT` against `sample_modules`.

    Args:
        sample_modules: Representative `zero_mlx.nn.Module` instances to test state functionalization.
        sample_input: Sample forward input `array` compatible with `sample_modules`.

    Returns:
        `Valid(None)` when every isomorphism, codec, PRNG, and module functionalization law holds.

    """
    samples = build_default_mlx_law_samples(sample_modules, sample_input)
    return verify_frontend_dialect_laws(
        ZERO_MLX_DIALECT_CONTRACT,
        ZERO_MLX_EQUALITY_WITNESSES,
        samples,
    )


__all__ = [
    "COMPILER_TENSOR_EXACT_EQ",
    "MLX_ARRAY_EQ",
    "MLX_DEVICE_CODEC",
    "MLX_DEVICE_EQ",
    "MLX_DEVICE_HASH",
    "MLX_DEVICE_PRETTY",
    "MLX_DTYPE_CODEC",
    "MLX_DTYPE_EQ",
    "MLX_DTYPE_HASH",
    "MLX_DTYPE_ORD",
    "MLX_DTYPE_PRETTY",
    "MLX_DTYPE_PROMOTION_MONOID",
    "MLX_DTYPE_PROMOTION_SEMIGROUP",
    "MLX_PRNG_EQ",
    "MLX_RNG_DISCIPLINE",
    "MLX_TENSOR_ISO",
    "ZERO_MLX_DIALECT_CONTRACT",
    "ZERO_MLX_EQUALITY_WITNESSES",
    "build_default_mlx_law_samples",
    "functionalize_mlx_module",
    "hydrate_mlx_module_from_archive",
    "verify_zero_mlx_dialect_laws",
]
