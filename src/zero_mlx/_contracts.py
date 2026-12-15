"""GHC Core-style typeclass witnesses and `FrontendDialectContract` implementation for `zero_mlx`."""

from __future__ import annotations

import copy
from typing import Mapping, Sequence

from ml_switcheroo_compiler import (
    CheckedIso,
    CompilerDomainError,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FrontendLiftFault,
    FunctionalizedModule,
    InvariantViolationFault,
    RNGDisciplineWitness,
    ShapeDTypeFault,
    SpatialLayout,
    StateParadigm,
    Tensor,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import TensorTree
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.device import DeviceType as CompilerDeviceType
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import TensorConfig
from ml_switcheroo_compiler.tracing import ProxyTensor, global_tracing_state
from ml_switcheroo_ir import DType as IrDType, LogicalGraph, OpName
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
from zero_mlx.nn.base import CallableModuleProtocol, Module
from zero_mlx.nn.normalization import _allow_traced_buffer_mutation
import zero_mlx.ops as mx_ops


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


def _canonicalize_traced_graph_nodes(graph: LogicalGraph) -> None:
    """Canonicalize compiler-emitted `LogicalNode` op names and attributes to grounded IR schema spellings.

    Args:
        graph: Active traced `LogicalGraph` whose nodes are normalized in-place before verification.

    """
    op_renames: dict[str, str] = {
        "Matmul": "MatMul",
        "TrueDivide": "Div",
        "Divide": "Div",
        "Negative": "Neg",
        "Power": "Pow",
        "Take": "Gather",
        "ExpandDims": "Unsqueeze",
        "Concatenate": "Concat",
    }
    onnx_dtype_codes: dict[str, int] = {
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
    unary_reductions: dict[str, str] = {
        "Sum": "ReduceSum",
        "Mean": "ReduceMean",
        "Max": "ReduceMax",
        "Min": "ReduceMin",
        "Prod": "ReduceProd",
    }
    for node in graph.nodes.values():
        if node.op_type in op_renames:
            node.op_type = op_renames[node.op_type]
        elif node.op_type in unary_reductions and len(node.inputs) == 1:
            node.op_type = unary_reductions[node.op_type]
            node.attributes.pop("dtype", None)
            raw_ax = node.attributes.pop("axis", None)
            if isinstance(raw_ax, int) and not isinstance(raw_ax, bool):
                node.attributes["axes"] = [raw_ax]
            elif isinstance(raw_ax, (list, tuple)):
                node.attributes["axes"] = list(raw_ax)
            node.attributes["keepdims"] = 1 if bool(node.attributes.get("keepdims", False)) else 0

        if node.op_type == "Cast" and "to" not in node.attributes:
            raw_dt = node.attributes.pop("dtype", "float32")
            dt_str = (
                raw_dt.value
                if isinstance(raw_dt, (CompilerDType, IrDType, DType))
                else str(raw_dt).lower().split(".")[-1]
            )
            node.attributes["to"] = onnx_dtype_codes.get(dt_str, 1)
        elif node.op_type == "Reshape" and "newshape" in node.attributes:
            new_shp = node.attributes.pop("newshape")
            node.attributes["shape"] = new_shp
        elif node.op_type in ("Squeeze", "Unsqueeze") and "axis" in node.attributes:
            sq_ax = node.attributes.pop("axis")
            node.attributes["axes"] = (
                [sq_ax] if isinstance(sq_ax, int) and not isinstance(sq_ax, bool) else sq_ax
            )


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

    all_p = mod.parameters()
    train_p = mod.trainable_parameters()
    non_train_p = _extract_non_trainable_pytree(all_p, train_p)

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
        updated_non_train = _extract_non_trainable_pytree(
            rebuilt_mod.parameters(),
            rebuilt_mod.trainable_parameters(),
        )
        return Ok((out_tree, _pytree_to_tensor_tree(updated_non_train)))

    return Ok(
        FunctionalizedModule(
            trainable_params=trainable_tt,
            non_trainable_buffers=buffers_tt,
            pure_forward=_pure_forward,
            reconstruct=_reconstruct,
        )
    )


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
    "verify_zero_mlx_dialect_laws",
]
