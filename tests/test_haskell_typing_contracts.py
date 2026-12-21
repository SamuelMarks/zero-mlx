"""Unit and algebraic law tests for `zero_mlx._errors`, `_narrow`, `_contracts`, `export`, and MLX v0.33.0 APIs."""

from __future__ import annotations

import pathlib
from types import EllipsisType
from typing import ForwardRef, Iterator, get_args

from ml_switcheroo_compiler import (
    CompilerError,
    InvariantViolationFault,
    Tensor,
    convert_between_dialects,
    convert_tensor_between_dialects,
    verify_dialect_conversion_commutativity,
)
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.device import DeviceType as CompilerDeviceType
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import TensorConfig
from ml_switcheroo_compiler.ir.shape_system import SymInt, SymVar
from ml_switcheroo_ir import LogicalEdge, LogicalGraph, LogicalNode
from ml_switcheroo_ir.typeclasses import CodecError, Err, Ok, Ordering, Valid
import pytest

import zero_mlx as mx
from zero_mlx._contracts import (
    COMPILER_TENSOR_EXACT_EQ,
    MLX_ARRAY_EQ,
    MLX_DEVICE_CODEC,
    MLX_DEVICE_EQ,
    MLX_DEVICE_HASH,
    MLX_DEVICE_PRETTY,
    MLX_DTYPE_CODEC,
    MLX_DTYPE_EQ,
    MLX_DTYPE_HASH,
    MLX_DTYPE_ORD,
    MLX_DTYPE_PRETTY,
    MLX_DTYPE_PROMOTION_MONOID,
    MLX_PRNG_EQ,
    MLX_RNG_DISCIPLINE,
    MLX_TENSOR_ISO,
    ZERO_MLX_DIALECT_CONTRACT,
    _pytree_to_tensor_tree,
    functionalize_mlx_module,
    verify_zero_mlx_dialect_laws,
)
from zero_mlx._errors import (
    ZERO_MLX_ERROR_EQ,
    ZERO_MLX_ERROR_PRETTY,
    DeviceResolutionFault,
    DTypeResolutionFault,
    ExportCodecFault,
    ExportFileNotFoundFault,
    ExportShapeMismatchFault,
    ShapeBroadcastFault,
    TensorNarrowingFault,
    UpstreamCompilerFault,
    format_zero_mlx_error,
    raise_mlx_boundary,
    to_mlx_boundary_exception,
)
from zero_mlx._narrow import (
    array_from_interpreter_value,
    array_from_op_value,
    array_from_pytree_leaf,
    narrow_compiler_tensor,
    narrow_static_dim,
    narrow_tensor_pair,
    narrow_tensor_triple,
    require_tensor,
    require_tensor_pair,
    require_tensor_triple,
    static_shape_tuple,
)
from zero_mlx._types import IndexElement, IndexLike
from zero_mlx.array import array
from zero_mlx.device import Device, DeviceType, parse_device_spec_result
from zero_mlx.dtypes import DType, resolve_dtype_result
from zero_mlx.export import (
    EXPORT_ARCHIVE_JSON_CODEC,
    EagerOutputRecord,
    ExportArchiveRecord,
    TracedConstOutputSpec,
    TracedFunctionRecord,
    TracedNodeOutputSpec,
    _evaluate_trace_record,
    _flatten_to_scalars,
    export_function,
    import_function,
)
import zero_mlx.nn as nn
from zero_mlx.new_ops import _as_array as _new_ops_as_array


class _MockShapeOnly:
    """Minimal `ShapeProtocol`-satisfying test double for `array_from_interpreter_value`."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return 1D test shape `(2,)`.

        Returns:
            Tuple `(2,)`.

        """
        return (2,)

    def __iter__(self) -> Iterator[float]:
        """Iterate dummy scalar values.

        Returns:
            Iterator over `[1.0, 2.0]`.

        """
        return iter([1.0, 2.0])


class _NonCallableModule(nn.Module):
    """Subclass of `nn.Module` intentionally omitting `__call__` to test `FrontendLiftFault`."""


class _TupleOutputLinear(nn.Module):
    """Callable `nn.Module` returning a tuple of `array` outputs and holding a frozen buffer."""

    def __init__(self) -> None:
        """Initialize trainable `weight`, list `layers`, frozen `bias`, and child `Linear` modules."""
        super().__init__()
        self.weight = array([[2.0, 0.0], [0.0, 3.0]], dtype=mx.float32)
        self.layers = [array([1.0, 1.0], dtype=mx.float32)]
        self.bias = array([0.5, -0.5], dtype=mx.float32)
        self.linear1 = nn.Linear(2, 2)
        self.linear1.freeze()
        self.linear2 = nn.Linear(2, 2)
        self.encoder = nn.Linear(2, 2)
        self.encoder.freeze(keys="bias")
        self.freeze(keys="bias", recurse=False)

    def __call__(
        self,
        *args: array | int | float | str | bool | None,
        **kwargs: array | int | float | str | bool | None,
    ) -> tuple[array, ...]:
        """Compute `(x @ weight + bias, x)` tuple output.

        Args:
            *args: Positional arguments where `args[0]` is input `array`.
            **kwargs: Unused keyword arguments.

        Returns:
            2-tuple of `array` results.

        """
        _ = kwargs
        first = args[0]
        x = first if isinstance(first, array) else array(0.0)
        extra_layer = self.layers[0] if isinstance(self.layers, list) else array(0.0)
        extra_vec = extra_layer if isinstance(extra_layer, array) else array(0.0)
        out_lin1 = self.linear1(x) if isinstance(self.linear1, nn.Linear) else x
        out_lin2 = self.linear2(x) if isinstance(self.linear2, nn.Linear) else x
        out_enc = self.encoder(x) if isinstance(self.encoder, nn.Linear) else x
        return (
            x @ self.weight + self.bias + extra_vec,
            out_lin1 + out_lin2 + out_enc,
        )


def test_closed_error_sum_and_boundaries() -> None:
    """Verify every variant of `ZeroMlxDomainError`, formatting, witnesses, and boundary exceptions."""
    codec_err = CodecError(
        path=("root", 0),
        expected="dict",
        actual_description="int",
        message="bad wire value",
    )
    comp_err = InvariantViolationFault(
        subsystem="zero_mlx.test",
        invariant="unit_law",
        context="synthetic failure",
    )
    variants = (
        (DTypeResolutionFault(raw_input="bad_dt", reason="unknown"), ValueError),
        (DeviceResolutionFault(raw_input="tpu", reason="unsupported"), ValueError),
        (ShapeBroadcastFault(shapes=((2,), (3,)), reason="mismatch"), ValueError),
        (
            TensorNarrowingFault(operation="op", expected="Tensor", actual_type="NoneType"),
            TypeError,
        ),
        (ExportCodecFault(codec_error=codec_err), ValueError),
        (ExportFileNotFoundFault(path="/missing.mlxfn"), FileNotFoundError),
        (ExportShapeMismatchFault(file="fn.mlxfn", actual_shapes=((2, 3),)), ValueError),
        (UpstreamCompilerFault(compiler_error=comp_err), CompilerError),
    )

    for fault, exc_cls in variants:
        rendered = ZERO_MLX_ERROR_PRETTY.render(fault)
        assert rendered == format_zero_mlx_error(fault)
        assert len(rendered) > 0
        assert ZERO_MLX_ERROR_EQ.eq(fault, fault)
        projected = to_mlx_boundary_exception(fault)
        assert isinstance(projected, exc_cls)
        with pytest.raises(exc_cls):
            raise_mlx_boundary(Err(fault))

    assert raise_mlx_boundary(Ok(42)) == 42
    assert isinstance(resolve_dtype_result(CompilerDType.string), Err)
    assert isinstance(resolve_dtype_result("not_a_dtype"), Err)
    assert isinstance(parse_device_spec_result("npu"), Err)
    assert isinstance(parse_device_spec_result(99), Err)


def test_narrowing_combinators() -> None:
    """Verify total `OpValue`, `InterpreterValue`, `DimensionEntry`, and `PyTree` narrowing combinators."""
    t_base = array([1.0, 2.0], dtype=mx.float32)._tensor
    assert isinstance(narrow_compiler_tensor(t_base), Ok)
    assert isinstance(narrow_compiler_tensor(3.5), Ok)
    assert isinstance(narrow_compiler_tensor([1, 2]), Ok)
    assert isinstance(narrow_compiler_tensor(None), Err)

    with pytest.raises(TypeError):
        require_tensor(None, op_name="bad_op")

    assert isinstance(narrow_tensor_pair((t_base, t_base)), Ok)
    assert isinstance(narrow_tensor_pair((None, t_base)), Err)
    assert isinstance(narrow_tensor_pair((t_base, None)), Err)
    assert isinstance(narrow_tensor_pair((t_base,)), Err)
    p0, p1 = require_tensor_pair([t_base, 1.0])
    assert isinstance(p0, Tensor) and isinstance(p1, Tensor)

    assert isinstance(narrow_tensor_triple((t_base, t_base, t_base)), Ok)
    assert isinstance(narrow_tensor_triple((None, t_base, t_base)), Err)
    assert isinstance(narrow_tensor_triple((t_base, None, t_base)), Err)
    assert isinstance(narrow_tensor_triple((t_base, t_base, None)), Err)
    assert isinstance(narrow_tensor_triple((t_base, t_base)), Err)
    tr0, tr1, tr2 = require_tensor_triple((t_base, 2.0, [3.0]))
    assert isinstance(tr0, Tensor) and isinstance(tr1, Tensor) and isinstance(tr2, Tensor)

    assert narrow_static_dim(4) == Ok(4)
    assert narrow_static_dim("8") == Ok(8)
    assert narrow_static_dim(SymInt(5)) == Ok(5)
    assert isinstance(narrow_static_dim(True), Err)
    assert isinstance(narrow_static_dim("dyn_n"), Err)
    assert static_shape_tuple((2, "3", SymInt(4))) == (2, 3, 4)
    _ = SymVar("N")

    arr_op = array_from_op_value([1.0, 2.0], dtype=mx.float32)
    assert arr_op.tolist() == [1.0, 2.0]

    assert array_from_interpreter_value(t_base).tolist() == [1.0, 2.0]
    assert array_from_interpreter_value([(3.0,), (4.0,)]).tolist() == [[3.0], [4.0]]
    with pytest.raises(TypeError):
        array_from_interpreter_value("bad_str")
    with pytest.raises(TypeError):
        array_from_interpreter_value(["nested_bad_str"])

    class _DummyArrayProto:
        """Minimal `ArrayProtocol` and `ShapeProtocol` double."""

        @property
        def shape(self) -> tuple[int, ...]:
            """Return `(2,)`."""
            return (2,)

        @property
        def dtype(self) -> str:
            """Return `'float32'`."""
            return "float32"

        def tolist(self) -> list[float]:
            """Return `[5.0, 6.0]`."""
            return [5.0, 6.0]

    assert array_from_interpreter_value(_DummyArrayProto()).tolist() == [5.0, 6.0]
    shape_only = _MockShapeOnly()
    assert array_from_interpreter_value(shape_only).shape == (2,)

    assert array_from_pytree_leaf(array([1.0])).tolist() == [1.0]
    assert array_from_pytree_leaf(7).item() == 7
    assert array_from_pytree_leaf([1.0, 2.0]).tolist() == [1.0, 2.0]
    with pytest.raises(TypeError):
        array_from_pytree_leaf({"bad": array(1.0)})

    assert _new_ops_as_array([array([1.0, 2.0])]).tolist() == [1.0, 2.0]
    assert _new_ops_as_array([1.0, 2.0]).tolist() == [1.0, 2.0]
    assert _new_ops_as_array(4.0).item() == 4.0
    assert isinstance(_pytree_to_tensor_tree(None), Tensor)


def test_typeclass_witnesses_and_dialect_contract_laws() -> None:
    """Verify `ZERO_MLX_DIALECT_CONTRACT` laws, typeclass witnesses, and cross-dialect conversion."""
    assert MLX_DTYPE_EQ.eq(DType.float32, DType.float32)
    assert MLX_DTYPE_ORD.compare(DType.int8, DType.float32) is Ordering.LT
    assert MLX_DTYPE_ORD.compare(DType.float32, DType.int8) is Ordering.GT
    assert MLX_DTYPE_ORD.compare(DType.int32, DType.int32) is Ordering.EQ
    assert MLX_DTYPE_HASH.hash_value(DType.float32) == hash("float32")
    assert MLX_DTYPE_PRETTY.render(DType.float32) == "mlx.core.float32"
    assert MLX_DTYPE_PROMOTION_MONOID.mconcat([DType.int8, DType.float16]) == DType.float16
    assert MLX_DTYPE_PROMOTION_MONOID.mconcat([]) == DType.bool_

    cpu_dev = Device(DeviceType.cpu, 0)
    gpu_dev = Device(DeviceType.gpu, 1)
    assert MLX_DEVICE_EQ.eq(cpu_dev, Device("cpu", 0))
    assert not MLX_DEVICE_EQ.eq(cpu_dev, gpu_dev)
    assert MLX_DEVICE_HASH.hash_value(cpu_dev) == hash(cpu_dev)
    assert "Device(cpu, 0)" in MLX_DEVICE_PRETTY.render(cpu_dev)

    a1 = array([1.0, 2.0], dtype=mx.float32)
    a2 = array([1.0, 2.0], dtype=mx.int32)
    a3 = array([[1.0, 2.0]], dtype=mx.float32)
    assert MLX_ARRAY_EQ.eq(a1, array([1.0, 2.0], dtype=mx.float32))
    assert not MLX_ARRAY_EQ.eq(a1, a2)
    assert not MLX_ARRAY_EQ.eq(a1, a3)
    assert MLX_PRNG_EQ.eq(mx.random.key(7), mx.random.key(7))
    assert COMPILER_TENSOR_EXACT_EQ.eq(a1._tensor, a1._tensor)
    assert not COMPILER_TENSOR_EXACT_EQ.eq(a1._tensor, a2._tensor)

    assert isinstance(MLX_DTYPE_CODEC.decode(CompilerDType.string), Err)
    assert MLX_DEVICE_CODEC.decode(CompilerDevice("cuda", 0)) == Ok(Device(DeviceType.gpu, 0))
    assert isinstance(MLX_DEVICE_CODEC.decode(CompilerDevice(CompilerDeviceType.WEBGPU, 0)), Err)

    str_tensor = Tensor(
        ["hello"],
        TensorConfig(
            shape=(1,),
            dtype=CompilerDType.string,
            device=CompilerDevice(CompilerDeviceType.CPU, 0),
        ),
    )
    assert isinstance(MLX_TENSOR_ISO.from_target(str_tensor), Err)

    valid_key = mx.random.key(123)
    bad_key = array([1, 2, 3], dtype=mx.uint32)
    assert isinstance(MLX_RNG_DISCIPLINE.split_key(valid_key, 0), Err)
    assert isinstance(MLX_RNG_DISCIPLINE.split_key(bad_key, 2), Err)
    assert isinstance(MLX_RNG_DISCIPLINE.to_canonical_seed(bad_key), Err)
    assert isinstance(MLX_RNG_DISCIPLINE.from_canonical_seed(bad_key._tensor), Err)

    assert isinstance(functionalize_mlx_module(_NonCallableModule()), Err)

    lin = nn.Linear(2, 2)
    tup_mod = _TupleOutputLinear()
    stateless_relu = nn.ReLU()
    sample_x = array([[1.0, -1.0]], dtype=mx.float32)
    law_res = verify_zero_mlx_dialect_laws([lin, tup_mod, stateless_relu], sample_x)
    assert isinstance(law_res, Valid)

    conv_t = convert_tensor_between_dialects(
        ZERO_MLX_DIALECT_CONTRACT,
        ZERO_MLX_DIALECT_CONTRACT,
        sample_x,
    )
    assert isinstance(conv_t, Ok) and MLX_ARRAY_EQ.eq(conv_t.value, sample_x)

    f_lin_res = functionalize_mlx_module(lin)
    assert isinstance(f_lin_res, Ok)
    conv_mod = convert_between_dialects(
        ZERO_MLX_DIALECT_CONTRACT,
        ZERO_MLX_DIALECT_CONTRACT,
        lin,
        f_lin_res.value.reconstruct,
    )
    assert isinstance(conv_mod, Ok)
    comm_res = verify_dialect_conversion_commutativity(
        ZERO_MLX_DIALECT_CONTRACT,
        ZERO_MLX_DIALECT_CONTRACT,
        lin,
        f_lin_res.value.reconstruct,
        (sample_x._tensor,),
        COMPILER_TENSOR_EXACT_EQ,
    )
    assert isinstance(comm_res, Valid)


def test_export_archive_codec_and_v0325_features(tmp_path: pathlib.Path) -> None:
    """Verify `EXPORT_ARCHIVE_JSON_CODEC` branches, complex/const exports, and MLX v0.33.0 APIs.

    Args:
        tmp_path: Pytest temporary directory fixture.

    """
    assert mx.__version__ == "0.33.0"
    assert mx.core.__version__ == mx.__version__

    data = array([1.0, 2.0, 3.0, 4.0], dtype=mx.float32)
    assert float(mx.var(data, correction=1).item().real) == pytest.approx(
        float(mx.var(data, ddof=1).item().real)
    )
    assert float(mx.std(data, correction=1).item().real) == pytest.approx(
        float(mx.std(data, ddof=1).item().real)
    )
    assert float(data.var(correction=1).item().real) == pytest.approx(
        float(data.var(ddof=1).item().real)
    )
    assert float(data.std(correction=1).item().real) == pytest.approx(
        float(data.std(ddof=1).item().real)
    )

    with pytest.raises(ValueError):
        nn.RoPE(8, partial_rotary_factor=0.0)
    with pytest.raises(ValueError):
        nn.RoPE(8, partial_rotary_factor=1.5)

    x_rope = array([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]], dtype=mx.float32)
    custom_freqs = array([10.0, 100.0], dtype=mx.float32)
    rope_partial = nn.RoPE(8, freqs=custom_freqs, partial_rotary_factor=0.5)
    out_partial = rope_partial(x_rope)
    assert out_partial.shape == x_rope.shape
    assert out_partial[..., 4:].tolist() == x_rope[..., 4:].tolist()

    rope_trad = nn.RoPE(8, traditional=True, freqs=custom_freqs, partial_rotary_factor=0.5)
    out_trad = rope_trad(x_rope)
    assert out_trad.shape == x_rope.shape
    assert out_trad[..., 4:].tolist() == x_rope[..., 4:].tolist()

    rope_tiny = nn.RoPE(2, partial_rotary_factor=0.25)
    assert rope_tiny(array([[[1.0, 2.0]]], dtype=mx.float32)).tolist() == [[[1.0, 2.0]]]

    assert mx.full((2,), 1.0 + 2.0j).dtype == mx.complex64
    assert mx.can_cast(1.0, mx.float32) is True

    const_complex = array([9.0 + 2.0j], dtype=mx.complex64)

    def _const_and_complex_fn(*args: array, **kwargs: array) -> tuple[array, ...]:
        """Return a closed-over complex constant array and a traced doubled array.

        Args:
            *args: Positional `array` inputs.
            **kwargs: Keyword `array` inputs.

        Returns:
            Tuple of `(complex_constant_array, traced_scaled_array)`.

        """
        _ = kwargs
        return (const_complex, args[0] * 2.0)

    mlxfn_path = str(tmp_path / "const_complex.mlxfn")
    export_function(
        mlxfn_path,
        _const_and_complex_fn,
        array([2.0], dtype=mx.float32),
        shapeless=True,
        extra_kw=array([1.0], dtype=mx.float32),
    )
    runner = import_function(mlxfn_path)
    assert not isinstance(runner, tuple)
    out_c = runner(array([3.0, 4.0], dtype=mx.float32), extra_kw=array([1.0], dtype=mx.float32))
    assert out_c[0].dtype == mx.complex64
    assert out_c[1].tolist() == [6.0, 8.0]

    bad_json_path = tmp_path / "bad.mlxfn"
    bad_json_path.write_text("{not_valid_json", encoding="utf-8")
    with pytest.raises(ValueError):
        import_function(str(bad_json_path))

    bad_schema_path = tmp_path / "bad_schema.mlxfn"
    bad_schema_path.write_text("123", encoding="utf-8")
    with pytest.raises(ValueError):
        import_function(str(bad_schema_path))

    assert isinstance(EXPORT_ARCHIVE_JSON_CODEC.decode(123), Err)
    assert isinstance(EXPORT_ARCHIVE_JSON_CODEC.decode({"metadata": 123}), Err)
    assert isinstance(EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": 123}), Err)
    assert isinstance(EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [123]}), Err)
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"input_shapes": 123}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"input_shapes": [[True]]}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"input_shapes": ["not_a_list"]}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"kwarg_shapes": {"k": [True]}}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"graph": 123}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"out_specs": 123}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"out_specs": [123]}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"out_specs": [{"kind": "unknown"}]}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"eager_outputs": 123}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"eager_outputs": [123]}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode(
            {"trace_entries": [{"eager_outputs": [{"shape": [True]}]}]}
        ),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode(
            {"trace_entries": [{"eager_outputs": [{"shape": [1], "data": 123}]}]}
        ),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode(
            {"trace_entries": [{"eager_outputs": [{"shape": [1], "data": ["bad_scalar"]}]}]}
        ),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode(
            {
                "trace_entries": [
                    {"eager_outputs": [{"shape": [1], "data": [{"__complex__": "bad"}]}]}
                ]
            }
        ),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode({"trace_entries": [{"graph": {"nodes": "not_dict"}}]}),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode(
            {"trace_entries": [{"graph": {"nodes": {"n1": "bad_node"}}}]}
        ),
        Err,
    )
    assert isinstance(
        EXPORT_ARCHIVE_JSON_CODEC.decode(
            {
                "num_traces": True,
                "trace_entries": [
                    {
                        "kwarg_shapes": 123,
                        "out_specs": [{"kind": "const", "index": True}],
                    }
                ],
            }
        ),
        Ok,
    )

    cyclic_graph = LogicalGraph(
        name="cyclic",
        nodes={
            "n1": LogicalNode(id="n1", op_type="Abs", inputs=["n2"]),
            "n2": LogicalNode(id="n2", op_type="Abs", inputs=["n1"]),
        },
        edges=[
            LogicalEdge(source="n1", target="n2"),
            LogicalEdge(source="n2", target="n1"),
        ],
        inputs=[],
        outputs=["n1"],
    )
    fallback_rec = TracedFunctionRecord(
        input_shapes=((1,),),
        kwarg_shapes={},
        graph=cyclic_graph,
        out_specs=(TracedNodeOutputSpec(node_id="n1", dtype=DType.float32),),
        eager_outputs=(EagerOutputRecord(dtype=DType.float32, shape=(1,), flat_data=(7.0,)),),
    )
    fb_out = _evaluate_trace_record(fallback_rec, (array([1.0]),), {})
    assert fb_out[0].tolist() == [7.0]

    const_rec = TracedFunctionRecord(
        input_shapes=(),
        kwarg_shapes={},
        graph=LogicalGraph(name="empty"),
        out_specs=(TracedConstOutputSpec(const_index=0, dtype=DType.int32),),
        eager_outputs=(EagerOutputRecord(dtype=DType.int32, shape=(), flat_data=(5,)),),
    )
    archive = ExportArchiveRecord(
        shapeless=True,
        metadata={"author": "zero_mlx"},
        num_traces=1,
        trace_entries=(const_rec,),
    )
    roundtrip = EXPORT_ARCHIVE_JSON_CODEC.decode(EXPORT_ARCHIVE_JSON_CODEC.encode(archive))
    assert isinstance(roundtrip, Ok) and roundtrip.value.metadata == {"author": "zero_mlx"}
    assert _evaluate_trace_record(const_rec, (), {})[0].item() == 5
    assert _flatten_to_scalars(3.5) == (3.5,)
    assert _flatten_to_scalars([1.0, [2.0]]) == (1.0,)

    def _duplicate_out_fn(*args: array, **kwargs: array) -> tuple[array, ...]:
        """Return the same traced output tensor twice to test duplicate output node deduplication.

        Args:
            *args: Positional `array` inputs.
            **kwargs: Keyword `array` inputs.

        Returns:
            2-tuple repeating the same traced `array`.

        """
        _ = kwargs
        doubled = args[0] * 2.0
        return (doubled, doubled)

    dup_path = str(tmp_path / "dup.mlxfn")
    export_function(dup_path, _duplicate_out_fn, array([4.0], dtype=mx.float32))
    dup_runner = import_function(dup_path)
    assert not isinstance(dup_runner, tuple)
    dup_out = dup_runner(array([4.0], dtype=mx.float32))
    assert dup_out[0].tolist() == [8.0] and dup_out[1].tolist() == [8.0]


def test_anchored_ellipsis_coverage_branches() -> None:
    """Verify remaining branches in quantized matmuls, custom VJP grad, Module containers, and unique/zeros."""
    w_full = mx.ones((2, 32), dtype=mx.float32)
    q_res = mx.quantize(w_full, group_size=32, bits=4)
    assert len(q_res) == 3
    w_q, scales, biases = q_res
    x_short = mx.ones((1, 16), dtype=mx.float32)
    qmm_out = mx.quantized_matmul(
        x_short,
        w_q,
        scales,
        biases,
        transpose=True,
        group_size=32,
        bits=4,
    )
    assert qmm_out.shape == (1, 2)
    qqmm_out = mx.qqmm(x_short, w_full)
    assert qqmm_out.tolist() == [[16.0, 16.0]]

    @mx.custom_function
    def _custom_triple(*args: array, **kwargs: array) -> array:
        """Compute `args[0] * 3.0` forward value.

        Args:
            *args: Positional `array` arguments.
            **kwargs: Keyword `array` arguments.

        Returns:
            Scaled `array`.

        """
        _ = kwargs
        return args[0] * 3.0

    def _custom_triple_vjp(*args: array, **kwargs: array) -> array:
        """Compute custom VJP gradient `cotan * 7.0`.

        Args:
            *args: Positional `(primal, cotan, output)` `array` arguments.
            **kwargs: Keyword `array` arguments.

        Returns:
            Custom gradient `array`.

        """
        _ = kwargs
        return args[1] * 7.0

    _custom_triple.vjp(_custom_triple_vjp)
    grad_val = mx.grad(_custom_triple, argnums=0)(array(2.0, dtype=mx.float32))
    assert isinstance(grad_val, array) and grad_val.item() == 7.0

    container_mod = nn.Module()
    seq_children: tuple[nn.Module | array, ...] = (
        nn.Linear(2, 2),
        array([1.0, 2.0], dtype=mx.float32),
    )
    dict_children: dict[str, nn.Module | array] = {
        "sub": nn.Linear(2, 2),
        "buf": array([3.0, 4.0], dtype=mx.float32),
    }
    container_mod["seq_children"] = seq_children
    container_mod["dict_children"] = dict_children
    mapped = container_mod.filter_and_map(nn.Module.valid_parameter_filter)
    assert "seq_children" in mapped and "dict_children" in mapped

    assert mx.zeros(None).shape == ()
    assert mx.zeros(3).shape == (3,)
    u_inv = mx.unique(
        array([2, 1, 2], dtype=mx.int32),
        return_index=False,
        return_inverse=True,
        return_counts=False,
    )
    assert isinstance(u_inv, tuple) and len(u_inv) == 2
    u_idx = mx.unique(
        array([2, 1, 2], dtype=mx.int32),
        return_index=True,
        return_inverse=False,
        return_counts=False,
    )
    assert isinstance(u_idx, tuple) and len(u_idx) == 2


def test_index_element_uses_types_ellipsis_type() -> None:
    """Verify `IndexElement` and `IndexLike` use `types.EllipsisType` cleanly at runtime."""
    index_args = get_args(IndexElement)
    assert EllipsisType in index_args
    assert ForwardRef("ellipsis") not in index_args

    elem: IndexElement = ...
    idx_like: IndexLike = (..., 1)
    assert isinstance(elem, EllipsisType)

    mat = array([[1.0, 2.0], [3.0, 4.0]], dtype=mx.float32)
    assert mat[elem].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert mat[idx_like].tolist() == [2.0, 4.0]
    assert mat.at[idx_like].add(10.0).tolist() == [[1.0, 12.0], [3.0, 14.0]]
