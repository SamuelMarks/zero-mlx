"""Function export, import, and graph visualization utilities (`mlx.core.export`) for `zero_mlx`."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from types import TracebackType
from typing import IO, Callable, Protocol, Sequence, Union

from ml_switcheroo_compiler import FrontendLiftFault
from ml_switcheroo_compiler.core.config import ConfigContext
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue, as_eval_value
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.tracing import ProxyTensor, TracerSession
from ml_switcheroo_compiler.transforms import (
    PassManager,
    common_subexpression_elimination_pass,
    constant_folding_pass,
    dead_code_elimination_pass,
)
from ml_switcheroo_ir import (
    DType as IrDType,
    LogicalEdge,
    LogicalGraph,
    LogicalNode,
    TensorShape,
    TensorSpec,
    prove_acyclic_sorted,
)
from ml_switcheroo_ir.typeclasses import Codec, CodecError, Err, Ok, Result
import pydantic
from pydantic import JsonValue

from zero_mlx._errors import (
    ExportCodecFault,
    ExportFileNotFoundFault,
    ExportShapeMismatchFault,
    UpstreamCompilerFault,
    raise_mlx_boundary,
)
from zero_mlx._narrow import array_from_interpreter_value
from zero_mlx._types import ArrayInput, NestedSequence, Scalar
from zero_mlx.array import array
from zero_mlx.dtypes import DType, resolve_dtype, to_switcheroo_dtype


@dataclass(frozen=True)
class TracedNodeOutputSpec:
    """Closed output-spec variant binding an exported output slot to a traced IR `node_id`."""

    node_id: str
    dtype: DType


@dataclass(frozen=True)
class TracedConstOutputSpec:
    """Closed output-spec variant binding an exported output slot to a constant `eager_outputs` index."""

    const_index: int
    dtype: DType


TracedOutputSpec = Union[TracedNodeOutputSpec, TracedConstOutputSpec]


@dataclass(frozen=True)
class EagerOutputRecord:
    """Frozen eager fallback record storing exact dtype, shape, and flattened scalar payload."""

    dtype: DType
    shape: tuple[int, ...]
    flat_data: tuple[Scalar, ...]


@dataclass(frozen=True)
class TracedFunctionRecord:
    """Frozen algebraic record capturing a single traced function specialization."""

    input_shapes: tuple[tuple[int, ...], ...]
    kwarg_shapes: dict[str, tuple[int, ...]]
    graph: LogicalGraph
    out_specs: tuple[TracedOutputSpec, ...]
    eager_outputs: tuple[EagerOutputRecord, ...]


@dataclass(frozen=True)
class ExportArchiveRecord:
    """Frozen algebraic `.mlxfn` archive payload serialized and deserialized via `EXPORT_ARCHIVE_JSON_CODEC`."""

    shapeless: bool
    metadata: dict[str, str]
    num_traces: int
    trace_entries: tuple[TracedFunctionRecord, ...]


class ExportableFunction(Protocol):
    """Protocol for functions that can be traced and exported to `.mlxfn`."""

    def __call__(self, *args: array, **kwargs: array) -> array | tuple[array, ...]:
        """Invoke the function with positional and keyword `array` arguments.

        Args:
            *args: Positional `array` arguments.
            **kwargs: Keyword `array` arguments.

        Returns:
            Output `array` or tuple of `array` objects.

        """


class ImportedFunction(Protocol):
    """Protocol for functions imported from a `.mlxfn` file."""

    def __call__(self, *args: ArrayInput, **kwargs: ArrayInput) -> tuple[array, ...]:
        """Invoke the imported function and return a tuple of output arrays.

        Args:
            *args: Positional array inputs.
            **kwargs: Keyword array inputs.

        Returns:
            Tuple of output `array` objects.

        """


NL: str = chr(10)


def _flatten_to_scalars(raw: Scalar | list[Scalar | NestedSequence]) -> tuple[Scalar, ...]:
    """Extract flat scalar elements from a 1D reshaped `.tolist()` payload.

    Args:
        raw: Scalar or 1D list returned by `arr.reshape(-1).tolist()`.

    Returns:
        Tuple of Python `Scalar` values.

    """
    if isinstance(raw, (int, float, bool, complex)):
        return (raw,)
    out: list[Scalar] = []
    for item in raw:
        if isinstance(item, (int, float, bool, complex)):
            out.append(item)
    return tuple(out)


def _scalar_to_json(val: Scalar) -> JsonValue:
    """Encode a Python `Scalar` (including `complex`) into a JSON-compatible `JsonValue`.

    Args:
        val: Python `int`, `float`, `bool`, or `complex` scalar.

    Returns:
        JSON-serializable representation of `val`.

    """
    if isinstance(val, complex):
        return {"__complex__": [val.real, val.imag]}
    return val


def _scalar_from_json(wire: JsonValue) -> Result[CodecError, Scalar]:
    """Decode a `JsonValue` back into a Python `Scalar` (`bool`, `int`, `float`, or `complex`).

    Args:
        wire: Candidate JSON scalar or encoded complex dictionary.

    Returns:
        `Ok(Scalar)` on valid input, else `Err(CodecError)`.

    """
    if isinstance(wire, (bool, int, float)):
        return Ok(wire)
    if isinstance(wire, dict) and "__complex__" in wire:
        pair = wire["__complex__"]
        if (
            isinstance(pair, list)
            and len(pair) == 2
            and isinstance(pair[0], (int, float))
            and isinstance(pair[1], (int, float))
        ):
            return Ok(complex(float(pair[0]), float(pair[1])))
    return Err(
        CodecError(
            path=("flat_data",),
            expected="bool | int | float | encoded complex",
            actual_description=type(wire).__name__,
            message="Invalid scalar entry in exported eager output",
        )
    )


def _encode_output_spec(spec: TracedOutputSpec) -> JsonValue:
    """Serialize a `TracedOutputSpec` variant into a deterministic JSON dictionary.

    Args:
        spec: Closed `TracedOutputSpec` variant.

    Returns:
        JSON dictionary encoding `spec`.

    """
    if isinstance(spec, TracedNodeOutputSpec):
        return {"kind": "node", "id": spec.node_id, "dtype": spec.dtype.value}
    return {"kind": "const", "index": spec.const_index, "dtype": spec.dtype.value}


def _decode_output_spec(wire: JsonValue, idx: int) -> Result[CodecError, TracedOutputSpec]:
    """Deserialize a JSON dictionary into a closed `TracedOutputSpec` sum variant.

    Args:
        wire: Candidate JSON specification dictionary.
        idx: Output slot index for breadcrumb diagnostics.

    Returns:
        `Ok(TracedOutputSpec)` or `Err(CodecError)`.

    """
    if not isinstance(wire, dict):
        return Err(
            CodecError(
                path=("out_specs", idx),
                expected="dict",
                actual_description=type(wire).__name__,
                message="Output specification must be a JSON object",
            )
        )
    raw_dt = wire.get("dtype", "float32")
    dt = resolve_dtype(str(raw_dt))
    kind = wire.get("kind")
    if kind == "node" and isinstance(wire.get("id"), str):
        return Ok(TracedNodeOutputSpec(node_id=str(wire["id"]), dtype=dt))
    if kind == "const":
        raw_idx = wire.get("index", 0)
        c_idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else 0
        return Ok(TracedConstOutputSpec(const_index=c_idx, dtype=dt))
    return Err(
        CodecError(
            path=("out_specs", idx),
            expected="node or const spec",
            actual_description=str(kind),
            message="Unrecognized output specification kind",
        )
    )


def _encode_eager_record(rec: EagerOutputRecord) -> JsonValue:
    """Serialize an `EagerOutputRecord` into a JSON object.

    Args:
        rec: Frozen `EagerOutputRecord` instance.

    Returns:
        JSON dictionary representation.

    """
    shape_json: list[JsonValue] = [int(d) for d in rec.shape]
    data_json: list[JsonValue] = [_scalar_to_json(s) for s in rec.flat_data]
    return {
        "dtype": rec.dtype.value,
        "shape": shape_json,
        "data": data_json,
    }


def _decode_int_shape(wire: JsonValue, field_name: str) -> Result[CodecError, tuple[int, ...]]:
    """Decode a JSON list of non-boolean integers into a `tuple[int, ...]` shape.

    Args:
        wire: Candidate JSON array of integer dimensions.
        field_name: Field breadcrumb label.

    Returns:
        `Ok(tuple[int, ...])` or `Err(CodecError)`.

    """
    if not isinstance(wire, list):
        return Err(
            CodecError(
                path=(field_name,),
                expected="list[int]",
                actual_description=type(wire).__name__,
                message="Shape must be a JSON list of integers",
            )
        )
    dims: list[int] = []
    for pos, item in enumerate(wire):
        if not isinstance(item, int) or isinstance(item, bool):
            return Err(
                CodecError(
                    path=(field_name, pos),
                    expected="int",
                    actual_description=type(item).__name__,
                    message="Shape dimension must be a non-boolean integer",
                )
            )
        dims.append(item)
    return Ok(tuple(dims))


def _decode_eager_record(wire: JsonValue, idx: int) -> Result[CodecError, EagerOutputRecord]:
    """Deserialize a JSON object into a validated `EagerOutputRecord`.

    Args:
        wire: Candidate JSON object.
        idx: Output index for error breadcrumbs.

    Returns:
        `Ok(EagerOutputRecord)` or `Err(CodecError)`.

    """
    if not isinstance(wire, dict):
        return Err(
            CodecError(
                path=("eager_outputs", idx),
                expected="dict",
                actual_description=type(wire).__name__,
                message="Eager output entry must be a JSON object",
            )
        )
    dt = resolve_dtype(str(wire.get("dtype", "float32")))
    shp_res = _decode_int_shape(wire.get("shape", []), "shape")
    if isinstance(shp_res, Err):
        return Err(shp_res.error.prepend_path(idx).prepend_path("eager_outputs"))
    raw_data = wire.get("data", [])
    if not isinstance(raw_data, list):
        return Err(
            CodecError(
                path=("eager_outputs", idx, "data"),
                expected="list",
                actual_description=type(raw_data).__name__,
                message="Eager output data must be a JSON list",
            )
        )
    scalars: list[Scalar] = []
    for s_idx, item in enumerate(raw_data):
        sc_res = _scalar_from_json(item)
        if isinstance(sc_res, Err):
            return Err(
                sc_res.error.prepend_path(s_idx).prepend_path(idx).prepend_path("eager_outputs")
            )
        scalars.append(sc_res.value)
    return Ok(EagerOutputRecord(dtype=dt, shape=shp_res.value, flat_data=tuple(scalars)))


def _encode_trace_record(entry: TracedFunctionRecord) -> JsonValue:
    """Serialize a `TracedFunctionRecord` into a JSON-compatible dictionary.

    Args:
        entry: Frozen `TracedFunctionRecord` to encode.

    Returns:
        JSON object encoding `entry`.

    """
    in_shapes_json: list[JsonValue] = [[int(d) for d in shp] for shp in entry.input_shapes]
    kw_shapes_json: dict[str, JsonValue] = {
        k: [int(d) for d in shp] for k, shp in entry.kwarg_shapes.items()
    }
    graph_raw: JsonValue = json.loads(entry.graph.model_dump_json())
    specs_json: list[JsonValue] = [_encode_output_spec(s) for s in entry.out_specs]
    eager_json: list[JsonValue] = [_encode_eager_record(e) for e in entry.eager_outputs]
    return {
        "input_shapes": in_shapes_json,
        "kwarg_shapes": kw_shapes_json,
        "graph": graph_raw,
        "out_specs": specs_json,
        "eager_outputs": eager_json,
    }


def _decode_logical_graph(raw_graph: JsonValue, idx: int) -> Result[CodecError, LogicalGraph]:
    """Hydrate a serialized `LogicalGraph` JSON dictionary into `LogicalNode` and `LogicalEdge` models.

    Args:
        raw_graph: Candidate JSON dictionary encoding a `LogicalGraph`.
        idx: Trace entry index for error breadcrumbs.

    Returns:
        `Ok(LogicalGraph)` on valid schema, else `Err(CodecError)`.

    """
    if not isinstance(raw_graph, dict):
        return Err(
            CodecError(
                path=("trace_entries", idx, "graph"),
                expected="dict",
                actual_description=type(raw_graph).__name__,
                message="graph must be a JSON object",
            )
        )
    raw_nodes = raw_graph.get("nodes", {})
    raw_edges = raw_graph.get("edges", [])
    raw_inputs = raw_graph.get("inputs", [])
    raw_outputs = raw_graph.get("outputs", [])
    if (
        not isinstance(raw_nodes, dict)
        or not isinstance(raw_edges, list)
        or not isinstance(raw_inputs, list)
        or not isinstance(raw_outputs, list)
    ):
        return Err(
            CodecError(
                path=("trace_entries", idx, "graph"),
                expected="LogicalGraph fields",
                actual_description="invalid field container types",
                message="nodes must be dict and edges/inputs/outputs must be lists",
            )
        )
    try:
        nodes_map: dict[str, LogicalNode] = {
            str(k): LogicalNode.model_validate(v) for k, v in raw_nodes.items()
        }
        edges_list: list[LogicalEdge] = [LogicalEdge.model_validate(e) for e in raw_edges]
        return Ok(
            LogicalGraph(
                name=str(raw_graph.get("name", "exported_fn")),
                nodes=nodes_map,
                edges=edges_list,
                inputs=[str(i) for i in raw_inputs],
                outputs=[str(o) for o in raw_outputs],
            )
        )
    except (pydantic.ValidationError, ValueError, TypeError) as exc:
        return Err(
            CodecError(
                path=("trace_entries", idx, "graph"),
                expected="LogicalGraph",
                actual_description="invalid node or edge payload",
                message=str(exc),
            )
        )


def _decode_trace_record(wire: JsonValue, idx: int) -> Result[CodecError, TracedFunctionRecord]:
    """Deserialize a JSON trace object into a `TracedFunctionRecord`.

    Args:
        wire: Candidate JSON trace dictionary.
        idx: Trace index for breadcrumb diagnostics.

    Returns:
        `Ok(TracedFunctionRecord)` or `Err(CodecError)`.

    """
    if not isinstance(wire, dict):
        return Err(
            CodecError(
                path=("trace_entries", idx),
                expected="dict",
                actual_description=type(wire).__name__,
                message="Trace entry must be a JSON object",
            )
        )
    raw_in_shapes = wire.get("input_shapes", [])
    if not isinstance(raw_in_shapes, list):
        return Err(
            CodecError(
                path=("trace_entries", idx, "input_shapes"),
                expected="list[list[int]]",
                actual_description=type(raw_in_shapes).__name__,
                message="input_shapes must be a JSON list",
            )
        )
    in_shapes: list[tuple[int, ...]] = []
    for s_idx, raw_s in enumerate(raw_in_shapes):
        s_res = _decode_int_shape(raw_s, "input_shapes")
        if isinstance(s_res, Err):
            return Err(
                s_res.error.prepend_path(s_idx).prepend_path(idx).prepend_path("trace_entries")
            )
        in_shapes.append(s_res.value)

    raw_kw_shapes = wire.get("kwarg_shapes", {})
    kw_shapes: dict[str, tuple[int, ...]] = {}
    if isinstance(raw_kw_shapes, dict):
        for k, raw_ks in raw_kw_shapes.items():
            ks_res = _decode_int_shape(raw_ks, f"kwarg_shapes.{k}")
            if isinstance(ks_res, Err):
                return Err(ks_res.error.prepend_path(idx).prepend_path("trace_entries"))
            kw_shapes[str(k)] = ks_res.value

    raw_graph = wire.get("graph", {"name": "exported_fn"})
    graph_res = _decode_logical_graph(raw_graph, idx)
    if isinstance(graph_res, Err):
        return graph_res
    graph = graph_res.value

    raw_specs = wire.get("out_specs", [])
    if not isinstance(raw_specs, list):
        return Err(
            CodecError(
                path=("trace_entries", idx, "out_specs"),
                expected="list",
                actual_description=type(raw_specs).__name__,
                message="out_specs must be a JSON list",
            )
        )
    specs: list[TracedOutputSpec] = []
    for sp_idx, raw_sp in enumerate(raw_specs):
        sp_res = _decode_output_spec(raw_sp, sp_idx)
        if isinstance(sp_res, Err):
            return Err(sp_res.error.prepend_path(idx).prepend_path("trace_entries"))
        specs.append(sp_res.value)

    raw_eager = wire.get("eager_outputs", [])
    if not isinstance(raw_eager, list):
        return Err(
            CodecError(
                path=("trace_entries", idx, "eager_outputs"),
                expected="list",
                actual_description=type(raw_eager).__name__,
                message="eager_outputs must be a JSON list",
            )
        )
    eagers: list[EagerOutputRecord] = []
    for eg_idx, raw_eg in enumerate(raw_eager):
        eg_res = _decode_eager_record(raw_eg, eg_idx)
        if isinstance(eg_res, Err):
            return Err(eg_res.error.prepend_path(idx).prepend_path("trace_entries"))
        eagers.append(eg_res.value)

    return Ok(
        TracedFunctionRecord(
            input_shapes=tuple(in_shapes),
            kwarg_shapes=kw_shapes,
            graph=graph,
            out_specs=tuple(specs),
            eager_outputs=tuple(eagers),
        )
    )


def _encode_export_archive(archive: ExportArchiveRecord) -> JsonValue:
    """Encode an `ExportArchiveRecord` into a JSON wire payload.

    Args:
        archive: Frozen `ExportArchiveRecord` instance.

    Returns:
        JSON dictionary suitable for `.mlxfn` persistence.

    """
    meta_json: dict[str, JsonValue] = {str(k): str(v) for k, v in archive.metadata.items()}
    entries_json: list[JsonValue] = [_encode_trace_record(e) for e in archive.trace_entries]
    return {
        "shapeless": archive.shapeless,
        "metadata": meta_json,
        "num_traces": archive.num_traces,
        "trace_entries": entries_json,
    }


def _decode_export_archive(wire: JsonValue) -> Result[CodecError, ExportArchiveRecord]:
    """Decode a `.mlxfn` JSON wire payload into a validated `ExportArchiveRecord`.

    Args:
        wire: Parsed JSON value from `.mlxfn`.

    Returns:
        `Ok(ExportArchiveRecord)` or `Err(CodecError)`.

    """
    if not isinstance(wire, dict):
        return Err(
            CodecError(
                path=(),
                expected="dict",
                actual_description=type(wire).__name__,
                message="Top-level .mlxfn payload must be a JSON object",
            )
        )
    shapeless: bool = bool(wire.get("shapeless", False))
    raw_meta = wire.get("metadata", {})
    if not isinstance(raw_meta, dict):
        return Err(
            CodecError(
                path=("metadata",),
                expected="dict[str, str]",
                actual_description=type(raw_meta).__name__,
                message="metadata must be a JSON object",
            )
        )
    metadata: dict[str, str] = {str(k): str(v) for k, v in raw_meta.items()}
    raw_entries = wire.get("trace_entries", [])
    if not isinstance(raw_entries, list):
        return Err(
            CodecError(
                path=("trace_entries",),
                expected="list",
                actual_description=type(raw_entries).__name__,
                message="trace_entries must be a JSON list",
            )
        )
    entries: list[TracedFunctionRecord] = []
    for idx, item in enumerate(raw_entries):
        rec_res = _decode_trace_record(item, idx)
        if isinstance(rec_res, Err):
            return rec_res
        entries.append(rec_res.value)
    raw_num = wire.get("num_traces", len(entries))
    num_traces = (
        raw_num if isinstance(raw_num, int) and not isinstance(raw_num, bool) else len(entries)
    )
    return Ok(
        ExportArchiveRecord(
            shapeless=shapeless,
            metadata=metadata,
            num_traces=num_traces,
            trace_entries=tuple(entries),
        )
    )


EXPORT_ARCHIVE_JSON_CODEC: Codec[JsonValue, ExportArchiveRecord] = Codec(
    encode=_encode_export_archive,
    decode=_decode_export_archive,
)


def _trace_function_to_record(
    fun: ExportableFunction,
    arr_args: tuple[array, ...],
    arr_kwargs: dict[str, array],
) -> TracedFunctionRecord:
    """Trace `fun(*arr_args, **arr_kwargs)` via AoT `TracerSession` and `PassManager` into `TracedFunctionRecord`.

    Args:
        fun: Function to trace.
        arr_args: Positional `array` inputs.
        arr_kwargs: Keyword `array` inputs.

    Returns:
        Frozen `TracedFunctionRecord` holding the optimized `LogicalGraph` and constant output records.

    """
    const_records: list[EagerOutputRecord] = []
    raw_slots: list[tuple[str, int, DType]] = []

    with ConfigContext(eager_mode=False), TracerSession("exported_fn") as session:
        graph = session.graph
        proxy_args: list[array] = []
        for idx, a in enumerate(arr_args):
            inp_id = f"arg_{idx}"
            sw_dt = to_switcheroo_dtype(a.dtype)
            node = LogicalNode(
                id=inp_id,
                op_type="Input",
                inputs=[],
                attributes={"dtype": a.dtype.value},
                shape_metadata=a.shape,
            )
            graph.nodes[inp_id] = node
            graph.inputs.append(inp_id)
            graph.input_specs[inp_id] = TensorSpec(
                dtype=IrDType(sw_dt.value),
                shape=TensorShape(a.shape),
            )
            proxy_args.append(
                array(
                    Tensor(
                        ProxyTensor(id=inp_id, shape=a.shape, dtype=a.dtype.value),
                        TensorConfig(a.shape, sw_dt),
                    ),
                    dtype=a.dtype,
                )
            )

        proxy_kwargs: dict[str, array] = {}
        for k, v in arr_kwargs.items():
            inp_id = f"kw_{k}"
            sw_dt = to_switcheroo_dtype(v.dtype)
            node = LogicalNode(
                id=inp_id,
                op_type="Input",
                inputs=[],
                attributes={"dtype": v.dtype.value},
                shape_metadata=v.shape,
            )
            graph.nodes[inp_id] = node
            graph.inputs.append(inp_id)
            graph.input_specs[inp_id] = TensorSpec(
                dtype=IrDType(sw_dt.value),
                shape=TensorShape(v.shape),
            )
            proxy_kwargs[k] = array(
                Tensor(
                    ProxyTensor(id=inp_id, shape=v.shape, dtype=v.dtype.value),
                    TensorConfig(v.shape, sw_dt),
                ),
                dtype=v.dtype,
            )

        traced_res = fun(*proxy_args, **proxy_kwargs)
        traced_tup: tuple[array, ...] = (
            traced_res if isinstance(traced_res, tuple) else (traced_res,)
        )
        for r_arr in traced_tup:
            if isinstance(r_arr._tensor.data, ProxyTensor):
                node_id = r_arr._tensor.data.id
                if node_id not in graph.outputs:
                    graph.outputs.append(node_id)
                out_pos = graph.outputs.index(node_id)
                raw_slots.append(("node", out_pos, r_arr.dtype))
            else:
                c_idx = len(const_records)
                const_records.append(
                    EagerOutputRecord(
                        dtype=r_arr.dtype,
                        shape=r_arr.shape,
                        flat_data=_flatten_to_scalars(r_arr.tolist()),
                    )
                )
                raw_slots.append(("const", c_idx, r_arr.dtype))

    pm = PassManager()
    pm.add_pass(constant_folding_pass)
    pm.add_pass(common_subexpression_elimination_pass)
    pm.add_pass(dead_code_elimination_pass)
    opt_graph = pm.run(graph)

    out_specs: list[TracedOutputSpec] = []
    for kind, pos_or_idx, dt in raw_slots:
        if kind == "node":
            out_specs.append(TracedNodeOutputSpec(node_id=opt_graph.outputs[pos_or_idx], dtype=dt))
        else:
            out_specs.append(TracedConstOutputSpec(const_index=pos_or_idx, dtype=dt))

    return TracedFunctionRecord(
        input_shapes=tuple(a.shape for a in arr_args),
        kwarg_shapes={k: v.shape for k, v in arr_kwargs.items()},
        graph=opt_graph,
        out_specs=tuple(out_specs),
        eager_outputs=tuple(const_records),
    )


def _materialize_eager_record(rec: EagerOutputRecord) -> array:
    """Reconstruct a `zero_mlx.array` from a frozen `EagerOutputRecord`.

    Args:
        rec: Frozen `EagerOutputRecord`.

    Returns:
        Reshaped `zero_mlx.array` with `rec.dtype` and `rec.shape`.

    """
    return array(list(rec.flat_data), dtype=rec.dtype).reshape(rec.shape)


def _evaluate_trace_record(
    record: TracedFunctionRecord,
    arr_args: tuple[array, ...],
    arr_kwargs: dict[str, array],
) -> tuple[array, ...]:
    """Evaluate a `TracedFunctionRecord` via `prove_acyclic_sorted` and `evaluate_graph`.

    Args:
        record: Validated `TracedFunctionRecord`.
        arr_args: Positional input arrays.
        arr_kwargs: Keyword input arrays.

    Returns:
        Tuple of evaluated output `array` objects.

    """
    if record.out_specs and record.graph.outputs:
        proven_res = prove_acyclic_sorted(record.graph)
        if isinstance(proven_res, Err):
            if record.eager_outputs:
                return tuple(_materialize_eager_record(item) for item in record.eager_outputs)
            raise raise_mlx_boundary(
                Err(
                    UpstreamCompilerFault(
                        FrontendLiftFault(
                            source_span=None,
                            node_type="export_function",
                            reason=str(proven_res.error),
                        )
                    )
                )
            )

        env_inputs: dict[str, InterpreterValue] = {
            **{f"arg_{idx}": as_eval_value(a._tensor.data) for idx, a in enumerate(arr_args)},
            **{f"kw_{k}": as_eval_value(v._tensor.data) for k, v in arr_kwargs.items()},
        }
        evaluated = evaluate_graph(proven_res.value, env_inputs)
        outputs: list[array] = []
        for spec in record.out_specs:
            if isinstance(spec, TracedNodeOutputSpec):
                outputs.append(
                    array_from_interpreter_value(
                        evaluated[spec.node_id],
                        dtype=spec.dtype,
                        op_name="import_function",
                    )
                )
            else:
                outputs.append(_materialize_eager_record(record.eager_outputs[spec.const_index]))
        return tuple(outputs)

    return tuple(_materialize_eager_record(item) for item in record.eager_outputs)


class FunctionExporter:
    """Context manager for exporting multiple traces of the same function to a `.mlxfn` file."""

    def __init__(
        self,
        file: str,
        fun: ExportableFunction | None = None,
        *,
        shapeless: bool = False,
        metadata: dict[str, str] | None = None,
    ) -> None:
        """Initialize the `FunctionExporter`.

        Args:
            file: Destination file path for the exported function.
            fun: Callable function to trace and export.
            shapeless: Whether the exported trace allows dynamic shapes.
            metadata: Optional string key-value metadata dictionary.

        """
        self.file: str = file
        self.fun: ExportableFunction | None = fun
        self.shapeless: bool = shapeless
        self.metadata: dict[str, str] = dict(metadata) if metadata is not None else {}
        self.traces: list[tuple[tuple[array, ...], dict[str, array]]] = []
        self._trace_records: list[TracedFunctionRecord] = []
        self._closed: bool = False

    def __call__(self, *args: ArrayInput, **kwargs: ArrayInput) -> None:
        """Record a function trace with the given positional and keyword array arguments.

        Args:
            *args: Positional array arguments for tracing.
            **kwargs: Keyword array arguments for tracing.

        Raises:
            RuntimeError: If the exporter has already been closed.

        """
        if self._closed:
            raise RuntimeError("Cannot export on a closed FunctionExporter")
        arr_args = tuple(a if isinstance(a, array) else array(a) for a in args)
        arr_kwargs = {k: (v if isinstance(v, array) else array(v)) for k, v in kwargs.items()}
        self.traces.append((arr_args, arr_kwargs))
        if self.fun is not None:
            self._trace_records.append(_trace_function_to_record(self.fun, arr_args, arr_kwargs))
        self._flush()

    def _build_archive_record(self) -> ExportArchiveRecord:
        """Construct the immutable `ExportArchiveRecord` for the recorded traces.

        Returns:
            Frozen `ExportArchiveRecord` snapshot.

        """
        return ExportArchiveRecord(
            shapeless=self.shapeless,
            metadata=dict(self.metadata),
            num_traces=len(self.traces),
            trace_entries=tuple(self._trace_records),
        )

    def _flush(self) -> None:
        """Encode the archive via `EXPORT_ARCHIVE_JSON_CODEC` and write it to `self.file`."""
        wire_payload: JsonValue = EXPORT_ARCHIVE_JSON_CODEC.encode(self._build_archive_record())
        with open(self.file, "w", encoding="utf-8") as f:
            json.dump(wire_payload, f)

    def __enter__(self) -> FunctionExporter:
        """Enter the exporter context manager.

        Returns:
            The active `FunctionExporter` instance.

        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        """Exit the exporter context manager and close the file.

        Args:
            exc_type: Exception type if raised.
            exc_value: Exception instance if raised.
            traceback: Exception traceback if raised.

        """
        _ = (exc_type, exc_value, traceback)
        self.close()

    def close(self) -> None:
        """Finalize and close the `FunctionExporter`."""
        self._flush()
        self._closed = True


def exporter(
    file: str,
    fun: ExportableFunction | None = None,
    *,
    shapeless: bool = False,
    metadata: dict[str, str] | None = None,
) -> FunctionExporter:
    """Create a `FunctionExporter` to export multiple traces of `fun` to `file`.

    Args:
        file: Output file path.
        fun: Function to trace and export.
        shapeless: Whether to export without fixed shape constraints.
        metadata: Optional metadata dictionary.

    Returns:
        Configured `FunctionExporter` instance.

    """
    return FunctionExporter(file, fun, shapeless=shapeless, metadata=metadata)


def export_function(
    file_or_callback: str | Callable[[bytes], None],
    fun: ExportableFunction,
    *args: ArrayInput,
    shapeless: bool = False,
    metadata: dict[str, str] | None = None,
    **kwargs: ArrayInput,
) -> None:
    """Export a single trace of `fun(*args, **kwargs)` to a file or byte callback.

    Args:
        file_or_callback: Output file path string or callback accepting `bytes`.
        fun: Function to export.
        *args: Sample positional arguments for tracing.
        shapeless: Whether to export without fixed shapes.
        metadata: Optional metadata dictionary.
        **kwargs: Sample keyword arguments for tracing.

    """
    if isinstance(file_or_callback, str):
        with exporter(file_or_callback, fun, shapeless=shapeless, metadata=metadata) as exp:
            exp(*args, **kwargs)
    else:
        arr_args = tuple(a if isinstance(a, array) else array(a) for a in args)
        arr_kwargs = {k: (v if isinstance(v, array) else array(v)) for k, v in kwargs.items()}
        record = _trace_function_to_record(fun, arr_args, arr_kwargs)
        archive = ExportArchiveRecord(
            shapeless=shapeless,
            metadata=dict(metadata) if metadata is not None else {},
            num_traces=1,
            trace_entries=(record,),
        )
        payload_bytes = json.dumps(EXPORT_ARCHIVE_JSON_CODEC.encode(archive)).encode("utf-8")
        file_or_callback(payload_bytes)


def _load_archive_from_path(
    file: str,
) -> Result[ExportFileNotFoundFault | ExportCodecFault, ExportArchiveRecord]:
    """Read and decode a `.mlxfn` archive totally into `Result[..., ExportArchiveRecord]`.

    Args:
        file: Path to the `.mlxfn` file on disk.

    Returns:
        `Ok(ExportArchiveRecord)` or `Err(ExportFileNotFoundFault | ExportCodecFault)`.

    """
    abs_path = os.path.abspath(file)
    if not os.path.exists(abs_path):
        return Err(ExportFileNotFoundFault(path=file))
    with open(abs_path, encoding="utf-8") as f:
        try:
            raw_json: JsonValue = json.load(f)
        except json.JSONDecodeError as exc:
            return Err(
                ExportCodecFault(
                    codec_error=CodecError(
                        path=(),
                        expected="valid JSON",
                        actual_description="malformed JSON",
                        message=str(exc),
                    )
                )
            )
    decoded = EXPORT_ARCHIVE_JSON_CODEC.decode(raw_json)
    if isinstance(decoded, Err):
        return Err(ExportCodecFault(codec_error=decoded.error))
    return Ok(decoded.value)


def import_function(
    file: str, *, return_metadata: bool = False
) -> ImportedFunction | tuple[ImportedFunction, dict[str, str]]:
    """Import a previously exported function from `file`.

    Args:
        file: Path to the exported `.mlxfn` file.
        return_metadata: If True, return `(imported_fn, metadata_dict)`.

    Returns:
        Imported callable (wrapping outputs in a tuple), or `(callable, metadata)` if `return_metadata` is True.

    Raises:
        FileNotFoundError: If `file` does not exist.
        ValueError: If `file` contains an invalid `.mlxfn` payload.

    """
    archive = raise_mlx_boundary(_load_archive_from_path(file))

    def _imported_runner(*args: ArrayInput, **kwargs: ArrayInput) -> tuple[array, ...]:
        """Execute the imported function and return a tuple of `array` outputs.

        Args:
            *args: Positional array inputs.
            **kwargs: Keyword array inputs.

        Returns:
            Tuple of output `array` objects.

        Raises:
            ValueError: If `shapeless` is False and no exported trace matches the input shapes.

        """
        arr_args = tuple(a if isinstance(a, array) else array(a) for a in args)
        arr_kwargs = {k: (v if isinstance(v, array) else array(v)) for k, v in kwargs.items()}
        if archive.trace_entries:
            arg_shapes = tuple(a.shape for a in arr_args)
            for entry in archive.trace_entries:
                if archive.shapeless or entry.input_shapes == arg_shapes:
                    return _evaluate_trace_record(entry, arr_args, arr_kwargs)
            return raise_mlx_boundary(
                Err(ExportShapeMismatchFault(file=file, actual_shapes=arg_shapes))
            )
        return arr_args

    if return_metadata:
        return _imported_runner, dict(archive.metadata)
    return _imported_runner


def export_to_dot(file: str | IO[str], *args: ArrayInput, **kwargs: ArrayInput) -> None:
    """Export the computation graph of the given arrays to Graphviz DOT format.

    Args:
        file: Output file path or writable text stream.
        *args: Positional arrays to include in the DOT graph.
        **kwargs: Named arrays to include in the DOT graph.

    """
    lines: list[str] = ["digraph G {"]
    for idx, arg in enumerate(args):
        arr = arg if isinstance(arg, array) else array(arg)
        lines.append(f'  node_{idx} [label="arg_{idx}: {arr.shape} ({arr.dtype.value})"];')
        lines.append(f'  out_{idx} [label="output_{idx}"];')
        lines.append(f"  node_{idx} -> out_{idx};")
    for name, val in kwargs.items():
        arr = val if isinstance(val, array) else array(val)
        lines.append(f'  {name} [label="{name}: {arr.shape} ({arr.dtype.value})"];')
        lines.append(f'  out_{name} [label="output_{name}"];')
        lines.append(f"  {name} -> out_{name};")
    lines.append("}")
    dot_str: str = NL.join(lines) + NL
    if isinstance(file, str):
        with open(file, "w", encoding="utf-8") as f:
            f.write(dot_str)
    else:
        file.write(dot_str)


__all__ = [
    "EXPORT_ARCHIVE_JSON_CODEC",
    "EagerOutputRecord",
    "ExportArchiveRecord",
    "ExportableFunction",
    "FunctionExporter",
    "ImportedFunction",
    "TracedConstOutputSpec",
    "TracedFunctionRecord",
    "TracedNodeOutputSpec",
    "TracedOutputSpec",
    "export_function",
    "export_to_dot",
    "exporter",
    "import_function",
]
