#!/usr/bin/env python3
"""Verify exported `zero_mlx` module hierarchy, classes, fields, functions, args, types, and docstrings via static AST analysis against `mlx_v0.33.0.json` in `ml-ecosystem-snapshots` (`v0.0.11`)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import os
import pathlib
import sys
import types
from typing import Literal, Mapping, Sequence

from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path
from ml_ecosystem_snapshots.compliance import score_compliance
from ml_switcheroo_types import GhostRef, JsonValue, Ok
from pydantic import TypeAdapter

DEFAULT_SNAPSHOT_NAME: str = "mlx_v0.33.0.json"
_JSON_ADAPTER: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)

REQUIRED_MODULE_HIERARCHY: tuple[str, ...] = (
    "zero_mlx",
    "zero_mlx.core",
    "zero_mlx.core.fft",
    "zero_mlx.core.linalg",
    "zero_mlx.core.random",
    "zero_mlx.core.fast",
    "zero_mlx.core.metal",
    "zero_mlx.core.cuda",
    "zero_mlx.core.distributed",
    "zero_mlx.fft",
    "zero_mlx.linalg",
    "zero_mlx.random",
    "zero_mlx.fast",
    "zero_mlx.metal",
    "zero_mlx.cuda",
    "zero_mlx.distributed",
    "zero_mlx.nn",
    "zero_mlx.nn.losses",
    "zero_mlx.nn.utils",
    "zero_mlx.optimizers",
    "zero_mlx.optimizers.schedulers",
    "zero_mlx.utils",
)

REQUIRED_CLASS_MEMBERS: dict[tuple[str, str], tuple[str, ...]] = {
    ("mlx.core", "array"): (
        "T",
        "at",
        "dtype",
        "itemsize",
        "nbytes",
        "ndim",
        "real",
        "imag",
        "shape",
        "size",
        "astype",
        "cumsum",
        "cumprod",
        "diag",
        "diagonal",
        "flatten",
        "item",
        "max",
        "mean",
        "min",
        "moveaxis",
        "prod",
        "reshape",
        "round",
        "split",
        "squeeze",
        "std",
        "sum",
        "swapaxes",
        "tolist",
        "transpose",
        "var",
        "view",
    ),
    ("mlx.core", "Device"): ("type", "index"),
    ("mlx.core", "Stream"): ("device", "index"),
    ("mlx.core", "ArrayAt"): ("add", "subtract", "multiply", "divide", "maximum", "minimum"),
    ("mlx.nn", "Module"): (
        "training",
        "state",
        "parameters",
        "trainable_parameters",
        "children",
        "modules",
        "named_modules",
        "leaf_modules",
        "freeze",
        "unfreeze",
        "train",
        "eval",
        "update",
        "apply",
        "apply_to_modules",
        "filter_and_map",
        "set_dtype",
        "load_weights",
        "save_weights",
        "keys",
        "values",
        "items",
        "get",
        "pop",
        "popitem",
        "clear",
        "copy",
        "setdefault",
        "fromkeys",
        "is_module",
        "valid_child_filter",
        "valid_parameter_filter",
        "trainable_parameter_filter",
    ),
    ("mlx.nn", "Linear"): ("to_quantized",),
    ("mlx.nn", "Embedding"): ("as_linear", "to_quantized"),
    ("mlx.nn", "ALiBi"): ("create_alibi_slope", "create_alibi_slopes"),
    ("mlx.nn", "AllToShardedLinear"): ("from_linear",),
    ("mlx.nn", "ShardedToAllLinear"): ("from_linear",),
    ("mlx.nn", "QuantizedAllToShardedLinear"): ("from_quantized_linear",),
    ("mlx.nn", "QuantizedShardedToAllLinear"): ("from_quantized_linear",),
    ("mlx.optimizers", "Optimizer"): (
        "state",
        "step",
        "learning_rate",
        "init",
        "init_single",
        "apply_single",
        "apply_gradients",
        "update",
    ),
}


@dataclass(frozen=True)
class AstParamSpec:
    """Static AST parameter descriptor capturing parameter name, annotation presence, and `**kwargs` flag."""

    name: str
    has_annotation: bool
    is_var_kw: bool = False


@dataclass(frozen=True)
class AstSymbolSpec:
    """Static AST symbol descriptor for a class or function exported by a module."""

    name: str
    kind: Literal["class", "function"]
    has_docstring: bool
    params: tuple[AstParamSpec, ...]
    class_members: frozenset[str]


def get_public_api(module: types.ModuleType | None) -> set[str]:
    """Return the set of public symbol names exposed by a module.

    Args:
        module: Module instance to inspect, or None.

    Returns:
        Set of public attribute names on the module.

    """
    if module is None:
        return set()
    return {name for name in dir(module) if not name.startswith("_")}


def _resolve_packaged_snapshot(
    snapshot_path: str | None = None,
    snapshot_name: str = DEFAULT_SNAPSHOT_NAME,
) -> str | None:
    """Resolve `mlx_v0.33.0.json` directly from the installed `ml_ecosystem_snapshots` package FIRST.

    Args:
        snapshot_path: Optional explicit path override.
        snapshot_name: Packaged snapshot identifier (defaults to `'mlx_v0.33.0.json'`).

    Returns:
        Absolute path to the resolved snapshot JSON, or `None` if unresolvable.

    """
    if snapshot_path is not None:
        return os.path.abspath(snapshot_path) if os.path.isfile(snapshot_path) else None

    resolved = resolve_snapshot_path(snapshot_name)
    if isinstance(resolved, Ok) and "/.cache/ml_ecosystem_snapshots" not in os.path.abspath(
        resolved.value
    ).replace("\\", "/"):
        return os.path.abspath(resolved.value)
    return None


def resolve_ecosystem_v011_path(
    ecosystem_path: str | None = None,
    snapshot_name: str = DEFAULT_SNAPSHOT_NAME,
) -> list[str]:
    """Return resolved packaged snapshot path list for `mlx_v0.33.0.json` from `ml-ecosystem-snapshots` `v0.0.11`.

    Args:
        ecosystem_path: Optional explicit path override.
        snapshot_name: Snapshot identifier to resolve inside `ml_ecosystem_snapshots`.

    Returns:
        Single-element list containing the resolved snapshot path, or an empty list if unresolvable.

    """
    resolved = _resolve_packaged_snapshot(
        snapshot_path=ecosystem_path,
        snapshot_name=snapshot_name,
    )
    return [resolved] if resolved is not None else []


def _record_mod_sym(out: dict[str, set[str]], api_path: str) -> None:
    """Record `api_path` (`mlx.<mod>.<sym>`) into `out` when both module and symbol are non-empty.

    Args:
        out: Target `{module_name: {symbols}}` mapping.
        api_path: Dotted API path string.

    """
    if "." not in api_path:
        return
    mod_n, sym_n = api_path.rsplit(".", 1)
    if mod_n and sym_n:
        out.setdefault(mod_n, set()).add(sym_n)


def _extract_module_symbols_from_snapshot(
    raw_json: Mapping[str, JsonValue],
) -> dict[str, set[str]]:
    """Extract `{module_name: {symbol_names...}}` from a `SnapshotEnvelope` or module-map JSON dict.

    Args:
        raw_json: Parsed snapshot JSON dictionary.

    Returns:
        Mapping from `mlx.*` module names to expected symbol sets (including aliases).

    """
    out: dict[str, set[str]] = {}
    cats = raw_json.get("categories")
    if isinstance(cats, dict):
        for items in cats.values():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                _record_mod_sym(out, str(item.get("api_path") or ""))
                aliases_raw = item.get("aliases")
                for alias in aliases_raw if isinstance(aliases_raw, list) else ():
                    if isinstance(alias, str):
                        _record_mod_sym(out, alias)
        return out

    for mod_name, syms in raw_json.items():
        if isinstance(syms, dict):
            valid_syms = {k for k, v in syms.items() if isinstance(v, dict)}
            if valid_syms:
                out[mod_name] = valid_syms
    return out


def _extract_fn_params(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[AstParamSpec, ...]:
    """Extract parameter specifications from an AST function or `__init__` node.

    Args:
        node: Function or AsyncFunction AST node.

    Returns:
        Tuple of `AstParamSpec` entries excluding `self` and `cls`.

    """
    specs: list[AstParamSpec] = []
    for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
        if arg.arg not in ("self", "cls"):
            specs.append(AstParamSpec(name=arg.arg, has_annotation=arg.annotation is not None))
    if node.args.vararg is not None:
        specs.append(
            AstParamSpec(
                name=node.args.vararg.arg,
                has_annotation=node.args.vararg.annotation is not None,
            )
        )
    if node.args.kwarg is not None:
        specs.append(
            AstParamSpec(
                name=node.args.kwarg.arg,
                has_annotation=node.args.kwarg.annotation is not None,
                is_var_kw=True,
            )
        )
    return tuple(specs)


def _find_package_root(filepath: str) -> str:
    """Locate the enclosing source root directory above the top-level Python package of `filepath`.

    Args:
        filepath: Absolute path to a Python module file.

    Returns:
        Directory path containing the top-level package or standalone module.

    """
    curr: str = os.path.dirname(os.path.abspath(filepath))
    while os.path.exists(os.path.join(curr, "__init__.py")):
        curr = os.path.dirname(curr)
    return curr


def _resolve_import_target_file(
    curr_file: str,
    src_root: str,
    module_name: str | None,
    level: int,
) -> str | None:
    """Resolve an `ast.ImportFrom` target module to a concrete `.py` file inside `src_root`.

    Args:
        curr_file: File path containing the import statement.
        src_root: Enclosing source root directory.
        module_name: Dotted module name on the `ImportFrom` node, or None.
        level: Relative import level (`0` for absolute).

    Returns:
        Resolved `.py` file path if found inside `src_root`, else None.

    """
    base_dir = src_root
    if level > 0:
        base_dir = os.path.dirname(os.path.abspath(curr_file))
        for _ in range(level - 1):
            base_dir = os.path.dirname(base_dir)
    rel_parts = module_name.split(".") if module_name else []
    cand_prefix = os.path.join(base_dir, *rel_parts)
    init_py = os.path.join(cand_prefix, "__init__.py")
    if os.path.isfile(init_py):
        return init_py
    mod_py = cand_prefix + ".py"
    if os.path.isfile(mod_py):
        return mod_py
    return None


def _collect_class_body_stmts(stmts: Sequence[ast.stmt]) -> list[ast.stmt]:
    """Flatten direct class-body statements including `if`/`else` conditional blocks.

    Args:
        stmts: Class body AST statement list.

    Returns:
        Flattened list of statements declared directly or conditionally on the class.

    """
    out: list[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            out.extend(_collect_class_body_stmts(stmt.body))
            out.extend(_collect_class_body_stmts(stmt.orelse))
        else:
            out.append(stmt)
    return out


def _parse_module_ast_symbols(
    filepath: str,
    src_root: str,
    cache: dict[str, dict[str, AstSymbolSpec]],
) -> dict[str, AstSymbolSpec]:
    """Recursively parse a Python source file and its local re-exports into `AstSymbolSpec` entries.

    Args:
        filepath: Path to the Python module file.
        src_root: Enclosing source root directory for local import resolution.
        cache: Memoization table keyed by normalized file path.

    Returns:
        Mapping from symbol name to `AstSymbolSpec`.

    """
    abs_file = os.path.abspath(filepath)
    if abs_file in cache:
        return cache[abs_file]
    cache[abs_file] = {}

    with open(abs_file, encoding="utf-8") as f:
        tree: ast.Module = ast.parse(f.read(), filename=abs_file)

    symbols: dict[str, AstSymbolSpec] = {}
    mod_aliases: dict[str, dict[str, AstSymbolSpec]] = {}

    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                target_py = _resolve_import_target_file(abs_file, src_root, alias.name, 0)
                if target_py is not None:
                    sub_syms = _parse_module_ast_symbols(target_py, src_root, cache)
                    bound = alias.asname if alias.asname is not None else alias.name.split(".")[0]
                    mod_aliases[bound] = sub_syms
        elif isinstance(stmt, ast.ImportFrom):
            target_py = _resolve_import_target_file(abs_file, src_root, stmt.module, stmt.level)
            if target_py is not None:
                sub_syms = _parse_module_ast_symbols(target_py, src_root, cache)
                for alias in stmt.names:
                    if alias.name == "*":
                        for k, v in sub_syms.items():
                            if not k.startswith("_"):
                                symbols[k] = v
                    elif alias.name in sub_syms:
                        bound = alias.asname if alias.asname is not None else alias.name
                        symbols[bound] = sub_syms[alias.name]
                    else:
                        sub_mod_name = f"{stmt.module}.{alias.name}" if stmt.module else alias.name
                        nested_py = _resolve_import_target_file(
                            abs_file, src_root, sub_mod_name, stmt.level
                        )
                        if nested_py is not None:
                            bound = alias.asname if alias.asname is not None else alias.name
                            mod_aliases[bound] = _parse_module_ast_symbols(
                                nested_py, src_root, cache
                            )

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(stmt)
            symbols[stmt.name] = AstSymbolSpec(
                name=stmt.name,
                kind="function",
                has_docstring=bool(doc and doc.strip()),
                params=_extract_fn_params(stmt),
                class_members=frozenset(),
            )
        elif isinstance(stmt, ast.ClassDef):
            inherited_members: set[str] = set()
            init_params: tuple[AstParamSpec, ...] = ()
            for base in stmt.bases:
                base_sym: AstSymbolSpec | None = None
                if isinstance(base, ast.Name) and base.id in symbols:
                    base_sym = symbols[base.id]
                elif (
                    isinstance(base, ast.Attribute)
                    and isinstance(base.value, ast.Name)
                    and base.value.id in mod_aliases
                ):
                    base_sym = mod_aliases[base.value.id].get(base.attr)
                if base_sym is not None:
                    inherited_members.update(base_sym.class_members)
                    if not init_params:
                        init_params = base_sym.params

            own_members: set[str] = set(inherited_members)
            for c_stmt in _collect_class_body_stmts(stmt.body):
                if isinstance(c_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    own_members.add(c_stmt.name)
                    if c_stmt.name == "__init__" or c_stmt.name == "__new__" and not init_params:
                        init_params = _extract_fn_params(c_stmt)
                elif isinstance(c_stmt, ast.Assign):
                    for tgt in c_stmt.targets:
                        if isinstance(tgt, ast.Name):
                            own_members.add(tgt.id)
                elif isinstance(c_stmt, ast.AnnAssign) and isinstance(c_stmt.target, ast.Name):
                    own_members.add(c_stmt.target.id)

            for sub_node in ast.walk(stmt):
                if (
                    isinstance(sub_node, ast.Attribute)
                    and isinstance(sub_node.ctx, ast.Store)
                    and isinstance(sub_node.value, ast.Name)
                    and sub_node.value.id == "self"
                ):
                    own_members.add(sub_node.attr)

            cls_doc = ast.get_docstring(stmt)
            symbols[stmt.name] = AstSymbolSpec(
                name=stmt.name,
                kind="class",
                has_docstring=bool(cls_doc and cls_doc.strip()),
                params=init_params,
                class_members=frozenset(own_members),
            )
        elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name):
            src_name = stmt.value.id
            if src_name in symbols:
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        symbols[tgt.id] = symbols[src_name]

    cache[abs_file] = symbols
    return symbols


def _extract_module_symbols(mod: types.ModuleType) -> dict[str, AstSymbolSpec]:
    """Extract `AstSymbolSpec` entries for a loaded `types.ModuleType` via its `__file__` AST.

    Args:
        mod: Loaded Python module object.

    Returns:
        Mapping from exported symbol name to `AstSymbolSpec`.

    """
    mod_file: str | None = mod.__file__
    if mod_file is None or not os.path.isfile(mod_file):
        return {}
    root = _find_package_root(mod_file)
    cache: dict[str, dict[str, AstSymbolSpec]] = {}
    return _parse_module_ast_symbols(mod_file, root, cache)


def verify_module_hierarchy(
    modules: Sequence[tuple[str, types.ModuleType | None]],
) -> int:
    """Verify that all official MLX module paths exist and have module docstrings.

    Args:
        modules: Sequence of `(dotted_module_name, module_or_none)` pairs to verify.

    Returns:
        Number of missing or undocumented modules discovered (0 on full pass).

    """
    failures: int = 0
    for mod_path, mod in modules:
        if mod is None:
            print(f"Missing module in hierarchy: {mod_path}")
            failures += 1
        elif not (mod.__doc__ and mod.__doc__.strip()):
            print(f"Missing module docstring in {mod_path}")
            failures += 1
    return failures


def verify_class_members(
    mod_objects: dict[str, types.ModuleType],
    required_members: dict[tuple[str, str], tuple[str, ...]] = REQUIRED_CLASS_MEMBERS,
) -> int:
    """Verify via static AST analysis that required fields, properties, and methods exist on key classes.

    Args:
        mod_objects: Mapping from `mlx.*` module names to `zero_mlx` modules.
        required_members: Mapping from `(mod_name, cls_name)` to required member tuples.

    Returns:
        Number of missing class fields or methods discovered.

    """
    failures: int = 0
    parsed_mods: dict[str, dict[str, AstSymbolSpec]] = {
        k: _extract_module_symbols(v) for k, v in mod_objects.items()
    }
    for (mod_name, cls_name), req_members in required_members.items():
        mod_syms = parsed_mods.get(mod_name)
        if mod_syms is None or cls_name not in mod_syms:
            continue
        cls_spec = mod_syms[cls_name]
        for member in req_members:
            if member not in cls_spec.class_members:
                print(f"Missing class member {mod_name}.{cls_name}.{member}")
                failures += 1
    return failures


def _verify_symbol_spec_against_ref(ref: GhostRef, sym: AstSymbolSpec) -> int:
    """Verify an `AstSymbolSpec` against a `GhostRef`'s kind, docstring, and parameter signature.

    Args:
        ref: Ground-truth `GhostRef` from `ml-ecosystem-snapshots` `v0.0.11`.
        sym: Static AST symbol descriptor extracted from `zero_mlx`.

    Returns:
        Number of kind, docstring, or parameter violations discovered.

    """
    violations: int = 0
    if ref.kind == "class" and sym.kind != "class":
        print(f"Kind mismatch on {ref.api_path}: expected class, got function")
        violations += 1
    elif ref.kind == "function" and sym.kind == "class":
        print(f"Kind mismatch on {ref.api_path}: expected function, got class")
        violations += 1

    if not sym.has_docstring:
        print(f"Missing docstring on {ref.api_path}")
        violations += 1

    act_params: dict[str, AstParamSpec] = {p.name: p for p in sym.params}
    has_var_kw: bool = any(p.is_var_kw for p in sym.params)

    for exp_p in ref.params:
        pname = exp_p.name
        if pname in ("args", "kwargs", "__call__"):
            continue
        if pname not in act_params and not has_var_kw:
            print(f"Missing parameter '{pname}' on {ref.api_path}")
            violations += 1
        elif pname in act_params and not act_params[pname].has_annotation:
            print(f"Missing type annotation on {ref.api_path} parameter '{pname}'")
            violations += 1
    return violations


def verify_ghost_ref_signature(
    ref: GhostRef,
    mod: types.ModuleType,
) -> int:
    """Verify a single `GhostRef` against the AST-extracted symbol in `mod`.

    Checks kind (`class` vs `function`), docstring existence, and minimum required
    parameter names and annotations.

    Args:
        ref: Ground-truth `GhostRef` from `ml-ecosystem-snapshots` `v0.0.11`.
        mod: Target `zero_mlx` module.

    Returns:
        Number of signature/kind/docstring violations for `ref`.

    """
    syms = _extract_module_symbols(mod)
    if ref.name not in syms:
        return 1
    return _verify_symbol_spec_against_ref(ref, syms[ref.name])


def verify_snapshot(
    snapshot_path: str | None = None,
    ecosystem_path: str | None = None,
    snapshot_name: str = DEFAULT_SNAPSHOT_NAME,
) -> bool:
    """Verify that `zero_mlx` submodules export all symbols and signatures from `mlx_v0.33.0.json`.

    Args:
        snapshot_path: Optional explicit snapshot file path override.
        ecosystem_path: Optional explicit ecosystem snapshot file path override.
        snapshot_name: Packaged snapshot identifier in `ml_ecosystem_snapshots` (default `'mlx_v0.33.0.json'`).

    Returns:
        True if all snapshot modules, classes, fields, functions, args, and docstrings pass, False otherwise.

    """
    primary_override = snapshot_path if snapshot_path is not None else ecosystem_path
    resolved_primary = _resolve_packaged_snapshot(
        snapshot_path=primary_override,
        snapshot_name=snapshot_name,
    )
    if resolved_primary is None:
        target_desc = primary_override if primary_override is not None else snapshot_name
        print(f"Error: {target_desc} not found.")
        return False

    raw_primary = _JSON_ADAPTER.validate_json(
        pathlib.Path(resolved_primary).read_text(encoding="utf-8")
    )
    snapshot = (
        _extract_module_symbols_from_snapshot(raw_primary) if isinstance(raw_primary, dict) else {}
    )

    sys.path.insert(0, os.path.abspath("src"))
    import zero_mlx
    import zero_mlx.core as z_core
    import zero_mlx.core.cuda as z_core_cuda
    import zero_mlx.core.distributed as z_core_dist
    import zero_mlx.core.fast as z_core_fast
    import zero_mlx.core.fft as z_core_fft
    import zero_mlx.core.linalg as z_core_linalg
    import zero_mlx.core.metal as z_core_metal
    import zero_mlx.core.random as z_core_random
    import zero_mlx.cuda as z_cuda
    import zero_mlx.distributed as z_dist
    import zero_mlx.fast as z_fast
    import zero_mlx.fft as z_fft
    import zero_mlx.linalg as z_linalg
    import zero_mlx.metal as z_metal
    import zero_mlx.nn as z_nn
    import zero_mlx.nn.losses as z_losses
    import zero_mlx.nn.utils as z_nn_utils
    import zero_mlx.optimizers as z_optim
    import zero_mlx.optimizers.schedulers as z_schedulers
    import zero_mlx.random as z_random
    import zero_mlx.utils as z_utils

    hierarchy_pairs: tuple[tuple[str, types.ModuleType | None], ...] = (
        ("zero_mlx", zero_mlx),
        ("zero_mlx.core", z_core),
        ("zero_mlx.core.fft", z_core_fft),
        ("zero_mlx.core.linalg", z_core_linalg),
        ("zero_mlx.core.random", z_core_random),
        ("zero_mlx.core.fast", z_core_fast),
        ("zero_mlx.core.metal", z_core_metal),
        ("zero_mlx.core.cuda", z_core_cuda),
        ("zero_mlx.core.distributed", z_core_dist),
        ("zero_mlx.fft", z_fft),
        ("zero_mlx.linalg", z_linalg),
        ("zero_mlx.random", z_random),
        ("zero_mlx.fast", z_fast),
        ("zero_mlx.metal", z_metal),
        ("zero_mlx.cuda", z_cuda),
        ("zero_mlx.distributed", z_dist),
        ("zero_mlx.nn", z_nn),
        ("zero_mlx.nn.losses", z_losses),
        ("zero_mlx.nn.utils", z_nn_utils),
        ("zero_mlx.optimizers", z_optim),
        ("zero_mlx.optimizers.schedulers", z_schedulers),
        ("zero_mlx.utils", z_utils),
    )

    mod_objects: dict[str, types.ModuleType] = {
        "mlx.core": zero_mlx,
        "mlx.core.fft": z_fft,
        "mlx.core.linalg": z_linalg,
        "mlx.core.random": z_random,
        "mlx.nn": z_nn,
        "mlx.nn.losses": z_losses,
        "mlx.optimizers": z_optim,
        "mlx.utils": z_utils,
    }
    core_mirrors: dict[str, set[str]] = {
        "mlx.core": get_public_api(z_core),
        "mlx.core.fft": get_public_api(z_core_fft),
        "mlx.core.linalg": get_public_api(z_core_linalg),
        "mlx.core.random": get_public_api(z_core_random),
    }

    zero_api: dict[str, set[str]] = {k: get_public_api(v) for k, v in mod_objects.items()}
    mod_ast_syms: dict[str, dict[str, AstSymbolSpec]] = {
        k: _extract_module_symbols(v) for k, v in mod_objects.items()
    }

    missing_total: int = 0
    if ecosystem_path is None:
        missing_total += verify_module_hierarchy(hierarchy_pairs)
        missing_total += verify_class_members(mod_objects)

    for mod_name, mlx_apis in snapshot.items():
        zero_mod_apis: set[str] = zero_api.get(mod_name, set())
        missing: list[str] = sorted(
            api_name for api_name in mlx_apis if api_name not in zero_mod_apis
        )
        if missing:
            missing_total += len(missing)
            print(f"Missing in {mod_name}: {len(missing)} APIs ({missing[:5]})")
        if mod_name in core_mirrors:
            missing_mirror = sorted(
                api_name for api_name in mlx_apis if api_name not in core_mirrors[mod_name]
            )
            if missing_mirror:
                missing_total += len(missing_mirror)
                print(
                    f"Missing in zero_mlx.core mirror for {mod_name}: {len(missing_mirror)} APIs ({missing_mirror[:5]})"
                )

    eco_target = ecosystem_path if ecosystem_path is not None else resolved_primary
    candidates: list[str] = resolve_ecosystem_v011_path(eco_target, snapshot_name=snapshot_name)
    for path in candidates:
        raw_eco = _JSON_ADAPTER.validate_json(pathlib.Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw_eco, dict):
            continue
        cats = raw_eco.get("categories")
        if not isinstance(cats, dict):
            continue
        valid_cats: dict[str, JsonValue] = {}
        target_refs: list[GhostRef] = []
        for cat_name, items in cats.items():
            if not isinstance(items, list):
                continue
            valid_items: list[JsonValue] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                api_path = str(item.get("api_path") or "")
                name = str(item.get("name") or "")
                if "." not in api_path:
                    continue
                mod_name = api_path.rsplit(".", 1)[0]
                if mod_name not in zero_api:
                    continue
                if name not in zero_api[mod_name]:
                    missing_total += 1
                    print(f"Missing v0.0.11 symbol in {mod_name}: {name}")
                elif isinstance(item.get("params"), list):
                    ref = GhostRef.model_validate(item)
                    valid_items.append(item)
                    sym_spec = mod_ast_syms[mod_name].get(ref.name)
                    if sym_spec is None:
                        missing_total += 1
                    else:
                        missing_total += _verify_symbol_spec_against_ref(ref, sym_spec)
                    target_refs.append(ref)
                    for alias_path in ref.aliases or ():
                        a_mod, a_name = alias_path.rsplit(".", 1)
                        if a_name not in zero_api.get(a_mod, set()):
                            missing_total += 1
                            print(f"Missing v0.0.11 alias in {a_mod}: {a_name}")
                        else:
                            target_refs.append(
                                ref.model_copy(update={"name": a_name, "api_path": alias_path})
                            )
            valid_cats[cat_name] = valid_items
        report = score_compliance(
            {"categories": valid_cats},
            target_refs,
            strict_c_extensions=False,
        )
        missing_total += len(report.missing) + len(report.mismatched)

    if missing_total == 0:
        print("API parity with snapshot verified successfully!")
        return True

    print(f"Total missing APIs: {missing_total}")
    return False


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for verifying snapshot API exports against `mlx_v0.33.0.json`.

    Args:
        argv: Optional CLI arguments (`[snapshot_path_override]`).

    Returns:
        Exit code 0 on pass, 1 on failure.

    """
    snap_override: str | None = argv[0] if argv else None
    if not verify_snapshot(snapshot_path=snap_override):
        sys.exit(1)
    return 0


if __name__ == "__main__":
    main()
