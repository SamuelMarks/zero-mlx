#!/usr/bin/env python3
"""Thin delegation wrapper to `ml-ecosystem-snapshots` (`v0.0.11`, `mlx_v0.33.0.json`) with zero local JSON writes."""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
from typing import Mapping, Sequence

from ml_ecosystem_snapshots import (
    EnvelopeValidPhase,
    ProvenSnapshot,
    SnapshotDomainError,
    extract_snapshot,
    format_snapshot_error,
)
from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path
from ml_ecosystem_snapshots.frameworks.mlx import collect_api
from ml_switcheroo_types import Err, GhostRef, JsonValue, Ok, Result, SemanticTier
from pydantic import TypeAdapter

DEFAULT_SNAPSHOT_NAME: str = "mlx_v0.33.0.json"
_JSON_ADAPTER: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)


def _is_stale_user_cache(path: str) -> bool:
    """Return True if `path` points inside a user `~/.cache/ml_ecosystem_snapshots` directory.

    Args:
        path: Candidate filesystem path to inspect.

    Returns:
        True when `path` resides under `.cache/ml_ecosystem_snapshots`, False otherwise.

    """
    norm = os.path.abspath(os.path.expanduser(path)).replace("\\", "/")
    return "/.cache/ml_ecosystem_snapshots" in norm


def resolve_packaged_mlx_snapshot_path(
    snapshot_path: str | None = None,
    snapshot_name: str = DEFAULT_SNAPSHOT_NAME,
) -> str | None:
    """Resolve `mlx_v0.33.0.json` directly from the installed `ml_ecosystem_snapshots` package FIRST.

    Never falls back to a local `zero-mlx` JSON file or stale `~/.cache/ml_ecosystem_snapshots/` files.

    Args:
        snapshot_path: Optional explicit file path override (used only when passed explicitly).
        snapshot_name: Packaged snapshot filename or stem (defaults to `'mlx_v0.33.0.json'`).

    Returns:
        Absolute path to the resolved snapshot JSON inside `ml_ecosystem_snapshots`, or `None` if absent.

    """
    if snapshot_path is not None:
        return os.path.abspath(snapshot_path) if os.path.isfile(snapshot_path) else None

    resolved = resolve_snapshot_path(snapshot_name)
    if isinstance(resolved, Ok) and not _is_stale_user_cache(resolved.value):
        return os.path.abspath(resolved.value)
    return None


def extract_live_mlx_snapshot(
    framework_name: str = "mlx",
    include_nonpublic: bool = False,
) -> Result[SnapshotDomainError, ProvenSnapshot[EnvelopeValidPhase]]:
    """Delegate live API introspection directly to `ml_ecosystem_snapshots.extract_snapshot`.

    Args:
        framework_name: Target framework identifier registered in `ml_ecosystem_snapshots` (default `'mlx'`).
        include_nonpublic: Whether to include private/non-public API symbols.

    Returns:
        `Ok(ProvenSnapshot[EnvelopeValidPhase])` if installed locally, else `Err(SnapshotDomainError)`.

    """
    return extract_snapshot(framework_name, include_nonpublic=include_nonpublic)


def collect_ghost_snapshot(
    include_nonpublic: bool = False,
) -> dict[str, list[dict[str, str | bool | None]]]:
    """Collect live MLX API definitions across all semantic tiers using `GhostRef`.

    Args:
        include_nonpublic: Whether to include private/non-public API symbols.

    Returns:
        Dictionary mapping semantic tier category names to serialized `GhostRef` summaries.

    """
    categories: dict[str, list[dict[str, str | bool | None]]] = {}
    for tier in (
        SemanticTier.ACTIVATION,
        SemanticTier.ARRAY_API,
        SemanticTier.LAYER,
        SemanticTier.LOSS,
        SemanticTier.OPTIMIZER,
    ):
        refs: list[GhostRef] = collect_api(tier, include_nonpublic=include_nonpublic)
        categories[tier.value] = [
            {
                "name": r.name,
                "api_path": r.api_path,
                "kind": r.kind,
                "is_public": r.is_public,
                "docstring": r.docstring,
            }
            for r in refs
        ]
    return categories


def _record_symbol_entry(
    result: dict[str, dict[str, dict[str, str]]],
    api_path: str,
    kind: str,
    sig: str,
    first_line: str,
) -> None:
    """Insert a single `api_path` entry (`mlx.<mod>.<name>`) into the normalized module dictionary.

    Args:
        result: Target `{module_name: {symbol_name: metadata}}` dictionary to populate.
        api_path: Fully qualified `mlx.*` API path.
        kind: Symbol kind (`'function'` or `'class'`).
        sig: Formatted parameter signature string.
        first_line: Summary first line of the docstring.

    """
    if "." not in api_path:
        return
    mod_name, sym_name = api_path.rsplit(".", 1)
    if not mod_name or not sym_name:
        return
    mod_bucket = result.setdefault(mod_name, {})
    if sym_name not in mod_bucket:
        mod_bucket[sym_name] = {
            "type": kind,
            "signature": sig,
            "doc_str": first_line,
        }


def _normalize_categories_payload(
    categories: Mapping[str, JsonValue],
) -> dict[str, dict[str, dict[str, str]]]:
    """Normalize a `SnapshotEnvelope` `categories` mapping into `{module_name: {symbol: metadata}}`.

    Args:
        categories: Raw `categories` mapping from `mlx_v0.33.0.json`.

    Returns:
        Normalized module dictionary covering both primary `api_path` entries and `aliases`.

    """
    result: dict[str, dict[str, dict[str, str]]] = {}
    for items in categories.values():
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            api_path = str(item.get("api_path") or "")
            kind = str(item.get("kind") or "function")
            params_raw = item.get("params")
            param_names: list[str] = []
            if isinstance(params_raw, list):
                for p in params_raw:
                    if isinstance(p, dict) and isinstance(p.get("name"), str):
                        p_name = str(p["name"])
                        if p_name not in ("args", "kwargs", "__call__"):
                            param_names.append(p_name)
            sig = "(" + ", ".join(param_names) + ")"
            raw_doc = item.get("docstring")
            doc_text = raw_doc.strip() if isinstance(raw_doc, str) else ""
            first_line = doc_text.splitlines()[0] if doc_text else "No documentation available."
            _record_symbol_entry(result, api_path, kind, sig, first_line)
            aliases_raw = item.get("aliases")
            if isinstance(aliases_raw, list):
                for alias in aliases_raw:
                    if isinstance(alias, str):
                        _record_symbol_entry(result, alias, kind, sig, first_line)
    return result


def _normalize_module_map_payload(
    raw_map: Mapping[str, JsonValue],
) -> dict[str, dict[str, dict[str, str]]]:
    """Normalize a `{module_name: {symbol_name: info_dict}}` payload into strict string metadata maps.

    Args:
        raw_map: Parsed top-level JSON dictionary without a `'categories'` envelope.

    Returns:
        Normalized `{module_name: {symbol_name: {'type', 'signature', 'doc_str'}}}` dictionary.

    """
    result: dict[str, dict[str, dict[str, str]]] = {}
    for mod_name, syms in raw_map.items():
        if not isinstance(syms, dict):
            continue
        mod_dict: dict[str, dict[str, str]] = {}
        for sym_name, info in syms.items():
            if isinstance(info, dict):
                mod_dict[sym_name] = {
                    "type": str(info.get("type") or "function"),
                    "signature": str(info.get("signature") or "()"),
                    "doc_str": str(info.get("doc_str") or "No documentation available."),
                }
        if mod_dict:
            result[mod_name] = mod_dict
    return result


def load_packaged_mlx_snapshot(
    snapshot_path: str | None = None,
    snapshot_name: str = DEFAULT_SNAPSHOT_NAME,
) -> dict[str, dict[str, dict[str, str]]]:
    """Load `mlx_v0.33.0.json` from `ml_ecosystem_snapshots` in-memory without writing local files.

    Args:
        snapshot_path: Optional explicit file path override.
        snapshot_name: Packaged snapshot identifier (defaults to `'mlx_v0.33.0.json'`).

    Returns:
        Normalized module dictionary mapping `mlx.*` modules to symbol metadata.

    """
    resolved_path = resolve_packaged_mlx_snapshot_path(
        snapshot_path=snapshot_path,
        snapshot_name=snapshot_name,
    )
    if resolved_path is None:
        return {}
    raw_json = _JSON_ADAPTER.validate_json(pathlib.Path(resolved_path).read_text(encoding="utf-8"))
    if not isinstance(raw_json, dict):
        return {}
    cats = raw_json.get("categories")
    if isinstance(cats, dict):
        return _normalize_categories_payload(cats)
    return _normalize_module_map_payload(raw_json)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI delegation wrapper inspecting or extracting the MLX snapshot via `ml_ecosystem_snapshots`.

    Never writes `.json` files into `zero-mlx`.

    Args:
        argv: Optional CLI arguments. Defaults to `sys.argv[1:]`.

    Returns:
        Exit code `0` on success, `1` if the requested snapshot or live extraction fails.

    """
    parser = argparse.ArgumentParser(
        description="Inspect or extract the MLX API snapshot via ml-ecosystem-snapshots (zero local JSON writes)."
    )
    parser.add_argument(
        "--snapshot",
        type=str,
        default=DEFAULT_SNAPSHOT_NAME,
        help="Packaged snapshot name inside ml-ecosystem-snapshots (default: mlx_v0.33.0.json).",
    )
    parser.add_argument(
        "--snapshot-path",
        type=str,
        default=None,
        help="Optional explicit snapshot file path override.",
    )
    parser.add_argument(
        "--extract-live",
        action="store_true",
        help="Delegate live introspection to ml_ecosystem_snapshots.extract_snapshot.",
    )
    parser.add_argument(
        "--framework",
        type=str,
        default="mlx",
        help="Target framework for --extract-live (default: mlx).",
    )
    parser.add_argument(
        "--include-nonpublic",
        action="store_true",
        help="Include non-public symbols during --extract-live introspection.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.extract_live:
        live_res = extract_live_mlx_snapshot(
            framework_name=str(args.framework),
            include_nonpublic=bool(args.include_nonpublic),
        )
        if isinstance(live_res, Err):
            print(format_snapshot_error(live_res.error), file=sys.stderr)
            return 1
        total_live = sum(len(v) for v in live_res.value.envelope.categories.values())
        print(f"Extracted live snapshot in memory ({total_live} entries; 0 files written).")
        return 0

    resolved = resolve_packaged_mlx_snapshot_path(
        snapshot_path=args.snapshot_path,
        snapshot_name=str(args.snapshot),
    )
    if resolved is None:
        print(f"Error: packaged snapshot '{args.snapshot}' could not be resolved.", file=sys.stderr)
        return 1
    loaded = load_packaged_mlx_snapshot(
        snapshot_path=args.snapshot_path,
        snapshot_name=str(args.snapshot),
    )
    sym_count = sum(len(v) for v in loaded.values())
    print(f"Resolved packaged MLX snapshot: {resolved} ({sym_count} module endpoints).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
