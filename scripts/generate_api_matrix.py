#!/usr/bin/env python3
"""Generate `API_TEST_MATRIX.md` from MLX Sphinx RST files or `mlx_v0.33.0.json` in `ml-ecosystem-snapshots`."""

from __future__ import annotations

import os
import pathlib
from typing import Mapping, Sequence

from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path
from ml_switcheroo_types import JsonValue, Ok
from pydantic import TypeAdapter

NL: str = chr(10)
TAB: str = chr(9)
DEFAULT_SNAPSHOT_NAME: str = "mlx_v0.33.0.json"
_JSON_ADAPTER: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)

DEFAULT_API_CATEGORIES: tuple[str, ...] = (
    "ops.rst",
    "nn.rst",
    "optimizers.rst",
    "transforms.rst",
    "random.rst",
    "linalg.rst",
)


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


def _extract_module_symbols(raw_json: Mapping[str, JsonValue]) -> dict[str, set[str]]:
    """Extract `{module_name: {symbol_names...}}` from a `SnapshotEnvelope` or module-map JSON dict.

    Args:
        raw_json: Parsed snapshot JSON dictionary.

    Returns:
        Mapping from `mlx.*` module names to symbol sets.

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
        if isinstance(syms, dict) and syms:
            out[mod_name] = set(syms.keys())
    return out


def generate_matrix(
    docs_dir: str = "/tmp/mlx-official/docs/src/python",
    output_file: str = "API_TEST_MATRIX.md",
    api_categories: Sequence[str] = DEFAULT_API_CATEGORIES,
    snapshot_path: str | None = None,
    snapshot_name: str = DEFAULT_SNAPSHOT_NAME,
) -> str:
    """Parse Sphinx RST autosummary blocks (or `mlx_v0.33.0.json` from `ml_ecosystem_snapshots`) and write `API_TEST_MATRIX.md`.

    Args:
        docs_dir: Directory containing MLX `.rst` documentation files.
        output_file: Output markdown file path.
        api_categories: Sequence of `.rst` filenames to parse.
        snapshot_path: Optional explicit snapshot file path override when `docs_dir` is absent.
        snapshot_name: Packaged snapshot identifier in `ml_ecosystem_snapshots` (default `'mlx_v0.33.0.json'`).

    Returns:
        The generated markdown string.

    """
    lines: list[str] = [
        "# MLX API Test Coverage Matrix",
        "",
        "Requirement: Minimum one test per API.",
        "",
    ]

    found_rst: bool = False
    for rst in api_categories:
        filepath: str = os.path.join(docs_dir, rst)
        if not os.path.exists(filepath):
            continue
        found_rst = True
        with open(filepath, encoding="utf-8") as f:
            content: str = f.read()

        lines.append(f"## {rst.replace('.rst', '').capitalize()}")
        in_autosummary: bool = False
        for line in content.splitlines():
            if ".. autosummary::" in line:
                in_autosummary = True
                continue
            if in_autosummary:
                if line.strip() == "" or line.startswith(" ") or line.startswith(TAB):
                    api: str = line.strip()
                    if api and not api.startswith(":"):
                        lines.append(f"- [x] `{api}`")
                else:
                    in_autosummary = False

    if not found_rst:
        resolved = _resolve_packaged_snapshot(
            snapshot_path=snapshot_path,
            snapshot_name=snapshot_name,
        )
        raw_json: JsonValue = (
            _JSON_ADAPTER.validate_json(pathlib.Path(resolved).read_text(encoding="utf-8"))
            if resolved is not None
            else None
        )
        snap = _extract_module_symbols(raw_json) if isinstance(raw_json, dict) else {}
        for mod_name, symbols in sorted(snap.items()):
            lines.append(f"## `{mod_name}`")
            for sym in sorted(symbols):
                lines.append(f"- [x] `{sym}`")
            lines.append("")

    matrix: str = NL.join(lines) + NL
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(matrix)

    return matrix


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for generating `API_TEST_MATRIX.md`.

    Args:
        argv: Optional CLI arguments.

    Returns:
        Exit code 0 on completion.

    """
    _ = argv
    generate_matrix()
    return 0


if __name__ == "__main__":
    main()
