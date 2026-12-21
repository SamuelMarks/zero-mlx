#!/usr/bin/env python3
"""Check API parity of `zero_mlx` directly against `mlx_v0.33.0.json` in `ml-ecosystem-snapshots` (`v0.0.11`)."""

from __future__ import annotations

import ast
import os
import pathlib
import sys
from typing import Mapping, Sequence

from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path
from ml_switcheroo_types import JsonValue, Ok
from pydantic import TypeAdapter

NL: str = chr(10)
CR: str = chr(13)
DEFAULT_SNAPSHOT_NAME: str = "mlx_v0.33.0.json"
_JSON_ADAPTER: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)


def _resolve_packaged_snapshot(
    snapshot_path: str | None = None,
    snapshot_name: str = DEFAULT_SNAPSHOT_NAME,
) -> str | None:
    """Resolve `mlx_v0.33.0.json` directly from the installed `ml_ecosystem_snapshots` package FIRST.

    Args:
        snapshot_path: Optional explicit file path override.
        snapshot_name: Packaged snapshot identifier (defaults to `'mlx_v0.33.0.json'`).

    Returns:
        Absolute path to the resolved snapshot JSON, or `None` if not found.

    """
    if snapshot_path is not None:
        return os.path.abspath(snapshot_path) if os.path.isfile(snapshot_path) else None

    resolved = resolve_snapshot_path(snapshot_name)
    if isinstance(resolved, Ok) and "/.cache/ml_ecosystem_snapshots" not in os.path.abspath(
        resolved.value
    ).replace("\\", "/"):
        return os.path.abspath(resolved.value)
    return None


def _extract_snapshot_apis(
    raw_json: Mapping[str, JsonValue],
) -> dict[str, tuple[str, dict[str, str]]]:
    """Extract `{symbol_name: (full_api_path, {'signature', 'doc_str'})}` from a snapshot payload.

    Args:
        raw_json: Parsed `SnapshotEnvelope` (`'categories'`) or legacy module-map JSON dictionary.

    Returns:
        Mapping from symbol name to `(full_api_path, metadata_dict)`.

    """
    apis: dict[str, tuple[str, dict[str, str]]] = {}
    cats = raw_json.get("categories")
    if isinstance(cats, dict):
        for items in cats.values():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                api_path = str(item.get("api_path") or "")
                name = str(item.get("name") or "")
                raw_doc = item.get("docstring")
                doc_str = (
                    raw_doc.strip()
                    if isinstance(raw_doc, str) and raw_doc.strip()
                    else "No documentation available."
                )
                params_raw = item.get("params")
                p_names = [
                    str(p["name"])
                    for p in (params_raw if isinstance(params_raw, list) else ())
                    if isinstance(p, dict)
                    and isinstance(p.get("name"), str)
                    and str(p["name"]) not in ("args", "kwargs", "__call__")
                ]
                sig = "(" + ", ".join(p_names) + ")"
                if name and api_path and name not in apis:
                    apis[name] = (api_path, {"signature": sig, "doc_str": doc_str})
                aliases_raw = item.get("aliases")
                for alias in aliases_raw if isinstance(aliases_raw, list) else ():
                    if isinstance(alias, str) and "." in alias:
                        a_name = alias.rsplit(".", 1)[-1]
                        if a_name not in apis:
                            apis[a_name] = (alias, {"signature": sig, "doc_str": doc_str})
        return apis

    for mod_name, syms in raw_json.items():
        if not isinstance(syms, dict):
            continue
        for sym_name, info in syms.items():
            if isinstance(info, dict) and sym_name not in apis:
                apis[sym_name] = (
                    f"{mod_name}.{sym_name}",
                    {
                        "signature": str(info.get("signature") or ""),
                        "doc_str": str(info.get("doc_str") or ""),
                    },
                )
    return apis


def parse_defs(filepath: str, zero_api: set[str]) -> None:
    """Parse public function, class, and assignment names from a Python source file.

    Args:
        filepath: Path to the Python file to parse.
        zero_api: Set of discovered API symbol names to populate.

    """
    with open(filepath, encoding="utf-8") as f:
        tree: ast.Module = ast.parse(f.read(), filename=filepath)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
            zero_api.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    zero_api.add(target.id)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and not node.target.id.startswith("_")
        ):
            zero_api.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound_name = alias.asname if alias.asname is not None else alias.name.split(".")[-1]
                if not bound_name.startswith("_"):
                    zero_api.add(bound_name)


def check_parity(
    snapshot_path: str | None = None,
    src_dir: str = "src/zero_mlx",
    missing_api_path: str = "MLX_MISSING_API.md",
    snapshot_name: str = DEFAULT_SNAPSHOT_NAME,
) -> bool:
    """Verify that all APIs in `mlx_v0.33.0.json` exist in `src/zero_mlx` and update `MLX_MISSING_API.md`.

    Args:
        snapshot_path: Optional explicit snapshot file path override.
        src_dir: Root directory of `zero_mlx` source files.
        missing_api_path: Output markdown file tracking missing APIs.
        snapshot_name: Packaged snapshot identifier in `ml_ecosystem_snapshots` (default `'mlx_v0.33.0.json'`).

    Returns:
        True if `MLX_MISSING_API.md` is unchanged and zero APIs are missing, False otherwise.

    """
    resolved = _resolve_packaged_snapshot(
        snapshot_path=snapshot_path,
        snapshot_name=snapshot_name,
    )
    if resolved is None:
        target_desc = snapshot_path if snapshot_path is not None else snapshot_name
        print(f"Error: {target_desc} not found.")
        return False

    raw_json = _JSON_ADAPTER.validate_json(pathlib.Path(resolved).read_text(encoding="utf-8"))
    mlx_apis = _extract_snapshot_apis(raw_json) if isinstance(raw_json, dict) else {}

    zero_api: set[str] = set()
    for root, _, files in os.walk(src_dir):
        for file in files:
            if file.endswith(".py"):
                parse_defs(os.path.join(root, file), zero_api)

    missing_apis: list[tuple[str, str, dict[str, str]]] = []
    for name, (full_name, info) in mlx_apis.items():
        if name not in zero_api:
            missing_apis.append((name, full_name, info))

    missing_apis.sort(key=lambda x: x[1])

    lines: list[str] = [
        "# Missing MLX APIs Implementation Plan",
        "",
        "This document tracks the missing MLX APIs that need to be implemented in zero-mlx.",
        "",
        "| Status | Name | Signature | Docstring |",
        "|---|---|---|---|",
    ]

    for _, full_name, info in missing_apis:
        sig: str = info.get("signature", "")
        sig = sig.replace("|", r"\|").replace(NL, " ").replace(CR, " ")
        if not sig.startswith("("):
            sig = "(" + sig + ")"
        if len(sig) > 200:
            sig = sig[:197] + "..."

        doc_str: str = info.get("doc_str", "")
        doc_str = doc_str.replace("|", r"\|").replace(NL, " ").replace(CR, " ").replace("`", "")
        if len(doc_str) > 200:
            doc_str = doc_str[:197] + "..."

        lines.append(f"| [ ] | `{full_name}` | `{sig}` | {doc_str} |")

    md_content: str = NL.join(lines) + NL

    existing_content: str = ""
    if os.path.exists(missing_api_path):
        with open(missing_api_path, encoding="utf-8") as f:
            existing_content = f.read()

    with open(missing_api_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    if existing_content != md_content or len(missing_apis) > 0:
        print(f"API parity check failed: {len(missing_apis)} missing APIs ({missing_api_path}).")
        return False

    print("API parity check passed.")
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for checking API parity against `mlx_v0.33.0.json`.

    Args:
        argv: Optional CLI arguments (`[snapshot_path_override]`).

    Returns:
        Exit code 0 on pass, 1 on failure.

    """
    snap_override: str | None = argv[0] if argv else None
    if not check_parity(snapshot_path=snap_override):
        sys.exit(1)
    return 0


if __name__ == "__main__":
    main()
