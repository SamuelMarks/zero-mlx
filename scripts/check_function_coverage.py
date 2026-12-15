#!/usr/bin/env python3
"""AST-versus-`coverage.json` validator enforcing 100% function execution coverage."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import pathlib
import sys
from typing import Sequence

from pydantic import JsonValue, TypeAdapter


@dataclass(frozen=True)
class _FileCoveragePayload:
    """Validated per-file execution record parsed from `coverage.json`."""

    executed_lines: tuple[int, ...]
    excluded_lines: tuple[int, ...]


def _parse_int_tuple(raw: JsonValue) -> tuple[int, ...]:
    """Extract a tuple of non-boolean integers from a JSON array value.

    Args:
        raw: Candidate `JsonValue` expected to be a JSON list of line numbers.

    Returns:
        Tuple of integer line numbers.

    """
    if not isinstance(raw, list):
        return ()
    return tuple(item for item in raw if isinstance(item, int) and not isinstance(item, bool))


def _parse_coverage_files(json_text: str) -> dict[str, _FileCoveragePayload]:
    """Parse `coverage.json` text into normalized POSIX file paths and line sets.

    Args:
        json_text: Raw UTF-8 JSON text read from `coverage.json`.

    Returns:
        Mapping from POSIX file path to `_FileCoveragePayload`.

    """
    root: JsonValue = TypeAdapter(JsonValue).validate_json(json_text)
    if not isinstance(root, dict):
        return {}
    raw_files = root.get("files")
    if not isinstance(raw_files, dict):
        return {}
    parsed: dict[str, _FileCoveragePayload] = {}
    for file_key, entry in raw_files.items():
        if isinstance(entry, dict):
            parsed[pathlib.Path(file_key).as_posix()] = _FileCoveragePayload(
                executed_lines=_parse_int_tuple(entry.get("executed_lines")),
                excluded_lines=_parse_int_tuple(entry.get("excluded_lines")),
            )
    return parsed


def _is_overload_or_protocol_stub(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether `func_node` is a non-executable `@overload` or protocol body stub.

    Args:
        func_node: AST function or method definition node.

    Returns:
        `True` when `func_node` is decorated with `@overload` or has only a docstring/`...` body.

    """
    for dec in func_node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True

    for idx, stmt in enumerate(func_node.body):
        is_doc = (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        is_ellipsis = (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is Ellipsis
        )
        if not is_doc and not is_ellipsis:
            return False
    return True


def _executable_body_lines(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[int]:
    """Collect direct executable statement line numbers belonging to `func_node`.

    Args:
        func_node: AST function or method definition node.

    Returns:
        Line numbers of executable statements inside `func_node`'s own body.

    """
    lines: set[int] = set()
    stack: list[ast.AST] = []
    for idx, stmt in enumerate(func_node.body):
        is_doc = (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        if not is_doc:
            stack.append(stmt)

    while stack:
        curr = stack.pop()
        if isinstance(curr, ast.stmt):
            lines.add(curr.lineno)
        if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(curr))
    return lines


def check_function_coverage(
    cov_json_path: str | pathlib.Path = "coverage.json",
    target_dirs: Sequence[str] = ("src/zero_mlx", "scripts"),
) -> list[str]:
    """Verify every executable function in `target_dirs` has at least one executed body line.

    Args:
        cov_json_path: Path to the `coverage.json` file produced by `pytest --cov`.
        target_dirs: Directories or Python files to audit for 100% function coverage.

    Returns:
        Human-readable violation messages for any unexecuted functions or missing report.

    """
    cov_path = pathlib.Path(cov_json_path)
    if not cov_path.is_file():
        return [f"{cov_path}: coverage JSON file does not exist"]

    normalized_files = _parse_coverage_files(cov_path.read_text(encoding="utf-8"))

    violations: list[str] = []
    for entry in target_dirs:
        root = pathlib.Path(entry)
        py_files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for py_file in py_files:
            rel_key = py_file.as_posix()
            rel_suffix = rel_key.lstrip("/")
            matching_covs = [
                cov_val
                for cand_key, cov_val in normalized_files.items()
                if cand_key == rel_key or cand_key.endswith(f"/{rel_suffix}")
            ]
            if not matching_covs:
                violations.append(f"{rel_key}:1: File missing from coverage report")
                continue

            file_cov = matching_covs[0]
            covered = set(file_cov.executed_lines) | set(file_cov.excluded_lines)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and not _is_overload_or_protocol_stub(node):
                    body_lines = _executable_body_lines(node)
                    if not (body_lines & covered):
                        violations.append(
                            f"{rel_key}:{node.lineno}: Function '{node.name}' was never executed"
                        )
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point validating 100% AST function coverage against `coverage.json`.

    Args:
        argv: Optional command-line arguments `[cov_json_path, *target_dirs]`.

    Returns:
        Exit code (`0` when 100% of functions are covered, `1` otherwise).

    """
    args = list(argv if argv is not None else sys.argv[1:])
    cov_json = args[0] if args else "coverage.json"
    targets: Sequence[str] = tuple(args[1:]) if len(args) > 1 else ("src/zero_mlx", "scripts")

    violations = check_function_coverage(cov_json_path=cov_json, target_dirs=targets)
    if violations:
        for violation in violations:
            print(f"  {violation}")
        return 1

    print("100% function coverage check passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
