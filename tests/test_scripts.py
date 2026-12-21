"""Unit tests for all quality, parity, and snapshot scripts in `scripts/`."""

from __future__ import annotations

import pathlib
import pytest

import scripts.check_3rdparty_imports as c3p
import scripts.check_api_parity as cap
import scripts.check_api_snapshot as cas
import scripts.check_compiler_test_completeness as cctc
import scripts.check_docstrings as cdoc
import scripts.generate_api_matrix as gam
import scripts.generate_snapshot as gsnap
import scripts.lint_pass as lpass
import scripts.lint_typing as ltype
import scripts.update_badges as ubadges

NL: str = chr(10)


def _write_lines(path: pathlib.Path, lines: list[str]) -> None:
    """Write a list of lines joined by newline to `path`.

    Args:
        path: File path to write.
        lines: Lines to join and write.

    """
    path.write_text(NL.join(lines) + NL, encoding="utf-8")


def _resolve_requirements_chain(req_path: pathlib.Path) -> str:
    """Recursively expand `-r <file>` directives in a pip requirements file.

    Args:
        req_path: Path to the root requirements file.

    Returns:
        Concatenated requirements text after expanding nested `-r` includes.

    """
    expanded: list[str] = []
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        stripped: str = raw_line.strip()
        if stripped.startswith("-r "):
            nested_name: str = stripped[3:].strip()
            expanded.append(_resolve_requirements_chain(req_path.parent / nested_name))
        else:
            expanded.append(raw_line)
    return NL.join(expanded)


def _assert_no_build_isolation_uses_no_deps(script_text: str) -> None:
    """Verify every `pip install --no-build-isolation` command scopes installation with `--no-deps`.

    Passing `--no-build-isolation` without `--no-deps` forces `pip` to disable PEP 517 build
    isolation globally across transitive VCS dependencies (such as `griffe @ git+...@rest`),
    breaking packages whose `[build-system].requires` (e.g. `pdm-backend`) are absent from the
    ambient Python environment.

    Args:
        script_text: Shell or workflow text containing `pip install` commands.

    """
    matched_lines: list[str] = [
        line.strip()
        for line in script_text.splitlines()
        if "pip install" in line and "--no-build-isolation" in line
    ]
    assert len(matched_lines) >= 1
    for cmd_line in matched_lines:
        assert "--no-deps" in cmd_line
        assert ".[" not in cmd_line


def _assert_no_deps_snapshots_installs_prereqs(
    script_text: str,
    req_test_text: str,
) -> None:
    """Verify `--no-deps` `ml-ecosystem-snapshots` scripts still install `cdd` and `griffe`.

    Installing `ml-ecosystem-snapshots` with `--no-deps` avoids its older `ml-switcheroo-ir`
    direct-URL pin, but skips all of its `Requires-Dist` entries (`cdd` and `griffe @ git+...@rest`).
    Those prerequisites must therefore be declared in `requirements-test.txt` and installed via a
    full dependency-resolving `pip install` pass (never `pip install --no-deps` on `griffe`).

    Args:
        script_text: Shell or workflow text containing `pip install` commands.
        req_test_text: Expanded `requirements-test.txt` manifest text.

    """
    no_deps_snapshot_lines: list[str] = [
        line.strip()
        for line in script_text.splitlines()
        if "ml-ecosystem-snapshots" in line and "--no-deps" in line
    ]
    assert len(no_deps_snapshot_lines) >= 1
    assert (
        "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl"
        in req_test_text
    )
    assert "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest" in req_test_text
    assert (
        "grep -vhE '^(#|-r |ml-ecosystem-snapshots|$)' requirements.txt requirements-test.txt requirements-dev.txt | pip install -r /dev/stdin"
        in script_text
    )
    for line in script_text.splitlines():
        if "pip install" in line and "--no-deps" in line:
            assert "griffe" not in line


def test_check_3rdparty_imports(tmp_path: pathlib.Path) -> None:
    """Test `scripts/check_3rdparty_imports.py` across allowed, stdlib, and forbidden imports.

    Args:
        tmp_path: Pytest temporary directory fixture.

    """
    assert c3p.is_stdlib("") is True
    assert c3p.is_stdlib("os") is True
    assert c3p.is_stdlib("sys") is True
    assert c3p.is_stdlib("nonexistent_xyz_package_999") is False
    assert c3p.is_stdlib("pytest") is False
    c3p.FALLBACK_STDLIB.discard("urllib")
    try:
        assert c3p.is_stdlib("urllib") is True
    finally:
        c3p.FALLBACK_STDLIB.add("urllib")

    good_file = tmp_path / "good.py"
    _write_lines(
        good_file,
        [
            '"""Good module."""',
            "import os",
            "import zero_jax",
            "from . import sibling",
            "from pydantic import BaseModel",
            "import importlib",
            'importlib.import_module("json")',
            'importlib.import_module(name="os")',
            "import sys",
            '_ = sys.modules["os"]',
            'sys.modules.get("os")',
            "x = len([1, 2])",
            "x.bit_length()",
        ],
    )
    assert c3p.check_file(str(good_file)) is True
    assert c3p.main([str(good_file)]) == 0

    good_test_file = tmp_path / "test_good.py"
    _write_lines(
        good_test_file,
        [
            '"""Good test module."""',
            "import pytest",
            "import scripts.lint_pass",
        ],
    )
    assert c3p.check_file(str(good_test_file)) is True

    bad_syntax = tmp_path / "bad_syntax.py"
    _write_lines(bad_syntax, ["def broken("])
    assert c3p.check_file(str(bad_syntax)) is False

    bad_file = tmp_path / "bad.py"
    _write_lines(
        bad_file,
        [
            '"""Bad module."""',
            "import requests",
            "from numpy import array",
            "from ml_switcheroo_compiler.backends.numpy.eager import np",
            "t.numpy()",
            "__import__(x)",
            "__import__()",
            "import importlib",
            'importlib.import_module(name="scipy")',
            "importlib.import_module(other=1)",
            "import sys",
            'sys.modules.get("torch")',
            "_ = sys.modules[k]",
            '_ = sys.modules["torch"]',
        ],
    )
    assert c3p.check_file(str(bad_file)) is False
    with pytest.raises(SystemExit):
        c3p.main([str(bad_file)])


def test_lint_typing(tmp_path: pathlib.Path) -> None:
    """Test `scripts/lint_typing.py` across clean and violating files.

    Args:
        tmp_path: Pytest temporary directory fixture.

    """
    assert ltype.scan_directory(str(tmp_path / "missing_dir")) == []

    clean_file = tmp_path / "clean.py"
    _write_lines(
        clean_file,
        [
            '"""Clean module."""',
            "from __future__ import annotations",
            "class A:",
            '    """Doc."""',
            "    def __eq__(self, other: int) -> bool:",
            '        """Doc."""',
            "        return True",
            "    def fn(self, x: int, *args: int, **kwargs: int) -> int:",
            '        """Doc."""',
            "        return sops.cast(x, int)",
        ],
    )
    assert ltype.scan_file(str(clean_file)) == []
    assert ltype.scan_directory(str(clean_file)) == []
    assert ltype.main([str(clean_file)]) == 0

    sub_dir = tmp_path / "pkg"
    sub_dir.mkdir()
    (sub_dir / "note.txt").write_text("not python", encoding="utf-8")

    bad_syntax = sub_dir / "syntax_err.py"
    _write_lines(bad_syntax, ["def f("])
    assert len(ltype.scan_file(str(bad_syntax))) == 1

    bad_file = sub_dir / "bad_typing.py"
    p_nc = "pragma: " + "no cover"
    r_nq = "ruff: " + "noqa"
    t_ig = "type: " + "ignore"
    _write_lines(
        bad_file,
        [
            '"""Bad module."""',
            f"# {r_nq}",
            "from builtins import ellipsis",
            "from typing import Any, cast",
            "import typing",
            f"x: Any = 1  # {p_nc}",
            f"y: typing.Any = 2  # {t_ig}",
            "z: ellipsis = ...",
            "Any = int",
            "def untyped(a, b: object):",
            '    getattr(a, "x")',
            "    typing.cast(int, a)",
            "    _ = a.__dict__",
            "def __getattr__(self: int, k: str) -> int:",
            "    return 1",
        ],
    )
    violations = ltype.scan_directory(str(tmp_path))
    assert len(violations) >= 8
    assert any("prohibited import 'ellipsis'" in v for v in violations)
    assert any("prohibited type annotation 'ellipsis'" in v for v in violations)
    with pytest.raises(SystemExit):
        ltype.main([str(bad_file)])


def test_check_docstrings(tmp_path: pathlib.Path) -> None:
    """Test `scripts/check_docstrings.py` across documented and undocumented files.

    Args:
        tmp_path: Pytest temporary directory fixture.

    """
    assert cdoc.scan_path(str(tmp_path / "nonexistent")) == []

    good_file = tmp_path / "good_doc.py"
    _write_lines(
        good_file,
        [
            '"""Valid module docstring."""',
            "",
            "class MyClass:",
            '    """Valid class docstring."""',
            "    def method(self, x: int, *args: int, **kwargs: int) -> int:",
            '        """Valid method docstring.',
            "",
            "        Args:",
            "            x: First param.",
            "            *args: Varargs.",
            "            **kwargs: Kwargs.",
            "",
            "        Returns:",
            "            Result.",
            "",
            "        Notes:",
            "            Extra notes after Returns.",
            '        """',
            "        return x",
            "",
            "def test_helper(a: int) -> None:",
            '    """Test function documents its arguments.',
            "",
            "    Args:",
            "        a: Input integer.",
            '    """',
            "    assert a == 1",
        ],
    )
    assert cdoc.scan_path(str(good_file)) == []
    assert cdoc.main([str(good_file)]) == 0

    (tmp_path / "readme.txt").write_text("text", encoding="utf-8")

    bad_syntax = tmp_path / "bad_syntax.py"
    _write_lines(bad_syntax, ["def broken("])
    assert len(cdoc.check_file_docstrings(str(bad_syntax))) == 1

    placeholder_mod = tmp_path / "placeholder.py"
    _write_lines(
        placeholder_mod,
        [
            '"""Module docstring."""',
            "class C:",
            '    """Docstring."""',
            "def f():",
            '    """Call."""',
            "    return 1",
        ],
    )
    assert len(cdoc.check_file_docstrings(str(placeholder_mod))) == 3

    missing_doc = tmp_path / "missing.py"
    _write_lines(
        missing_doc,
        [
            "class UndocClass:",
            "    pass",
            "def undoc_fn(a: int, b: int) -> int:",
            "    return a",
            "def partial_doc(a: int, b: int) -> int:",
            '    """Has summary.',
            "",
            "    Args:",
            "        a: Documented.",
            "        not-an-identifier",
            "",
            "    Returns:",
            "        Int.",
            '    """',
            "    return a + b",
        ],
    )
    errs = cdoc.scan_path(str(tmp_path))
    assert len(errs) >= 4
    with pytest.raises(SystemExit):
        cdoc.main([str(missing_doc)])


def test_lint_pass(tmp_path: pathlib.Path) -> None:
    """Test `scripts/lint_pass.py` across valid and vacuous test files.

    Args:
        tmp_path: Pytest temporary directory fixture.

    """
    assert lpass.main(["--tests-dir", str(tmp_path / "missing")]) == 0

    good_test = tmp_path / "test_good.py"
    _write_lines(
        good_test,
        [
            '"""Good test module."""',
            "import pytest",
            "def test_one() -> None:",
            '    """Doc."""',
            "    assert 1 + 1 == 2",
            "def test_two() -> None:",
            '    """Doc."""',
            "    pytest.raises(ValueError)",
            "def test_three() -> None:",
            '    """Doc."""',
            "    decorator(assert_helper)(1)",
            "    obj.other_method()",
            "def test_four() -> None:",
            '    """Doc."""',
            "    try:",
            "        x = 1",
            "    except ValueError:",
            "        y = 2",
            "    obj[0](1)",
            "    obj.assert_equal(1, 1)",
        ],
    )
    assert lpass.check_test_file_ast(str(good_test)) == []
    assert lpass.main(["--tests-dir", str(tmp_path)]) == 0

    (tmp_path / "ignore.txt").write_text("txt", encoding="utf-8")

    bad_syntax = tmp_path / "test_syntax.py"
    _write_lines(bad_syntax, ["def test_x("])
    assert lpass.check_test_file_ast(str(bad_syntax)) == []

    bad_test = tmp_path / "test_bad.py"
    _write_lines(
        bad_test,
        [
            '"""Bad test module."""',
            "def test_empty() -> None:",
            "    x = 1",
            "def test_vacuous_true() -> None:",
            "    assert True",
            "def test_self_eq() -> None:",
            "    x = 1",
            "    assert x == x",
            "def test_indirect_self_eq() -> None:",
            "    a = compute(1)",
            "    b = compute(1)",
            "    assert a == b",
            "def test_excluded_middle() -> None:",
            "    x = 1",
            "    assert x is None or x is not None",
            "def test_and_not_or() -> None:",
            "    x = 1",
            "    assert x == 1 and x != 2",
            "def test_or_non_tautology() -> None:",
            "    x = 1",
            "    assert x == 1 or x == 2",
            "def test_or_true() -> None:",
            "    x = 1",
            "    assert x == 2 or True",
            "def test_swallowed() -> None:",
            "    try:",
            "        assert 1 == 2",
            "    except:",
            "        pass",
            "def test_catch_assertion() -> None:",
            "    try:",
            "        assert 1 == 1",
            "    except AssertionError:",
            "        x = 2",
            "    except ValueError:",
            "        pass",
            "def test_skipped() -> None:",
            '    pytest.skip("skipped")',
        ],
    )
    errs = lpass.check_test_file_ast(str(bad_test))
    assert len(errs) >= 6
    with pytest.raises(SystemExit):
        lpass.main(["--tests-dir", str(tmp_path)])


def test_generate_snapshot_and_parity(tmp_path: pathlib.Path) -> None:
    """Test `generate_snapshot.py`, `check_api_parity.py`, and `check_api_snapshot.py`.

    Args:
        tmp_path: Pytest temporary directory fixture.

    """
    refs = gsnap.collect_ghost_snapshot(include_nonpublic=False)
    assert isinstance(refs, dict)

    assert gsnap._is_stale_user_cache("~/.cache/ml_ecosystem_snapshots/mlx_v0.33.0.json") is True
    assert gsnap._is_stale_user_cache(str(tmp_path / "snap.json")) is False

    live_res = gsnap.extract_live_mlx_snapshot(include_nonpublic=False)
    assert gsnap.main(["--extract-live"]) == 1
    assert gsnap.main(["--extract-live", "--framework", "ir"]) == 0
    _ = live_res

    eco_file = tmp_path / "eco.json"
    _write_lines(
        eco_file,
        [
            '{"categories": {"skip_not_list": 1, "array_api": ["skip_not_dict", {"name": "add", "api_path": "mlx.core.add", "kind": "function", "params": [{"name": "a", "kind": "POSITIONAL_OR_KEYWORD"}, {"name": "args", "kind": "VAR_POSITIONAL"}], "aliases": ["mlx.core.abs", "mlx.core.missing_alias_xyz"], "docstring": ""}, {"name": "add", "api_path": "mlx.core.add", "kind": "function", "params": [], "aliases": ["mlx.core.abs"], "docstring": "Duplicate"}, {"name": "annotations", "api_path": "mlx.core.annotations", "kind": "function", "params": [], "docstring": "Doc"}, {"name": "abs", "api_path": "mlx.core.abs", "kind": "function", "params": "bad_params_not_list", "docstring": "Doc"}, {"name": "bad_p", "api_path": "mlx.unknown.bad_p", "kind": "function", "params": [{"name": "a"}, "bad_param"], "aliases": [123, "nodot", ".empty"], "docstring": ""}, {"name": "no_dot", "api_path": "nodot"}, {"name": "empty_mod", "api_path": ".bad"}, {"name": "missing_sym", "api_path": "mlx.core.missing_sym", "kind": "function", "params": "not_a_list", "docstring": "Doc"}]}}'
        ],
    )
    snap = gsnap.load_packaged_mlx_snapshot(snapshot_path=str(eco_file))
    assert "mlx.core" in snap
    assert "add" in snap["mlx.core"]
    assert gsnap.main(["--snapshot-path", str(eco_file)]) == 0
    assert gsnap.main(["--snapshot", "missing_mlx_snap"]) == 1
    assert gsnap.main([]) == 0
    assert gsnap.load_packaged_mlx_snapshot(snapshot_path=str(tmp_path / "none.json")) == {}

    list_json = tmp_path / "list.json"
    _write_lines(list_json, ["[1, 2, 3]"])
    assert gsnap.load_packaged_mlx_snapshot(snapshot_path=str(list_json)) == {}

    assert gsnap.load_packaged_mlx_snapshot(snapshot_path=None) != {}
    assert gsnap.resolve_packaged_mlx_snapshot_path(snapshot_name="missing_mlx_snap") is None
    assert cap.check_parity(snapshot_name="missing_mlx_snap") is False
    assert cas.resolve_ecosystem_v011_path(snapshot_name="missing_mlx_snap") == []

    assert cap.check_parity(snapshot_path=str(tmp_path / "nonexistent.json")) is False
    assert (
        cap.check_parity(snapshot_path=str(list_json), missing_api_path=str(tmp_path / "L.md"))
        is False
    )
    assert cap.main([]) == 0
    with pytest.raises(SystemExit):
        cap.main([str(tmp_path / "nonexistent.json")])

    custom_snap = tmp_path / "custom_snap.json"
    long_sig = "a" * 210
    long_doc = "b" * 210
    _write_lines(
        custom_snap,
        [
            f'{{"skip_non_dict": 1, "mlx.empty_mod": {{"skip": 1}}, "mlx.core": {{"missing_op": {{"signature": "{long_sig}", "doc_str": "{long_doc}"}}, "short_missing": {{"signature": "(x)", "doc_str": "Short"}}, "add": {{"signature": "(a, b)", "doc_str": "Add"}}}}, "mlx.core.sub": {{"missing_op": {{"signature": "(x)", "doc_str": "Sub"}}}}}}'
        ],
    )
    assert "mlx.core" in gsnap.load_packaged_mlx_snapshot(snapshot_path=str(custom_snap))
    missing_md = tmp_path / "MISSING.md"
    assert (
        cap.check_parity(
            snapshot_path=str(custom_snap),
            src_dir="src/zero_mlx",
            missing_api_path=str(missing_md),
        )
        is False
    )
    assert (
        cap.check_parity(
            snapshot_path=str(eco_file),
            src_dir="src/zero_mlx",
            missing_api_path=str(missing_md),
        )
        is False
    )
    ok_custom_snap = tmp_path / "ok_custom_snap.json"
    _write_lines(
        ok_custom_snap, ['{"mlx.core": {"add": {"signature": "(a, b)", "doc_str": "Add"}}}']
    )
    ok_md = tmp_path / "OK_MISSING.md"
    assert cap.check_parity(snapshot_path=str(ok_custom_snap), missing_api_path=str(ok_md)) is False
    assert cap.check_parity(snapshot_path=str(ok_custom_snap), missing_api_path=str(ok_md)) is True

    assert cas.get_public_api(None) == set()
    assert cas.verify_snapshot(snapshot_path=str(tmp_path / "nonexistent.json")) is False
    assert cas.verify_snapshot(snapshot_name="missing_mlx_snap") is False
    assert (
        cas.verify_snapshot(
            snapshot_path=str(custom_snap),
            ecosystem_path=str(custom_snap),
        )
        is False
    )
    assert (
        cas.verify_snapshot(
            snapshot_path=str(custom_snap),
            ecosystem_path=str(eco_file),
        )
        is False
    )
    assert (
        cas.verify_snapshot(
            snapshot_path=str(eco_file),
            ecosystem_path=str(eco_file),
        )
        is False
    )
    assert (
        cas.verify_snapshot(
            snapshot_path=str(list_json),
            ecosystem_path=str(list_json),
        )
        is True
    )
    assert (
        cas.verify_snapshot(
            snapshot_path=str(custom_snap),
            ecosystem_path=str(tmp_path / "none.json"),
        )
        is False
    )
    assert cas.main([]) == 0
    with pytest.raises(SystemExit):
        cas.main([str(tmp_path / "nonexistent.json")])

    import importlib.util
    import types
    import zero_mlx as z_mlx_mod
    from ml_switcheroo_ir.schema.ghost import GhostParam, GhostRef, ParameterKind

    undoc_path = tmp_path / "zero_mlx_test_undoc.py"
    _write_lines(undoc_path, ["x: int = 1"])
    spec_u = importlib.util.spec_from_file_location("zero_mlx_test_undoc", str(undoc_path))
    assert spec_u is not None and spec_u.loader is not None
    undoc_mod = importlib.util.module_from_spec(spec_u)
    spec_u.loader.exec_module(undoc_mod)
    assert (
        cas.verify_module_hierarchy(
            (
                ("zero_mlx", z_mlx_mod),
                ("zero_mlx_test_undoc", undoc_mod),
                ("zero_mlx_nonexistent_mod_xyz", None),
            )
        )
        == 2
    )

    fake_pkg = tmp_path / "fake_pkg"
    fake_sub = fake_pkg / "sub"
    fake_sub.mkdir(parents=True)
    _write_lines(
        fake_pkg / "__init__.py",
        [
            '"""Fake top package."""',
            "class RootBase:",
            '    """Root base."""',
            "    def __init__(self, root_arg: int) -> None:",
            '        """Init."""',
            "        self.root_attr = root_arg",
        ],
    )
    _write_lines(
        fake_pkg / "helper.py",
        [
            '"""Fake helper module."""',
            "def _private_helper() -> int:",
            '    """Private helper."""',
            "    return 0",
            "class HelperBase:",
            '    """Helper base."""',
            "    def __init__(self, helper_arg: int) -> None:",
            '        """Init."""',
            "        self.helper_attr = helper_arg",
        ],
    )
    _write_lines(fake_sub / "__init__.py", ['"""Fake subpackage."""'])
    fake_mod_path = fake_sub / "fake_mlx_mod.py"
    _write_lines(
        fake_mod_path,
        [
            '"""Fake module for testing verify_ghost_ref_signature."""',
            "from .. import RootBase",
            "from .. import helper",
            "from ..helper import *",
            "class Box:",
            '    """Container."""',
            "    alias = None",
            "    (pair_a, pair_b) = (1, 2)",
            "class DummyCls(helper.HelperBase, RootBase):",
            '    """Doc."""',
            "    existing_attr: int = 1",
            "    def __init__(self, typed_arg: int, untyped_arg) -> None:",
            '        """Doc."""',
            "        _ = (typed_arg, untyped_arg)",
            "class InheritedCls(helper.HelperBase, RootBase):",
            '    """Inherits init_params from HelperBase."""',
            "def dummy_fn(typed_arg: int, **kwargs: int) -> int:",
            '    """Doc."""',
            "    _ = kwargs",
            "    return typed_arg",
            "Box.alias = dummy_fn",
            "fn_alias = dummy_fn",
            "def undoc_fn(untyped_arg) -> None:",
            "    _ = untyped_arg",
        ],
    )
    fake_mod = types.ModuleType("fake_pkg.sub.fake_mlx_mod")
    fake_mod.__file__ = str(fake_mod_path)
    mem_mod = types.ModuleType("in_memory_mod")
    mem_mod.__file__ = None

    assert (
        cas.verify_class_members(
            {"mlx.core": fake_mod, "mlx.mem": mem_mod},
            {
                ("mlx.missing", "X"): ("a",),
                ("mlx.mem", "X"): ("a",),
                ("mlx.core", "MissingCls"): ("a",),
                ("mlx.core", "DummyCls"): (
                    "existing_attr",
                    "helper_attr",
                    "root_attr",
                    "missing_attr",
                ),
            },
        )
        == 1
    )

    ref_missing = GhostRef(name="absent", api_path="mlx.core.absent", kind="function")
    assert cas.verify_ghost_ref_signature(ref_missing, fake_mod) == 1

    ref_kind1 = GhostRef(name="dummy_fn", api_path="mlx.core.dummy_fn", kind="class")
    assert cas.verify_ghost_ref_signature(ref_kind1, fake_mod) == 1

    ref_kind2 = GhostRef(
        name="DummyCls",
        api_path="mlx.core.DummyCls",
        kind="function",
        params=[
            GhostParam(name="args", kind=ParameterKind.VAR_POSITIONAL),
            GhostParam(name="typed_arg", kind=ParameterKind.POSITIONAL_OR_KEYWORD),
            GhostParam(name="untyped_arg", kind=ParameterKind.POSITIONAL_OR_KEYWORD),
            GhostParam(name="missing_param", kind=ParameterKind.POSITIONAL_OR_KEYWORD),
        ],
    )
    assert cas.verify_ghost_ref_signature(ref_kind2, fake_mod) == 3

    ref_undoc = GhostRef(
        name="undoc_fn",
        api_path="mlx.core.undoc_fn",
        kind="function",
        params=[GhostParam(name="missing_p", kind=ParameterKind.POSITIONAL_OR_KEYWORD)],
    )
    assert cas.verify_ghost_ref_signature(ref_undoc, fake_mod) == 2

    ref_varkw = GhostRef(
        name="dummy_fn",
        api_path="mlx.core.dummy_fn",
        kind="function",
        params=[GhostParam(name="extra_kw", kind=ParameterKind.POSITIONAL_OR_KEYWORD)],
    )
    assert cas.verify_ghost_ref_signature(ref_varkw, fake_mod) == 0


def test_compiler_completeness_and_matrix_and_badges(tmp_path: pathlib.Path) -> None:
    """Test `check_compiler_test_completeness.py`, `generate_api_matrix.py`, and `update_badges.py`.

    Args:
        tmp_path: Pytest temporary directory fixture.

    """
    assert cctc.main([]) == 0
    tmp_track = tmp_path / "TRACK.md"
    with pytest.raises(SystemExit):
        cctc.main([str(tmp_track)])
    assert (
        cctc.check_completeness(tests_dir=str(tmp_path / "no_tests"), tracking_file=str(tmp_track))
        is False
    )
    assert (
        cctc.check_completeness(tests_dir=str(tmp_path / "no_tests"), tracking_file=str(tmp_track))
        is True
    )

    rst_dir = tmp_path / "docs"
    rst_dir.mkdir()
    _write_lines(
        rst_dir / "ops.rst",
        [
            "Operations",
            "==========",
            ".. autosummary::",
            "   :toctree: _autosummary",
            "",
            "   add",
            "   subtract",
            "",
            "EndSection",
        ],
    )
    out_matrix = tmp_path / "MATRIX.md"
    mat = gam.generate_matrix(
        docs_dir=str(rst_dir),
        output_file=str(out_matrix),
        api_categories=("ops.rst", "missing.rst"),
    )
    assert "`add`" in mat
    snap_matrix = tmp_path / "SNAP_MATRIX.md"
    mat_snap = gam.generate_matrix(
        docs_dir=str(tmp_path / "nonexistent_docs"),
        output_file=str(snap_matrix),
    )
    assert "mlx.core" in mat_snap
    eco_mat_json = tmp_path / "eco_mat.json"
    _write_lines(
        eco_mat_json,
        [
            '{"categories": {"skip": 1, "arr": ["skip", {"api_path": "nodot"}, {"api_path": ".bad"}, {"api_path": "mlx.core.add", "aliases": [123, "mlx.core.linalg.matmul"]}]}}'
        ],
    )
    assert "mlx.core" in gam.generate_matrix(
        docs_dir=str(tmp_path / "nonexistent_docs"),
        output_file=str(snap_matrix),
        snapshot_path=str(eco_mat_json),
    )
    mod_mat_json = tmp_path / "mod_mat.json"
    _write_lines(mod_mat_json, ['{"skip": 1, "mlx.core": {"add": {"doc_str": "Add"}}}'])
    assert "mlx.core" in gam.generate_matrix(
        docs_dir=str(tmp_path / "nonexistent_docs"),
        output_file=str(snap_matrix),
        snapshot_path=str(mod_mat_json),
    )
    assert "Requirement:" in gam.generate_matrix(
        docs_dir=str(tmp_path / "nonexistent_docs"),
        output_file=str(snap_matrix),
        snapshot_name="missing_mlx_snap",
    )
    assert "Requirement:" in gam.generate_matrix(
        docs_dir=str(tmp_path / "nonexistent_docs"),
        output_file=str(snap_matrix),
        snapshot_path=str(tmp_path / "missing_mat.json"),
    )
    assert gam.main([]) == 0

    assert ubadges.get_color(100.0) == "brightgreen"
    assert ubadges.get_color(95.0) == "green"
    assert ubadges.get_color(85.0) == "yellowgreen"
    assert ubadges.get_color(75.0) == "yellow"
    assert ubadges.get_color(65.0) == "orange"
    assert ubadges.get_color(50.0) == "red"
    assert ubadges.format_cov(100.0) == "100"
    assert ubadges.format_cov(99.5) == "99.5"
    assert ubadges.get_doc_coverage() == 100.0

    cov_json = tmp_path / "cov.json"
    _write_lines(cov_json, ['{"totals": {"percent_covered": 100.0}}'])
    readme = tmp_path / "README.md"
    _write_lines(
        readme,
        [
            "# Title",
            "[![Test Coverage](https://img.shields.io/badge/test_coverage-50%25-red.svg)](#)",
            "[![Doc Coverage](https://img.shields.io/badge/doc_coverage-50%25-red.svg)](#)",
        ],
    )
    ubadges.update_readme(readme_path=str(readme), cov_json_path=str(cov_json))
    bad_cov_json = tmp_path / "bad_cov.json"
    _write_lines(bad_cov_json, ["not_json"])
    assert ubadges.get_test_coverage(cov_json_path=str(bad_cov_json)) == 0.0
    assert ubadges.get_test_coverage(cov_json_path=str(bad_cov_json / "missing.json")) == 0.0
    ubadges.update_readme(readme_path=str(tmp_path / "nonexistent_readme.md"))
    orig_readme = pathlib.Path("README.md").read_text(encoding="utf-8")
    try:
        assert ubadges.main([]) == 0
    finally:
        pathlib.Path("README.md").write_text(orig_readme, encoding="utf-8")

    runtime_wheels: tuple[str, ...] = (
        "https://github.com/SamuelMarks/ml-switcheroo-types/releases/download/v0.0.2/ml_switcheroo_types-0.0.2-py3-none-any.whl",
        "https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.12/ml_switcheroo_ir-0.0.12-py3-none-any.whl",
        "https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.7/ml_switcheroo_compiler-0.0.7-py3-none-any.whl",
    )
    snapshots_wheel: str = "https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.11/ml_ecosystem_snapshots-0.0.11-py3-none-any.whl"
    cdd_wheel: str = "https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl"
    griffe_vcs: str = "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest"
    req_runtime_text = _resolve_requirements_chain(pathlib.Path("requirements.txt"))
    for wheel_url in runtime_wheels:
        assert wheel_url in req_runtime_text
    assert "pydantic>=2.0.0" in req_runtime_text
    assert "ml-ecosystem-snapshots" not in req_runtime_text
    assert "cdd @" not in req_runtime_text
    assert "griffe @" not in req_runtime_text
    assert "ml_switcheroo-0.0.6" not in req_runtime_text

    req_test_resolved: str = _resolve_requirements_chain(pathlib.Path("requirements-test.txt"))
    for req_file in ("requirements-test.txt", "requirements-dev.txt"):
        resolved_text = _resolve_requirements_chain(pathlib.Path(req_file))
        for expected_dep in (*runtime_wheels, cdd_wheel, griffe_vcs, snapshots_wheel):
            assert expected_dep in resolved_text
        assert "ml_switcheroo-0.0.6" not in resolved_text

    req_dev_direct = pathlib.Path("requirements-dev.txt").read_text(encoding="utf-8")
    for dev_tool in (
        "mypy",
        "ruff",
        "interrogate",
        "build",
        "hatchling",
        "hatch-requirements-txt",
        "editables",
    ):
        assert dev_tool in req_dev_direct

    pyproject_text = pathlib.Path("pyproject.toml").read_text(encoding="utf-8")
    assert not any(line.strip().startswith("version =") for line in pyproject_text.splitlines())
    assert 'dynamic = ["version", "dependencies", "optional-dependencies"]' in pyproject_text
    assert 'path = "src/zero_mlx/__init__.py"' in pyproject_text
    assert 'artifacts = ["requirements*.txt"]' in pyproject_text
    assert '"hatch-requirements-txt"' in pyproject_text
    assert "requirements-dev.txt" in pyproject_text

    init_text = pathlib.Path("src/zero_mlx/__init__.py").read_text(encoding="utf-8")
    core_init_text = pathlib.Path("src/zero_mlx/core/__init__.py").read_text(encoding="utf-8")
    assert '__version__: str = "0.33.0"' in init_text
    assert "0.33.0" not in core_init_text
    assert "from zero_mlx import __version__" in core_init_text

    workflows = sorted(p.name for p in pathlib.Path(".github/workflows").iterdir() if p.is_file())
    assert workflows == ["ci.yml"]
    ci_text = pathlib.Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "tags: [ 'v*' ]" in ci_text
    assert "requirements-dev.txt" in ci_text
    assert "pip install --no-deps -r /dev/stdin" in ci_text
    assert "pip install --no-build-isolation --no-deps -e ." in ci_text
    _assert_no_build_isolation_uses_no_deps(ci_text)
    _assert_no_deps_snapshots_installs_prereqs(ci_text, req_test_resolved)
    assert "startsWith(github.ref, 'refs/tags/v')" in ci_text
    assert "-py3-none-any.whl" in ci_text
    assert "gh release " in ci_text
    assert "--draft=false" in ci_text

    setup_text = pathlib.Path("setup_dev_env.sh").read_text(encoding="utf-8")
    assert "requirements-dev.txt" in setup_text
    assert "pip install --no-deps -r /dev/stdin" in setup_text
    assert "pip install --no-build-isolation --no-deps -e ." in setup_text
    _assert_no_build_isolation_uses_no_deps(setup_text)
    _assert_no_deps_snapshots_installs_prereqs(setup_text, req_test_resolved)
    assert "ml_switcheroo-0.0.6" not in setup_text

    with pytest.raises(AssertionError):
        _assert_no_build_isolation_uses_no_deps('pip install --no-build-isolation -e ".[dev]"')
    with pytest.raises(AssertionError):
        _assert_no_build_isolation_uses_no_deps(
            'pip install --no-build-isolation --no-deps -e ".[dev]"'
        )
    with pytest.raises(AssertionError):
        _assert_no_build_isolation_uses_no_deps("pip install -r requirements-dev.txt")
    with pytest.raises(AssertionError):
        _assert_no_deps_snapshots_installs_prereqs(
            "pip install -r requirements-dev.txt",
            req_test_resolved,
        )
    with pytest.raises(AssertionError):
        _assert_no_deps_snapshots_installs_prereqs(
            ci_text,
            "pytest\ngriffe @ git+https://github.com/SamuelMarks/griffe.git@rest\n",
        )
    with pytest.raises(AssertionError):
        _assert_no_deps_snapshots_installs_prereqs(
            ci_text,
            f"pytest\ncdd @ {cdd_wheel}\n",
        )
    with pytest.raises(AssertionError):
        _assert_no_deps_snapshots_installs_prereqs(
            "grep -h '^ml-ecosystem-snapshots' requirements-test.txt | pip install --no-deps -r /dev/stdin",
            req_test_resolved,
        )
    with pytest.raises(AssertionError):
        _assert_no_deps_snapshots_installs_prereqs(
            ci_text + '\npip install --no-deps "griffe @ git+https://example.com/griffe.git"\n',
            req_test_resolved,
        )


def test_check_function_coverage_script(tmp_path: pathlib.Path) -> None:
    """Test `scripts/check_function_coverage.py` AST function coverage verification and CLI.

    Args:
        tmp_path: Temporary pytest directory fixture.

    """
    import scripts.check_function_coverage as cfc

    missing_res = cfc.check_function_coverage(
        cov_json_path=tmp_path / "does_not_exist.json",
        target_dirs=(),
    )
    assert len(missing_res) == 1 and "does not exist" in missing_res[0]

    src_dir = tmp_path / "pkg"
    src_dir.mkdir()
    sample_py = src_dir / "sample.py"
    _write_lines(
        sample_py,
        [
            '"""Sample module."""',
            "from typing import Protocol, overload",
            "",
            "@staticmethod",
            "@overload",
            "def ov_fn(x: int) -> int:",
            "    ...",
            "",
            "def ov_fn(x: int) -> int:",
            '    """Overloaded impl."""',
            "    def _nested() -> int:",
            "        return 1",
            "    return x + _nested()",
            "",
            "class Proto(Protocol):",
            "    def stub_doc_only(self) -> int:",
            '        """Doc-only protocol stub."""',
            "    def stub_ellipsis(self) -> int:",
            '        """Doc + ellipsis protocol stub."""',
            "        ...",
            "",
            "def unexecuted_fn() -> int:",
            "    return 42",
        ],
    )
    untracked_py = src_dir / "untracked.py"
    _write_lines(untracked_py, ["def f() -> int:", "    return 1"])

    cov_path = tmp_path / "coverage.json"
    import json

    cov_payload = {
        "files": {
            sample_py.as_posix(): {
                "executed_lines": [11, 12],
                "excluded_lines": [],
            }
        }
    }
    cov_path.write_text(json.dumps(cov_payload), encoding="utf-8")

    violations = cfc.check_function_coverage(
        cov_json_path=cov_path,
        target_dirs=(str(src_dir),),
    )
    assert any("untracked.py:1: File missing from coverage report" in v for v in violations)
    assert any("Function 'unexecuted_fn' was never executed" in v for v in violations)
    assert cfc.main([str(cov_path), str(src_dir)]) == 1

    cov_payload_full = {
        "files": {
            sample_py.as_posix(): {
                "executed_lines": [11, 12, 23],
                "excluded_lines": [],
            }
        }
    }
    cov_path.write_text(json.dumps(cov_payload_full), encoding="utf-8")
    assert cfc.main([str(cov_path), str(sample_py)]) == 0
    assert cfc._parse_coverage_files("[]") == {}
    assert cfc._parse_coverage_files('{"files": []}') == {}
    parsed_edge = cfc._parse_coverage_files(
        '{"files": {"skip": 1, "edge.py": {"executed_lines": 5}}}'
    )
    assert "edge.py" in parsed_edge and parsed_edge["edge.py"].executed_lines == ()

    import sys

    orig_argv = list(sys.argv)
    try:
        sys.argv = ["check_function_coverage.py", str(tmp_path / "none.json")]
        assert cfc.main(None) == 1
    finally:
        sys.argv = orig_argv
