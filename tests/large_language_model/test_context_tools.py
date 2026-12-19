# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import pynguin.configuration as config
from pynguin.large_language_model.tools import NO_CONTEXT, ModuleContextTools


@pytest.fixture
def fake_module(tmp_path, monkeypatch):
    """A module registered in ``sys.modules`` with a source file in the project."""
    source = '''"""Docstring of the fake module."""


CONSTANT = 3


def add(a, b):
    """Add two numbers.

    Args:
        a: The first number.
        b: The second number.
    """
    return a + b


class Calc:
    """A calculator."""

    def mul(self, x, y):
        """Multiply."""
        return x * y
'''
    file = tmp_path / "fakepkg.py"
    file.write_text(source, encoding="utf-8")
    monkeypatch.setattr(config.configuration, "project_path", str(tmp_path))
    # Build the module the way an import would: executed source, real objects with
    # real docstrings.
    module = types.ModuleType("fakepkg")
    module.__file__ = str(file)
    exec(compile(source, str(file), "exec"), module.__dict__)  # noqa: S102
    # The import machinery copies the module docstring to __doc__; exec does not.
    module.__doc__ = ast.get_docstring(ast.parse(source))
    yield module
    sys.modules.pop("fakepkg", None)


@pytest.fixture
def toolkit(fake_module):
    return ModuleContextTools(fake_module)


def test_outline_lists_symbols_with_lines(toolkit):
    out = toolkit.get_module_outline()
    assert "def add(a, b)" in out
    assert "class Calc" in out
    assert "def mul(self, x, y)" in out
    assert "CONSTANT = 3" in out


def test_outline_falls_back_to_api_without_source(toolkit, monkeypatch):
    monkeypatch.setattr(toolkit, "_source_lines", lambda *_: None)
    out = toolkit.get_module_outline()
    # describe_module_api of a synthetic module still mentions the function.
    assert "add" in out or "no public" in out


def test_api_signatures_from_memory(toolkit):
    out = toolkit.get_api_signatures()
    assert "add" in out


def test_docstrings_from_memory(toolkit):
    out = toolkit.get_docstrings(["module", "add", "Calc.mul", "nope"])
    assert "Docstring of the fake module." in out
    assert "Add two numbers." in out
    assert "Multiply." in out
    assert "not found" in out


def test_docstring_does_not_run_module_getattr(toolkit):
    # A module-level __getattr__ must not be executed: vars() is consulted only.
    calls = []

    def spy_getattr(name):
        calls.append(name)
        raise AttributeError(name)

    toolkit._module.__getattr__ = spy_getattr
    out = toolkit.get_docstrings(["ghost"])
    assert calls == []
    assert "not found" in out


def test_read_module_numbered_range(toolkit):
    out = toolkit.read_module(offset=6, limit=9)
    assert "   6 |" in out
    assert "def add(a, b):" in out
    assert "return a + b" in out
    # Lines outside the range are not shown.
    assert "class Calc" not in out


def test_outline_header_shows_size(toolkit, tmp_path):
    out = toolkit.get_module_outline()
    total = len((tmp_path / "fakepkg.py").read_text(encoding="utf-8").splitlines())
    assert f"({total} lines" in out.splitlines()[0]
    assert "read_module" in out


def test_read_module_default_window_and_cap(toolkit, monkeypatch):
    # offset/limit semantics: with no arguments the read starts at line 1 and
    # ends at the cap, and an over-large limit is clamped to the cap.
    monkeypatch.setattr("pynguin.large_language_model.tools.MAX_LINES", 8)
    out = toolkit.read_module()
    assert "   1 |" in out
    assert "def add(a, b):" in out
    assert "class Calc:" not in out  # cut at the cap, not the file's end
    out = toolkit.read_module(offset=7, limit=10_000)
    assert "   7 |" in out
    assert len([line for line in out.splitlines() if "|" in line]) == 8


def test_read_module_offset_without_limit(toolkit):
    total = len(toolkit._source_lines(toolkit._module))
    out = toolkit.read_module(offset=8)
    lines = [line for line in out.splitlines() if "|" in line]
    # From the offset to the file's end (22 lines < the read cap).
    assert len(lines) == total - 7
    assert "   8 |" in out


def test_read_module_offset_past_end(toolkit):
    out = toolkit.read_module(offset=10_000)
    assert "out of range" in out


def test_read_module_grep(toolkit):
    out = toolkit.read_module(grep="mul")
    assert "mul" in out
    assert "add" not in out
    out = toolkit.read_module(grep="nothing-here")
    assert "no line" in out


def test_outline_pages_with_offset(toolkit):
    # The fake module has 4 outline lines; limit shortens the list and points
    # at the rest, offset pages to it (same contract as read_module).
    first = toolkit.get_module_outline(limit=2)
    assert "definitions 1-2 of 4" in first
    assert "2 more definitions: call again with offset=2" in first
    rest = toolkit.get_module_outline(offset=2)
    assert "definitions 3-4 of 4" in rest
    assert "end of the outline" in rest
    assert "no definition beyond position 10" in toolkit.get_module_outline(offset=10)


def test_api_signatures_pages_by_entry(toolkit):
    # The fake module exposes add and Calc: limit=1 lists one entry and points
    # at the rest; the offset pages to it.
    first = toolkit.get_api_signatures(limit=1)
    assert "entries 1-1 of 2" in first
    assert "1 more entries: call again with offset=1" in first
    rest = toolkit.get_api_signatures(offset=1)
    assert "entries 2-2 of 2" in rest
    assert "beyond position" in toolkit.get_api_signatures(offset=10)


def test_docstrings_page_with_offset_and_limit(toolkit):
    asked = ["add", "Calc.mul", "module"]
    first = toolkit.get_docstrings(asked, limit=1)
    assert "Add two numbers." in first
    assert "more symbols omitted: call again with offset=1" in first
    assert "Multiply." not in first
    rest = toolkit.get_docstrings(asked, offset=1)
    assert "Multiply." in rest
    assert "Docstring of the fake module." in rest


def test_docstrings_truncate_a_long_doc(toolkit, monkeypatch):
    monkeypatch.setattr("pynguin.large_language_model.tools.MAX_DOCSTRING_CHARS", 10)
    out = toolkit.get_docstrings(["add"])
    assert "Add two nu" in out
    assert "docstring truncated" in out


def test_unknown_module_is_rejected(toolkit):
    assert toolkit.read_module(module="os") == NO_CONTEXT
    assert toolkit.get_module_outline(module="os.path..x") == NO_CONTEXT


def test_stdlib_not_project_readable(toolkit):
    # A module outside the project path is not inspectable.
    sys.modules["foreign"] = types.ModuleType("foreign", doc="foreign")
    sys.modules["foreign"].__file__ = "/elsewhere/foreign.py"
    try:
        assert toolkit.get_module_outline(module="foreign") == NO_CONTEXT
    finally:
        sys.modules.pop("foreign", None)


def test_no_module_under_test_means_no_context():
    toolkit = ModuleContextTools(None)
    assert not toolkit.available
    assert toolkit.get_module_outline() == NO_CONTEXT
    assert toolkit.get_api_signatures() == NO_CONTEXT
    assert toolkit.get_docstrings(["module"]) == NO_CONTEXT
    assert toolkit.read_module() == NO_CONTEXT


def test_source_file_read_once_and_cached(toolkit, monkeypatch):
    toolkit.read_module(offset=1, limit=3)
    assert len(toolkit._sources) == 1

    # Once cached, the file is never touched again: break reading and it still works.
    def broken(*_args, **_kwargs):
        raise AssertionError("the source file must only be read once")

    monkeypatch.setattr("pathlib.Path.read_text", broken)
    out = toolkit.read_module(offset=4, limit=3)
    assert "|" in out


def test_dispatch_only_reaches_known_tools(toolkit):
    out = toolkit.call("get_module_outline", {})
    assert "def add" in out
    assert "unknown tool" in toolkit.call("read_something", {})
    assert "unknown tool" in toolkit.call("nope", {})
    assert "error" in toolkit.call("get_module_outline", "not-a-dict")
    assert toolkit.calls == 4


def test_dispatch_reports_errors_to_model(toolkit):
    out = toolkit.call("read_module", {"offset": "abc"})
    assert "must be integers" in out


def test_schemas_offer_all_tools():
    toolkit = ModuleContextTools(MagicMock())
    names = {schema["function"]["name"] for schema in toolkit.schemas()}
    assert names == {
        "get_module_outline",
        "get_api_signatures",
        "get_docstrings",
        "read_module",
        "get_coverage_overview",
        "get_function_coverage",
        "find_symbol",
    }


def test_for_module_under_test_uses_sys_modules(fake_module, monkeypatch):
    monkeypatch.setattr(config.configuration, "module_name", "fakepkg")
    assert not ModuleContextTools.for_module_under_test().available
    sys.modules["fakepkg"] = fake_module
    try:
        assert ModuleContextTools.for_module_under_test().available
    finally:
        sys.modules.pop("fakepkg", None)


def test_real_imported_module(tmp_path, monkeypatch):
    """Tools work on a module Pynguin actually imported."""
    file = tmp_path / "realsample.py"
    file.write_text("def f(x: int) -> int:\n    return x\n", encoding="utf-8")
    monkeypatch.setattr(config.configuration, "project_path", str(tmp_path))
    spec = importlib.util.spec_from_file_location("realsample", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["realsample"] = module
    try:
        toolkit = ModuleContextTools(module)
        assert "def f(x: int) -> int" in toolkit.get_module_outline()
        assert "f" in toolkit.get_api_signatures()
        assert "def f" in toolkit.read_module()
    finally:
        sys.modules.pop("realsample", None)


# ---------------------------------------------------------------------------
# The coverage tools (COVERAGE): answers from the search's latest snapshot
# ---------------------------------------------------------------------------


@pytest.fixture
def coverage_snapshot(fake_module):
    """A recorded report over the fake module: add() covered, Calc.mul() not."""
    from pynguin.utils.report import (  # noqa: PLC0415
        CoverageEntry,
        CoverageReport,
        LineAnnotation,
        record_coverage_report,
    )

    lines = Path(fake_module.__file__).read_text(encoding="utf-8").splitlines()
    # fake module source: def add at 7, return at 14; class Calc at 17, def mul at 20,
    # return at 22.  add() is fully covered, mul() not at all.
    annotations = []
    for idx in range(1, len(lines) + 1):
        existing = 1 if idx in {7, 14, 17, 20, 22} else 0
        covered = 1 if idx in {7, 14} else 0
        annotations.append(
            LineAnnotation(
                idx,
                CoverageEntry(covered, existing),
                CoverageEntry(),
                CoverageEntry(),
                CoverageEntry(covered, existing),
            )
        )
    report = CoverageReport(
        module=fake_module.__name__,
        source=lines,
        branches=CoverageEntry(),
        branchless_code_objects=CoverageEntry(),
        lines=CoverageEntry(2, 4),
        line_annotations=annotations,
    )
    record_coverage_report(report)
    return report


def test_coverage_overview_without_snapshot(toolkit, monkeypatch):
    monkeypatch.setattr("pynguin.utils.report._LATEST_REPORT", None)
    assert toolkit.get_coverage_overview().startswith("No test has run yet")


def test_coverage_overview_lists_least_covered_first(toolkit, coverage_snapshot):  # noqa: ARG001
    out = toolkit.get_coverage_overview()
    assert "add" in out
    assert "Calc.mul" in out
    assert out.index("Calc.mul") < out.index("add")  # the uncovered callable comes first
    assert "2/2 statements" in out
    assert "0/2 statements" in out


def test_coverage_overview_carries_diagnosis_hints(toolkit, coverage_snapshot):  # noqa: ARG001
    # The same hints the LLM arm's iteration prompt shows: a never-reached
    # callable gets the setup hint, a fully covered one gets none.
    out = toolkit.get_coverage_overview()
    assert "never reached; the setup likely fails" in out
    assert out.count("Hint:") == 1  # only Calc.mul, not add


def test_coverage_overview_hints_missing_branch_outcomes(toolkit, fake_module):
    from pynguin.utils.report import (  # noqa: PLC0415
        CoverageEntry,
        CoverageReport,
        LineAnnotation,
        record_coverage_report,
    )

    lines = Path(fake_module.__file__).read_text(encoding="utf-8").splitlines()
    annotations = []
    for idx in range(1, len(lines) + 1):
        existing = 1 if idx in {7, 14, 17, 20, 22} else 0
        # add() covered; in Calc.mul, line 20 has 1 of 2 branch outcomes taken.
        branches = CoverageEntry(1, 2) if idx == 20 else CoverageEntry()
        covered = 1 if idx in {7, 14, 20} else 0
        annotations.append(
            LineAnnotation(
                idx,
                CoverageEntry(covered, existing),
                branches,
                CoverageEntry(),
                CoverageEntry(covered, existing),
            )
        )
    record_coverage_report(
        CoverageReport(
            module=fake_module.__name__,
            source=lines,
            branches=CoverageEntry(1, 2),
            branchless_code_objects=CoverageEntry(),
            lines=CoverageEntry(3, 4),
            line_annotations=annotations,
        )
    )
    out = toolkit.get_coverage_overview()
    assert "partially covered: line 20 took 1/2 outcomes" in out
    assert "find the input that takes the missing outcome" in out


def test_function_coverage_carries_the_hint(toolkit, coverage_snapshot):  # noqa: ARG001
    out = toolkit.get_function_coverage("Calc.mul")
    assert "Hint: never reached" in out
    assert "Hint" not in toolkit.get_function_coverage("add")


def test_coverage_overview_pages_with_offset(toolkit, coverage_snapshot):  # noqa: ARG001
    # The fake module has 2 callables, so its listing is complete...
    first = toolkit.get_coverage_overview()
    assert "Callables 1-2 of 2" in first
    assert "end of the list" in first
    # ...and paging past it says so instead of inventing entries.
    assert "no callable beyond position" in toolkit.get_coverage_overview(offset=5)
    # A limit shortens the listing and points at the rest.
    one = toolkit.get_coverage_overview(limit=1)
    assert "Callables 1-1 of 2" in one
    assert "offset=1" in one


def test_find_symbol_locates_callable(toolkit, coverage_snapshot):  # noqa: ARG001
    out = toolkit.find_symbol("mul")
    assert "fakepkg.Calc.mul" in out
    assert "lines 20-22" in out
    assert toolkit.find_symbol("nothere").startswith("find_symbol: no callable")
    assert toolkit.find_symbol("bad name").startswith("find_symbol: invalid")


def test_coverage_overview_lists_only_the_module_under_test(toolkit, coverage_snapshot):
    _ = coverage_snapshot  # the snapshot only: the tool answers from it
    out = toolkit.get_coverage_overview()
    assert "fakepkg" in out
    # The tool takes no module argument: coverage exists for the SUT only.
    assert "unexpected keyword" in toolkit.call("get_coverage_overview", {"module": "x"})


def test_function_coverage_marks_uncovered_lines(toolkit, coverage_snapshot):  # noqa: ARG001
    out = toolkit.get_function_coverage("Calc.mul")
    assert "NOT " in out  # the uncovered return line
    out = toolkit.get_function_coverage("add")
    assert "NOT " not in out


def test_function_coverage_unknown_symbol(toolkit, coverage_snapshot):  # noqa: ARG001
    assert "not found" in toolkit.get_function_coverage("nope")


def test_coverage_tools_dispatch(toolkit, coverage_snapshot):
    _ = coverage_snapshot  # the snapshot only: the tools answer from it
    assert "coverage" in toolkit.call("get_coverage_overview", {}).lower()
    assert "NOT " in toolkit.call("get_function_coverage", {"symbol": "Calc.mul"})
    # All tools are served, no configuration gates them.
    assert "|" in toolkit.call("read_module", {})
