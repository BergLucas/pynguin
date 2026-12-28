# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

import pynguin.large_language_model.tools as tools_module
from pynguin.large_language_model.tools import (
    NO_CONTEXT,
    GetCoverageOverviewTool,
    GetFunctionCoverageTool,
    GetModuleOutlineTool,
    ListModulesTool,
    ReadModuleTool,
)
from pynguin.utils.report import CoverageEntry, CoverageReport, LineAnnotation

ALL_TOOLS = [
    ListModulesTool,
    GetModuleOutlineTool,
    GetCoverageOverviewTool,
    GetFunctionCoverageTool,
    ReadModuleTool,
]

SUT = "tests.fixtures.llm_tools.sample"
HELPER = "tests.fixtures.llm_tools.helper"

OUTLINE_HEADER = (
    f"# outline of {SUT} (29 lines; the line range is the symbol's body, shown by "
    "get_function_coverage or read with read_module)"
)

NEVER_REACHED = (
    "Never reached: the setup likely fails before the call is made. "
    "Construct valid inputs/state and invoke it directly"
)

NO_TESTS = (
    "No test has run yet, so there is no coverage to report. "
    "Get the module outline and write your tests from it."
)


def expected(*lines: str) -> str:
    return "\n".join(lines)


@pytest.fixture
def sample():
    return importlib.import_module(SUT)


@pytest.fixture
def helper():
    return importlib.import_module(HELPER)


@pytest.fixture
def outline(sample):
    return GetModuleOutlineTool(SUT, {SUT: sample})


@pytest.fixture
def reader(sample):
    return ReadModuleTool(SUT, {SUT: sample})


@pytest.fixture
def cover(sample):
    """The two coverage tools over a report the test sets through the holder."""
    state: dict = {"report": None}
    overview = GetCoverageOverviewTool(SUT, sample, lambda: state["report"])
    function = GetFunctionCoverageTool(SUT, sample, lambda: state["report"])

    return overview, function, state


@pytest.fixture
def coverage_snapshot(cover, sample):
    """A recorded report over the sample: add() covered, Calc.mul() not."""
    cover[2]["report"] = report_for(sample, covered={11, 14, 21})

    return cover[2]["report"]


def report_for(sample, covered, branch_line=None):
    """A report over the sample source, with the existing statements at hand."""
    lines = Path(sample.__file__).read_text(encoding="utf-8").splitlines()
    existing = {11, 14, 21, 24, 27, 29}

    annotations = []
    for idx in range(1, len(lines) + 1):
        ex = 1 if idx in existing else 0
        cov = 1 if idx in covered else 0
        branches = CoverageEntry(1, 2) if branch_line == idx else CoverageEntry()
        annotations.append(
            LineAnnotation(
                idx, CoverageEntry(cov, ex), branches, CoverageEntry(), CoverageEntry(cov, ex)
            )
        )

    return CoverageReport(
        module=SUT,
        source=lines,
        branches=CoverageEntry(1, 2) if branch_line else CoverageEntry(),
        branchless_code_objects=CoverageEntry(),
        lines=CoverageEntry(len(covered), len(existing)),
        line_annotations=annotations,
    )


def test_outline_lists_the_sample_symbols(outline):
    assert outline() == expected(
        OUTLINE_HEADER,
        "definitions 1-4 of 4:",
        "11 | CONSTANT = 3",
        "14-21 | def add(a, b)",
        "24-29 | class Calc",
        "27-29 |   def mul(self, x, y)",
        "# end of the list",
    )


def test_outline_needs_the_source(outline, monkeypatch):
    monkeypatch.setattr(tools_module, "_source_lines", lambda _module: None)

    assert outline() == f"get_module_outline: no source file available for {SUT}"


def test_read_module_numbered_range(reader):
    assert reader(offset=6, limit=9) == expected(
        f"# {SUT}, lines 6-14 of 29",
        "   6 | #",
        "   7 | ",
        '   8 | """A sample module for the LLM context tools."""',
        "   9 | ",
        "  10 | ",
        "  11 | CONSTANT = 3",
        "  12 | ",
        "  13 | ",
        "  14 | def add(a, b):",
    )


def test_read_module_default_window_and_cap(reader, monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_LINES", 8)

    assert reader() == expected(
        f"# {SUT}, lines 1-8 of 29",
        "   1 | #  This file is part of Pynguin.",
        "   2 | #",
        "   3 | #  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors",  # noqa: RUF001
        "   4 | #",
        "   5 | #  SPDX-License-Identifier: MIT",
        "   6 | #",
        "   7 | ",
        '   8 | """A sample module for the LLM context tools."""',
    )

    # An over-large limit is clamped to the cap, a read runs to the file's end.
    assert reader(offset=7, limit=10_000) == expected(
        f"# {SUT}, lines 7-14 of 29",
        "   7 | ",
        '   8 | """A sample module for the LLM context tools."""',
        "   9 | ",
        "  10 | ",
        "  11 | CONSTANT = 3",
        "  12 | ",
        "  13 | ",
        "  14 | def add(a, b):",
    )


def test_read_module_offset_past_end(reader):
    assert reader(offset=10_000) == f"(the file has 29 lines: offset={10_000} is out of range)"


def test_read_module_grep(reader):
    assert reader(grep="mul") == expected(
        f"# {SUT}, lines 1-29 of 29",
        "  27 |     def mul(self, x, y):",
        '  28 |         """Multiply."""',
    )

    assert reader(grep="nothing-here") == "(no line between 1 and 29 contains 'nothing-here')"


def test_outline_pages_with_offset(outline):
    assert outline(limit=2) == expected(
        OUTLINE_HEADER,
        "definitions 1-2 of 4:",
        "11 | CONSTANT = 3",
        "14-21 | def add(a, b)",
        "# 2 more definitions: call again with offset=2",
    )

    assert outline(offset=2) == expected(
        OUTLINE_HEADER,
        "definitions 3-4 of 4:",
        "24-29 | class Calc",
        "27-29 |   def mul(self, x, y)",
        "# end of the list",
    )

    assert outline(offset=10) == expected(
        OUTLINE_HEADER,
        "",
        "# no definition beyond position 10 (4 in total)",
    )


def test_the_module_argument_selects_an_analysed_module(sample, helper):
    outline = GetModuleOutlineTool(SUT, {SUT: sample, HELPER: helper})
    reader = ReadModuleTool(SUT, {SUT: sample, HELPER: helper})

    assert outline() == outline(module=SUT)
    assert outline(module=HELPER) == expected(
        f"# outline of {HELPER} (13 lines; the line range is the symbol's body, "
        "shown by get_function_coverage or read with read_module)",
        "definitions 1-1 of 1:",
        "11-13 | def twice(value)",
        "# end of the list",
    )
    assert reader(module=HELPER, offset=8, limit=6) == expected(
        f"# {HELPER}, lines 8-13 of 13",
        '   8 | """A second module the analysis loaded for the module under test."""',
        "   9 | ",
        "  10 | ",
        "  11 | def twice(value):",
        '  12 |     """Double the value."""',
        "  13 |     return value * 2",
    )


def test_module_not_analysed_is_refused(outline, reader):
    assert outline(module="os") == "module 'os' was not loaded when analysing the module under test"
    assert reader(module="os") == "module 'os' was not loaded when analysing the module under test"


def test_no_module_under_test_means_no_context():
    assert ListModulesTool(SUT, {})() == NO_CONTEXT
    assert GetModuleOutlineTool(SUT, {})() == NO_CONTEXT
    assert ReadModuleTool(SUT, {})() == NO_CONTEXT


def test_source_file_read_fails_gracefully(outline, reader, monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError("unreadable")

    monkeypatch.setattr("pathlib.Path.read_text", broken)

    assert reader() == f"read_module: no source file available for {SUT}"
    assert outline() == f"get_module_outline: no source file available for {SUT}"


def test_every_tool_carries_its_schema():
    names = {tool.schema["function"]["name"] for tool in ALL_TOOLS}

    assert names == {
        "list_modules",
        "get_module_outline",
        "read_module",
        "get_coverage_overview",
        "get_function_coverage",
    }


def test_schemas_are_self_describing_and_closed():
    for tool in ALL_TOOLS:
        schema = tool.schema
        function = schema["function"]
        parameters = function["parameters"]

        assert schema["type"] == "function"
        assert function["name"]
        assert function["description"]
        assert parameters["type"] == "object"
        assert parameters["additionalProperties"] is False
        assert set(parameters["required"]) <= set(parameters["properties"])

        for name, prop in parameters["properties"].items():
            assert prop.get("description"), f"{function['name']}.{name} has no description"
            if prop["type"] == "array":
                assert prop["items"].get("additionalProperties") is False


def test_list_modules_lists_the_analysed_names(sample, helper):
    tool = ListModulesTool(SUT, {SUT: sample, HELPER: helper})

    assert tool() == expected(
        f"# modules analysed for `{SUT}`",
        "names 1-2 of 2:",
        f"  {HELPER}",
        f"  {SUT}",
        "# end of the list",
    )


def test_list_modules_grep_filters_names(sample, helper):
    tool = ListModulesTool(SUT, {SUT: sample, HELPER: helper})

    assert tool(grep="helper") == expected(
        f"# modules analysed for `{SUT}`",
        "names 1-1 of 1:",
        f"  {HELPER}",
        "# end of the list",
    )

    assert tool(grep="nothing-here") == "(no analysed module name contains 'nothing-here')"


def test_list_modules_pages_with_offset(sample, helper):
    tool = ListModulesTool(SUT, {SUT: sample, HELPER: helper})

    assert tool(limit=1) == expected(
        f"# modules analysed for `{SUT}`",
        "names 1-1 of 2:",
        f"  {HELPER}",
        "# 1 more names: call again with offset=1",
    )

    assert tool(offset=1) == expected(
        f"# modules analysed for `{SUT}`",
        "names 2-2 of 2:",
        f"  {SUT}",
        "# end of the list",
    )

    assert tool(offset=10) == expected(
        f"# modules analysed for `{SUT}`",
        "# no name beyond position 10 (2 in total)",
    )


def test_coverage_overview_without_snapshot(cover):
    overview, _function, _state = cover

    assert overview() == NO_TESTS


def test_coverage_overview_lists_least_covered_first(cover, coverage_snapshot):  # noqa: ARG001
    overview, _function, _state = cover

    assert overview() == expected(
        f"# coverage of {SUT}: lines 3/6",
        "Callables 1-2 of 2, least covered first (drill into one with "
        "get_function_coverage(symbol=...)):",
        "- Calc.mul (lines 27-29): 0/2 statements (0%)",
        f"  Hint: {NEVER_REACHED}",
        "- add (lines 14-21): 2/2 statements (100%)",
        "# end of the list",
    )


def test_coverage_overview_hints_missing_branch_outcomes(cover, sample):
    overview, _function, state = cover
    state["report"] = report_for(sample, covered={11, 14, 21, 27}, branch_line=27)

    assert overview() == expected(
        f"# coverage of {SUT}: lines 4/6, branches 1/2",
        "Callables 1-2 of 2, least covered first (drill into one with "
        "get_function_coverage(symbol=...)):",
        "- Calc.mul (lines 27-29): 1/2 statements (50%)",
        "  Hint: Partially covered: line 27 took 1/2 outcomes. "
        "Find the input that takes the missing outcome",
        "- add (lines 14-21): 2/2 statements (100%)",
        "# end of the list",
    )


def test_coverage_overview_pages_with_offset(cover, coverage_snapshot):  # noqa: ARG001
    overview, _function, _state = cover

    assert overview(limit=1) == expected(
        f"# coverage of {SUT}: lines 3/6",
        "Callables 1-1 of 2, least covered first (drill into one with "
        "get_function_coverage(symbol=...)):",
        "- Calc.mul (lines 27-29): 0/2 statements (0%)",
        f"  Hint: {NEVER_REACHED}",
        "# 1 more callables, all better covered: call again with offset=1",
    )

    assert overview(offset=5) == expected(
        f"# coverage of {SUT}: lines 3/6",
        "# no callable beyond position 5 (2 in total)",
    )


def test_function_coverage_marks_uncovered_lines(cover, coverage_snapshot):  # noqa: ARG001
    _overview, function, _state = cover

    assert function(symbol="Calc.mul") == expected(
        "# Calc.mul, lines 27-29 ('-' = never executed, '+' = executed)",
        f"# Hint: {NEVER_REACHED}",
        "  27 |-     def mul(self, x, y):",
        "  29 |-         return x * y",
    )

    assert function(symbol="add") == expected(
        "# add, lines 14-21 ('-' = never executed, '+' = executed)",
        "  14 |+ def add(a, b):",
        "  21 |+     return a + b",
    )


def test_function_coverage_unknown_symbol(cover, coverage_snapshot):  # noqa: ARG001
    _overview, function, _state = cover

    assert function(symbol="nope") == (
        "get_function_coverage: 'nope' not found in the module under test"
    )


def test_function_coverage_needs_a_symbol(cover, coverage_snapshot):  # noqa: ARG001
    _overview, function, _state = cover

    assert function(symbol="not a.name!") == "get_function_coverage: invalid symbol name"


def test_function_coverage_without_snapshot(cover):
    _overview, function, _state = cover

    assert function(symbol="add") == f"get_function_coverage: {NO_TESTS}"
