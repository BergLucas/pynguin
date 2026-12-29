# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
# The expected tool outputs are flush-left triple-quoted literals, the rules below flag that formatting.
# ruff: noqa: E501, W291

from __future__ import annotations

import importlib
import time
from pathlib import Path

import pytest

import pynguin.configuration as config
import pynguin.large_language_model.tools as tools_module
from pynguin.large_language_model.tools import (
    NO_CONTEXT,
    BudgetLeftTool,
    EditTool,
    GetCoverageOverviewTool,
    GetFunctionCoverageTool,
    GetModuleOutlineTool,
    ListModulesTool,
    ReadModuleTool,
    ReadSuiteTool,
    ReplaceTestTool,
    RunPythonTool,
    SubmitSuiteTool,
    UseBackupTool,
    WriteSuiteTool,
)
from pynguin.utils.report import CoverageEntry, CoverageReport, LineAnnotation

ALL_TOOLS = [
    ListModulesTool,
    GetModuleOutlineTool,
    GetCoverageOverviewTool,
    GetFunctionCoverageTool,
    ReadModuleTool,
    SubmitSuiteTool,
    WriteSuiteTool,
    UseBackupTool,
    ReadSuiteTool,
    ReplaceTestTool,
    EditTool,
    RunPythonTool,
    BudgetLeftTool,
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

WRITE_STORED = (
    "write_suite: your suite source now holds 1 test functions. Call submit_suite to run them."
)

NO_BLOCK = (
    "write_suite: nothing to commit: your message held no ```python block. Put the "
    "FULL suite source (imports and every test_ function) in one ```python block at "
    "the END of THIS message and call write_suite again. A message that only "
    "announces the tests commits nothing."
)

ESCAPE = (
    " You have now tried this twice without writing the block. Do it differently: "
    "add the tests one function at a time with replace_test(name=..., code=...), "
    "which takes the function source as an argument, no code block needed, then "
    "call submit_suite."
)

NEVER_SUBMITTED = (
    "You have not submitted any test yet, so nothing was ever run or measured: that "
    "answer ends a run with no evidence it could have gone further. Write one test "
    "with replace_test(name, code) and run it with submit_suite now."
)

BANKED = (
    " You have a banked half-suite from a cut-off answer: call use_backup"
    " instead of writing it again."
)

NUDGE = (
    "\nNext concrete step: call submit_suite now to run these 3 unrun edits. Their "
    "failures and coverage are what your next edits should be based on."
)

SUITE_EMPTY = (
    "read_suite: your suite is empty. Write the first test with replace_test(name, "
    "code) then submit_suite to run it."
)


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
def conversation():
    """A conversation state with no configured time limit."""
    return tools_module.Conversation()


@pytest.fixture
def cover(sample, conversation):
    """The two coverage tools answering from one conversation."""
    overview = GetCoverageOverviewTool(SUT, sample, conversation)
    function = GetFunctionCoverageTool(SUT, sample, conversation)

    return overview, function, conversation


@pytest.fixture
def coverage_snapshot(cover, sample):
    """A recorded report over the sample: add() covered, Calc.mul() not."""
    cover[2].coverage = report_for(sample, covered={11, 14, 21})

    return cover[2].coverage


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    """A folder to submit into, standing in for the scored output path."""
    monkeypatch.setattr(config.configuration.test_case_output, "output_path", str(tmp_path))
    monkeypatch.setattr(config.configuration, "module_name", "foo")

    return tmp_path


@pytest.fixture
def fake_pytest(monkeypatch):
    """Stands in for the pytest subprocess, answering with an installed outcome.

    Returns:
        The list of suite sources the fake ran, and the holder of the outcome
        dict the fake reports.
    """
    calls: list[str] = []
    outcome: dict = {"run": {"exit": 1, "percent": 42.0, "outcomes": {}, "output": ""}}

    def fake(conversation, *_):
        calls.append(conversation.suite_source)

        return outcome["run"]

    monkeypatch.setattr(tools_module, "_exec_pytest", fake)

    return calls, outcome


def test_outline_lists_the_sample_symbols(outline):
    expected = f"""{OUTLINE_HEADER}
definitions 1-4 of 4:
11 | CONSTANT = 3
14-21 | def add(a, b)
24-29 | class Calc
27-29 |   def mul(self, x, y)
# end of the list"""

    assert outline() == expected


def test_outline_needs_the_source(outline, monkeypatch):
    monkeypatch.setattr(tools_module, "_source_lines", lambda _module: None)

    assert outline() == f"get_module_outline: no source file available for {SUT}"


def test_read_module_numbered_range(reader):
    expected = f"""# {SUT}, lines 6-14 of 29
   6 | #
   7 | 
   8 | \"\"\"A sample module for the LLM context tools.\"\"\"
   9 | 
  10 | 
  11 | CONSTANT = 3
  12 | 
  13 | 
  14 | def add(a, b):"""

    assert reader(offset=6, limit=9) == expected


def test_read_module_default_window_and_cap(reader, monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_LINES", 8)

    expected = f"""# {SUT}, lines 1-8 of 29
   1 | #  This file is part of Pynguin.
   2 | #
   3 | #  SPDX-FileCopyrightText: 2019\u20132026 Pynguin Contributors
   4 | #
   5 | #  SPDX-License-Identifier: MIT
   6 | #
   7 | 
   8 | \"\"\"A sample module for the LLM context tools.\"\"\""""

    assert reader() == expected

    # An over-large limit is clamped to the cap, a read runs to the file's end.
    expected = f"""# {SUT}, lines 7-14 of 29
   7 | 
   8 | \"\"\"A sample module for the LLM context tools.\"\"\"
   9 | 
  10 | 
  11 | CONSTANT = 3
  12 | 
  13 | 
  14 | def add(a, b):"""

    assert reader(offset=7, limit=10_000) == expected


def test_read_module_offset_past_end(reader):
    assert reader(offset=10_000) == f"(the file has 29 lines: offset={10_000} is out of range)"


def test_read_module_grep(reader):
    expected = f"""# {SUT}, lines 1-29 of 29
  27 |     def mul(self, x, y):
  28 |         \"\"\"Multiply.\"\"\""""

    assert reader(grep="mul") == expected

    assert reader(grep="nothing-here") == "(no line between 1 and 29 contains 'nothing-here')"


def test_outline_pages_with_offset(outline):
    expected = f"""{OUTLINE_HEADER}
definitions 1-2 of 4:
11 | CONSTANT = 3
14-21 | def add(a, b)
# 2 more definitions: call again with offset=2"""

    assert outline(limit=2) == expected

    expected = f"""{OUTLINE_HEADER}
definitions 3-4 of 4:
24-29 | class Calc
27-29 |   def mul(self, x, y)
# end of the list"""

    assert outline(offset=2) == expected

    expected = f"""{OUTLINE_HEADER}

# no definition beyond position 10 (4 in total)"""

    assert outline(offset=10) == expected


def test_the_module_argument_selects_an_analysed_module(sample, helper):
    outline = GetModuleOutlineTool(SUT, {SUT: sample, HELPER: helper})
    reader = ReadModuleTool(SUT, {SUT: sample, HELPER: helper})

    assert outline() == outline(module=SUT)
    expected = f"""# outline of {HELPER} (13 lines; the line range is the symbol's body, shown by get_function_coverage or read with read_module)
definitions 1-1 of 1:
11-13 | def twice(value)
# end of the list"""

    assert outline(module=HELPER) == expected
    expected = f"""# {HELPER}, lines 8-13 of 13
   8 | \"\"\"A second module the analysis loaded for the module under test.\"\"\"
   9 | 
  10 | 
  11 | def twice(value):
  12 |     \"\"\"Double the value.\"\"\"
  13 |     return value * 2"""

    assert reader(module=HELPER, offset=8, limit=6) == expected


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
        "submit_suite",
        "write_suite",
        "use_backup",
        "read_suite",
        "replace_test",
        "edit",
        "run_python",
        "budget_left",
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

    expected = f"""# modules analysed for `{SUT}`
names 1-2 of 2:
  {HELPER}
  {SUT}
# end of the list"""

    assert tool() == expected


def test_list_modules_grep_filters_names(sample, helper):
    tool = ListModulesTool(SUT, {SUT: sample, HELPER: helper})

    expected = f"""# modules analysed for `{SUT}`
names 1-1 of 1:
  {HELPER}
# end of the list"""

    assert tool(grep="helper") == expected

    assert tool(grep="nothing-here") == "(no analysed module name contains 'nothing-here')"


def test_list_modules_pages_with_offset(sample, helper):
    tool = ListModulesTool(SUT, {SUT: sample, HELPER: helper})

    expected = f"""# modules analysed for `{SUT}`
names 1-1 of 2:
  {HELPER}
# 1 more names: call again with offset=1"""

    assert tool(limit=1) == expected

    expected = f"""# modules analysed for `{SUT}`
names 2-2 of 2:
  {SUT}
# end of the list"""

    assert tool(offset=1) == expected

    expected = f"""# modules analysed for `{SUT}`
# no name beyond position 10 (2 in total)"""

    assert tool(offset=10) == expected


def test_coverage_overview_without_snapshot(cover):
    overview, _, _ = cover

    assert overview() == NO_TESTS


def test_coverage_overview_lists_least_covered_first(cover, coverage_snapshot):  # noqa: ARG001
    overview, _, _ = cover

    expected = f"""# coverage of {SUT}: lines 3/6
Callables 1-2 of 2, least covered first (drill into one with get_function_coverage(symbol=...)):
- Calc.mul (lines 27-29): 0/2 statements (0%)
  Hint: {NEVER_REACHED}
- add (lines 14-21): 2/2 statements (100%)
# end of the list"""

    assert overview() == expected


def test_coverage_overview_hints_missing_branch_outcomes(cover, sample):
    overview, _, conversation = cover
    conversation.coverage = report_for(sample, covered={11, 14, 21, 27}, branch_line=27)

    expected = f"""# coverage of {SUT}: lines 4/6, branches 1/2
Callables 1-2 of 2, least covered first (drill into one with get_function_coverage(symbol=...)):
- Calc.mul (lines 27-29): 1/2 statements (50%)
  Hint: Partially covered: line 27 took 1/2 outcomes. Find the input that takes the missing outcome
- add (lines 14-21): 2/2 statements (100%)
# end of the list"""

    assert overview() == expected


def test_coverage_overview_pages_with_offset(cover, coverage_snapshot):  # noqa: ARG001
    overview, _, _ = cover

    expected = f"""# coverage of {SUT}: lines 3/6
Callables 1-1 of 2, least covered first (drill into one with get_function_coverage(symbol=...)):
- Calc.mul (lines 27-29): 0/2 statements (0%)
  Hint: {NEVER_REACHED}
# 1 more callables, all better covered: call again with offset=1"""

    assert overview(limit=1) == expected

    expected = f"""# coverage of {SUT}: lines 3/6
# no callable beyond position 5 (2 in total)"""

    assert overview(offset=5) == expected


def test_function_coverage_marks_uncovered_lines(cover, coverage_snapshot):  # noqa: ARG001
    _, function, _ = cover

    expected = f"""# Calc.mul, lines 27-29 ('-' = never executed, '+' = executed)
# Hint: {NEVER_REACHED}
  27 |-     def mul(self, x, y):
  29 |-         return x * y"""

    assert function(symbol="Calc.mul") == expected

    expected = """# add, lines 14-21 ('-' = never executed, '+' = executed)
  14 |+ def add(a, b):
  21 |+     return a + b"""

    assert function(symbol="add") == expected


def test_function_coverage_unknown_symbol(cover, coverage_snapshot):  # noqa: ARG001
    _, function, _ = cover

    assert function(symbol="nope") == (
        "get_function_coverage: 'nope' not found in the module under test"
    )


def test_function_coverage_needs_a_symbol(cover, coverage_snapshot):  # noqa: ARG001
    _, function, _ = cover

    assert function(symbol="not a.name!") == "get_function_coverage: invalid symbol name"


def test_function_coverage_without_snapshot(cover):
    _, function, _ = cover

    assert function(symbol="add") == f"get_function_coverage: {NO_TESTS}"


def test_write_suite_commits_the_answer_block(conversation):
    conversation.suite_source = "def test_old():\n    pass\n"
    conversation.last_answer = "Here is the suite:\n```python\ndef test_a():\n    assert 1\n```"

    assert WriteSuiteTool(conversation)() == WRITE_STORED
    assert conversation.suite_source == "def test_a():\n    assert 1\n"


def test_write_suite_without_a_block_is_refused(conversation):
    conversation.suite_source = "def test_a():\n    pass\n"
    conversation.last_answer = "I will write the tests now."
    write = WriteSuiteTool(conversation)

    assert write() == NO_BLOCK
    assert conversation.suite_source == "def test_a():\n    pass\n"
    conversation.last_answer = "still nothing"
    assert write() == NO_BLOCK + ESCAPE
    conversation.last_answer = "```python\ndef test_b():\n    pass\n```"
    assert write() == WRITE_STORED
    conversation.last_answer = "nothing again"
    assert write() == NO_BLOCK


def test_write_suite_with_run_returns_the_submit_report(conversation, fake_pytest, run_dir):  # noqa: ARG001
    calls, outcome = fake_pytest
    outcome["run"] = {
        "exit": 0,
        "percent": 42.0,
        "outcomes": {"test_a": "PASSED"},
        "output": "",
    }
    conversation.last_answer = "```python\ndef test_a():\n    pass\n```"

    report = WriteSuiteTool(conversation)(run=True)

    expected = """pytest ran your suite: 1 test functions, 1 passed, 0 failed (exit 0). Module coverage 42%.
Per test:
PASSED test_a"""

    assert report == expected
    assert conversation.pytest_runs == 1
    assert calls == ["def test_a():\n    pass\n"]


def test_read_suite_shows_numbered_source(conversation):
    conversation.suite_source = "def test_a():\n    pass\n"

    expected = """Your suite (2 lines, tests: test_a):
   1 | def test_a():
   2 |     pass"""

    assert ReadSuiteTool(conversation)() == expected


def test_read_suite_pages_with_offset(conversation):
    conversation.suite_source = "\n".join(f"# line {i}" for i in range(1, 11))
    conversation.suite_source += "\n\ndef test_a():\n    pass\n"

    expected = """Your suite (13 lines, tests: test_a):
   2 | # line 2
   3 | # line 3
   4 | # line 4
[9 more lines: read_suite(offset=5)]"""

    assert ReadSuiteTool(conversation)(offset=2, limit=3) == expected


def test_read_suite_of_an_empty_suite(conversation):
    assert ReadSuiteTool(conversation)() == SUITE_EMPTY


def test_replace_test_replaces_one_function(conversation):
    conversation.suite_source = "def test_a():\n    pass\n\ndef test_b():\n    pass\n"
    replace = ReplaceTestTool(conversation)

    assert replace(name="test_b", code="def test_b():\n    assert 1 == 1\n") == (
        "replace_test: replaced test_b, your suite has 2 test functions. Call "
        "submit_suite to run them."
    )
    assert conversation.suite_source == (
        "def test_a():\n    pass\n\ndef test_b():\n    assert 1 == 1\n"
    )


def test_replace_test_appends_a_new_function(conversation):
    conversation.suite_source = "def test_a():\n    pass\n"

    assert ReplaceTestTool(conversation)(
        name="test_new",
        code="def test_new():\n    assert 2\n",
    ) == (
        "replace_test: added test_new, your suite has 2 test functions. Call "
        "submit_suite to run them."
    )
    assert conversation.suite_source == "def test_a():\n    pass\n\ndef test_new():\n    assert 2\n"


def test_replace_test_deletes_a_function(conversation):
    conversation.suite_source = "def test_a():\n    pass\n\ndef test_b():\n    pass\n"
    replace = ReplaceTestTool(conversation)

    assert replace(name="test_a", delete=True) == (
        "replace_test: deleted test_a. Call submit_suite to re-measure."
    )
    assert replace(name="test_a", delete=True) == (
        "replace_test: no function test_a in your suite to delete."
    )
    assert conversation.suite_source == "\ndef test_b():\n    pass\n"


def test_replace_test_refuses_code_that_is_not_the_function(conversation):
    conversation.suite_source = "def test_a():\n    pass\n"
    replace = ReplaceTestTool(conversation)

    assert replace(name="test_a", code="") == (
        "replace_test: `code` must hold the full function, starting with `def test_a():`."
    )
    assert replace(name="test_a", code="not code !!!") == (
        "replace_test: the replacement for test_a must be the full function "
        "`def test_a():...` and parse as Python. Nothing was changed."
    )
    assert replace(name="test_a", code="def other():\n    pass\n") == (
        "replace_test: the replacement for test_a must be the full function "
        "`def test_a():...` and parse as Python. Nothing was changed."
    )
    assert replace(name="test_new", code="def other():\n    pass\n") == (
        "replace_test: `code` must be the new function itself, starting with "
        "`def test_new():`. Nothing was changed."
    )
    assert replace() == "replace_test: pass the `name` of the test function."
    assert conversation.suite_source == "def test_a():\n    pass\n"


def test_edit_applies_steps_in_order(conversation):
    conversation.suite_source = "def test_a():\n    assert 1 == 1\n"
    steps = [
        {"find": "assert 1 == 1", "replace": "assert 1 + 1 == 2"},
        {"find": "assert 1 + 1 == 2", "replace": "assert 2 == 2"},
    ]

    assert EditTool(conversation)(edits=steps) == (
        "edit: applied 2 edits. Call submit_suite to run the suite again."
    )
    assert conversation.suite_source == "def test_a():\n    assert 2 == 2\n"


def test_edit_is_atomic_when_a_step_fails(conversation):
    conversation.suite_source = "import numpy as np\n\ndef test_a():\n    pass\n"
    steps = [
        {"find": "import numpy as np", "replace": "import math"},
        {"find": "not there", "replace": "x"},
    ]

    assert EditTool(conversation)(edits=steps) == (
        "edit: step 2, the `find` text is not in your suite (it must match"
        " exactly, including indentation). read_suite shows the current source."
        " Nothing was changed."
    )
    assert conversation.suite_source == "import numpy as np\n\ndef test_a():\n    pass\n"


def test_edit_refuses_an_ambiguous_or_missing_find(conversation):
    conversation.suite_source = "def test_a():\n    pass\n\ndef test_b():\n    pass\n"
    edit = EditTool(conversation)

    assert edit(edits=[{"find": "pass", "replace": "x"}]) == (
        "edit: step 1, the `find` text occurs 2 times. Add surrounding lines so "
        "it matches exactly one place, or set replace_all. Nothing was changed."
    )
    assert edit(edits=[{"find": "zzz", "replace": "x"}]) == (
        "edit: step 1, the `find` text is not in your suite (it must match exactly,"
        " including indentation). read_suite shows the current source. Nothing was"
        " changed."
    )
    assert edit() == "edit: pass `edits`, a list of find/replace steps."


def test_edit_takes_a_single_step_object(conversation):
    conversation.suite_source = "import numpy as np\n"

    assert EditTool(conversation)(edits=[{"find": "import numpy", "replace": "import math"}]) == (
        "edit: applied 1 edit. Call submit_suite to run the suite again."
    )
    assert conversation.suite_source == "import math as np\n"


def test_the_edit_tools_nudge_after_three_unrun_edits(conversation):
    replace = ReplaceTestTool(conversation)
    plain = (
        "replace_test: added {}, your suite has {} test functions. Call submit_suite to run them."
    )

    for i in range(tools_module._UNRUN_EDIT_NUDGE - 1):
        code = f"def test_{i}():\n    pass\n"

        assert replace(name=f"test_{i}", code=code) == plain.format(f"test_{i}", i + 1)

    code = "def test_2():\n    pass\n"

    assert replace(name="test_2", code=code) == plain.format("test_2", 3) + NUDGE


def test_the_backup_is_banked_from_a_cut_off_block(conversation):
    assert not conversation.bank_backup("thinking about the module...")
    assert not conversation.backup
    assert conversation.bank_backup("```python\ndef test_a():\n    ass")
    assert conversation.backup == "def test_a():\n    ass"


def test_use_backup_appends_the_banked_text(conversation):
    use = UseBackupTool(conversation)

    assert use() == (
        "use_backup: nothing is banked. The backup holds the suite text of an "
        "answer cut off at the output limit. Keep writing instead."
    )
    conversation.bank_backup("```python\ndef test_b():\n    ass")
    conversation.suite_source = "def test_a():\n    pass\n"

    assert use() == (
        "use_backup: the banked text is appended to your suite (2 test functions). "
        "Fix its cut-off end with edit then call submit_suite to run it."
    )
    assert conversation.suite_source == "def test_a():\n    pass\n\ndef test_b():\n    ass\n"


def test_use_backup_overwrites_the_suite(conversation):
    conversation.bank_backup("```python\ndef test_b():\n    ass")

    assert UseBackupTool(conversation)(mode="overwrite") == (
        "use_backup: your suite source is now the banked text (2 lines, 1 test "
        "functions). Fix its cut-off end with edit then call submit_suite to "
        "run it."
    )
    assert conversation.suite_source == "def test_b():\n    ass"


def test_pytest_outcomes_parses_the_short_summary():
    output = """collected 3 items

tests/test_mod.py .F.

========= short test summary info =========
PASSED tests/test_mod.py::test_a
FAILED tests/test_mod.py::test_b - assert 1 == 2
PASSED tests/test_mod.py::test_c
1 failed, 2 passed in 0.42s"""

    assert tools_module._pytest_outcomes(output) == {
        "test_a": "PASSED",
        "test_b": "FAILED",
        "test_c": "PASSED",
    }
    assert tools_module._pytest_outcomes("PASSED x.py::test_a\nFAILED x.py::test_a\n") == {
        "test_a": "FAILED"
    }


def test_branch_totals_count_the_outcomes_of_the_starting_line():
    entry = {
        "executed_branches": [[2, 3], [2, 4]],
        "missing_branches": [[2, 5]],
    }

    assert tools_module._branch_totals(entry) == {2: [2, 3]}
    assert tools_module._branch_totals({}) == {}


def test_final_block_is_the_suite_only_at_the_answer_end():
    closed = "here:\n```python\ndef test_a():\n    assert 1\n```"

    assert tools_module._final_block(closed) == "def test_a():\n    assert 1\n"
    assert tools_module._final_block("```python\nx\n```\nnot this") is None

    open_block = "```python\ndef test_a():\n    ass"

    assert tools_module._final_block(open_block) == "def test_a():\n    ass"
    assert tools_module._final_block("prose only") is None


def test_test_function_names_lists_module_level_tests():
    source = "def test_a():\n    pass\n\nclass T:\n    def test_b(self): ...\n\ndef helper(): ..."

    assert tools_module._test_function_names(source) == ["test_a"]
    assert tools_module._test_function_names("not python (") == []


def test_submit_run_writes_the_suite_and_reports(conversation, fake_pytest, run_dir):
    calls, outcome = fake_pytest
    outcome["run"] = {
        "exit": 1,
        "percent": 42.0,
        "outcomes": {"test_a": "PASSED", "test_b": "FAILED"},
        "output": "FAILED tests/.../test_b - assert 1 == 2",
    }
    conversation.suite_source = "def test_a():\n    pass\n\ndef test_b():\n    assert 1 == 2\n"

    expected = """pytest ran your suite: 2 test functions, 1 passed, 1 failed (exit 1). Module coverage 42%.
Per test:
PASSED test_a
FAILED test_b
Failures (fix each with replace_test(name, code)):
FAILED tests/.../test_b - assert 1 == 2"""

    assert SubmitSuiteTool(conversation)() == expected
    assert (run_dir / "test_foo.py").is_file()
    assert conversation.pytest_runs == 1
    assert calls == ["def test_a():\n    pass\n\ndef test_b():\n    assert 1 == 2\n"]


def test_submit_of_an_empty_suite_is_refused(conversation):
    assert SubmitSuiteTool(conversation)() == (
        "submit_suite: your suite is empty. Write it with write_suite first."
    )


def test_resubmitting_an_unchanged_suite_does_not_rerun_pytest(conversation, fake_pytest, run_dir):  # noqa: ARG001
    calls, outcome = fake_pytest
    outcome["run"] = {
        "exit": 1,
        "percent": 42.0,
        "outcomes": {"test_a": "PASSED"},
        "output": "",
    }
    conversation.suite_source = "def test_a():\n    pass\n"
    submit = SubmitSuiteTool(conversation)

    assert "coverage 42%" in submit()
    assert submit() == (
        "submit_suite: your suite is UNCHANGED since your last run, so nothing"
        " re-ran: it still passes/fails exactly as reported: coverage 42%. Change"
        " it first: fix a failed test with replace_test(name, code), or add a test"
        " for a callable get_coverage_overview still lists as uncovered, then"
        " submit again."
    )
    assert len(calls) == 1

    conversation.suite_source = "def test_a():\n    pass\n\ndef test_b():\n    pass\n"
    submit()
    assert len(calls) == 2


def test_a_repeated_failure_tail_is_not_shown_twice(conversation, fake_pytest, run_dir):  # noqa: ARG001
    _, outcome = fake_pytest
    outcome["run"] = {
        "exit": 1,
        "percent": 10.0,
        "outcomes": {"test_a": "FAILED"},
        "output": "FAILED test_a - assert 1 == 2",
    }
    conversation.suite_source = "def test_a():\n    assert 1 == 2\n"
    submit = SubmitSuiteTool(conversation)

    expected = """pytest ran your suite: 1 test functions, 0 passed, 1 failed (exit 1). Module coverage 10%.
Per test:
FAILED test_a
Failures (fix each with replace_test(name, code)):
FAILED test_a - assert 1 == 2"""

    assert submit() == expected
    conversation.suite_source = "def test_a():\n    assert 1 == 3\n"

    expected = """pytest ran your suite: 1 test functions, 0 passed, 1 failed (exit 1). Module coverage 10%.
Per test:
FAILED test_a
Failures: the same failures as your last run (their tracebacks are in the previous report). Fix the test the traceback names with replace_test(name, code) before submitting again."""

    assert submit() == expected


def test_a_timeout_run_reports_the_split_hint(conversation, fake_pytest, run_dir):  # noqa: ARG001
    _, outcome = fake_pytest
    outcome["run"] = {
        "exit": 124,
        "percent": 0.0,
        "outcomes": {},
        "output": "(the pytest run was killed after 300s)",
    }
    conversation.suite_source = "def test_a():\n    while True:\n        pass\n"

    expected = """pytest ran your suite: 1 test functions, 0 passed, 0 failed (exit 124). Module coverage 0%.
The suite hit the pytest timeout: split or delete the test that hangs (an infinite loop inside the module is worth a test that shows it with a bounded input).
Failures (fix each with replace_test(name, code)):
(the pytest run was killed after 300s)"""

    assert SubmitSuiteTool(conversation)() == expected


def test_a_collection_error_reports_the_recipe(conversation, fake_pytest, run_dir):  # noqa: ARG001
    _, outcome = fake_pytest
    outcome["run"] = {
        "exit": 2,
        "percent": 0.0,
        "outcomes": {},
        "output": (
            "ERROR collecting test_foo.py\nE ModuleNotFoundError: No module named 'matplotlib'"
        ),
    }
    conversation.suite_source = "import matplotlib\n\ndef test_a():\n    pass\n"

    expected = f"""pytest ran your suite: 1 test functions, 0 passed, 0 failed (exit 2). Module coverage 0%.
{tools_module._COLLECTION_ERROR_RECIPE}
Failures (fix each with replace_test(name, code)):
ERROR collecting test_foo.py
E ModuleNotFoundError: No module named 'matplotlib'"""

    assert SubmitSuiteTool(conversation)() == expected


def test_a_suite_without_test_functions_reports_it(conversation, fake_pytest, run_dir):  # noqa: ARG001
    _, outcome = fake_pytest
    outcome["run"] = {"exit": 0, "percent": 5.0, "outcomes": {}, "output": "no tests ran"}
    conversation.suite_source = "x = 1\n"

    expected = """pytest ran your suite: 0 test functions, 0 passed, 0 failed (exit 0). Module coverage 5%.
Your file defines no test_ functions: pytest collected nothing. Define module-level functions named test_<name>."""

    assert SubmitSuiteTool(conversation)() == expected


def test_run_python_reports_what_the_snippet_printed():
    run_python = RunPythonTool()

    expected = """probe exit=0
stdout:
hello"""

    assert run_python(code="print('hello')") == expected
    expected = """probe exit=0
stderr:
boom"""

    assert run_python(code="import sys; sys.stderr.write('boom')") == expected
    assert run_python() == "run_python: pass Python code to execute."


def test_run_python_runs_test_snippets_under_pytest():
    run_python = RunPythonTool()

    snippet = "def test_ok():\n    assert 1 + 1 == 2\n"
    assert run_python(code=snippet, mode="pytest").startswith("pytest exit=0")

    failing = run_python(code="def test_bad():\n    assert 1 == 2\n", mode="pytest")
    assert failing.startswith("pytest exit=1")
    assert "assert 1 == 2" in failing
    expected = """probe exit=0
stdout:
ran"""

    assert run_python(code="def helper():\n    pass\nprint('ran')") == expected


def test_budget_left_reports_the_budget_and_speed():
    unknown = (
        "budget_left: this session has no wall-clock limit; speed unknown (no"
        " completed LLM call yet)."
    )
    state = tools_module.Conversation()
    budget = BudgetLeftTool(state)
    assert budget() == unknown

    state.speed = 150.0
    assert budget() == (
        "budget_left: this session has no wall-clock limit; speed 150 output"
        " tokens/s so far (~50-100 tokens per test function, so about 2.00 test"
        " functions/s)."
    )

    state.deadline = time.monotonic() - 1
    assert budget() == "budget_left: the budget is used up; submit anything left."

    state.speed = None
    state.deadline = time.monotonic() + 100.4
    assert budget() == (
        "budget_left: 100 of the budget's seconds are left; speed unknown (no"
        " completed LLM call yet)."
    )


def test_the_finish_guard_refuses_to_end_an_unmeasured_session(conversation):
    for _ in range(tools_module._MAX_EMPTY_SESSION_REFUSALS):
        assert conversation.finish_guard() == NEVER_SUBMITTED

    assert conversation.finish_guard() is None


def test_a_banked_backup_is_offered_by_the_empty_session_guard(conversation):
    conversation.backup = "def test_a():\n    ass"

    assert conversation.finish_guard() == NEVER_SUBMITTED + BANKED


def test_the_finish_guard_judges_the_last_run(conversation):
    conversation.pytest_runs = 1
    conversation.last_run = {
        "exit": 1,
        "percent": 40.0,
        "outcomes": {"test_a": "FAILED"},
        "output": "",
    }
    guard = conversation.finish_guard
    assert guard() == (
        "1 of your tests failed in the last pytest run (test_a). Fix them "
        "with replace_test(name, code) and submit_suite again. If a test "
        "asserts behaviour the module truly does not have, delete it. When "
        "everything runs and you cannot raise the coverage further, answer "
        "without a tool call once more to end the session."
    )

    conversation.guard_refusals = tools_module._MAX_GUARD_REFUSALS + 5
    assert guard() is None

    conversation.last_run = {
        "exit": 0,
        "percent": 62.0,
        "outcomes": {"test_a": "PASSED"},
        "output": "",
    }
    conversation.guard_refusals = 0
    assert guard() == (
        "The last pytest run covered 62% of the module. If you are confident "
        "nothing more can be covered, answer without a tool call once more "
        "to end the session. Otherwise check get_coverage_overview for the "
        "callables still uncovered and write tests for them."
    )


def test_the_finish_guard_ends_a_dead_session(conversation):
    conversation.deadline = time.monotonic() - 1

    assert conversation.finish_guard() is None
