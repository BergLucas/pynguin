# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""The tools the LLM agent offers the model while it generates tests."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib
import inspect
import json
import logging
import operator
import os
import re
import subprocess  # noqa: S404
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

import pynguin.configuration as config
from pynguin.utils.report import CoverageEntry, CoverageReport, LineAnnotation

_logger = logging.getLogger(__name__)

MAX_LINES = 400
MAX_LINE_LEN = 400
COVERAGE_LIMIT = 15
OUTLINE_LIMIT = 100
MODULES_LIMIT = 100
MAX_RESULT_CHARS = 25000
_PYTEST_TIMEOUT = 300
_PYTEST_TIMEOUT_GRACE = 30
_COVERAGE_JSON_TIMEOUT = 60
_FAILURE_TAIL_CHARS = 5000
_RUN_PYTHON_TIMEOUT = 30
_PROBE_OUTPUT_CHARS = 4000

_SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")

NO_CONTEXT = (
    "No context available: the module under test was not imported, "
    "so it is not accessible to the context tools."
)

_OFFSET_HINT = "call this tool again with offset set past the last entry you saw"

_NO_TESTS_MESSAGE = (
    "No test has run yet, so there is no coverage to report. Get "
    "the module outline and write your tests from it."
)

_BLOCK_FENCE = re.compile(r"^[ \t]*```[ \t]*[A-Za-z0-9_+-]*[ \t]*$", re.MULTILINE)

_UNRUN_EDIT_NUDGE = 3
_MAX_GUARD_REFUSALS = 2
_MAX_EMPTY_SESSION_REFUSALS = 5
_MAX_EMPTY_COMMIT_REFUSALS = 2

_EMPTY_COMMIT_ESCAPE = (
    "You have now tried this twice without writing the block. Do it "
    "differently: add the tests one function at a time with "
    "replace_test(name=..., code=...), which takes the function source as an "
    "argument, no code block needed, then call submit_suite."
)

_COLLECTION_ERROR_RECIPE = (
    "A collection error means pytest could not even import your file, so "
    "none of your tests ran. Fix the syntax error the traceback names, or, "
    "if a module-level import names a package that is not installed, drop "
    "it and stub it inside the tests that need it, before importing the "
    "module under test: sys.modules['<package>'] = unittest.mock.MagicMock()."
)


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Builds an OpenAI function-calling schema for one harness tool.

    Args:
        name: The tool name.
        description: What the model sees as the tool's purpose.
        properties: The JSON-schema of the tool's properties.
        required: Names of the required properties.

    Returns:
        The tool schema in OpenAI chat-completions format.
    """
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _target(
    analysed_modules: dict[str, ModuleType],
    module_under_test: str,
    name: str,
) -> ModuleType | str:
    """The module a tool call targets, or an error message for the model.

    Args:
        analysed_modules: The modules the analysis loaded, by name.
        module_under_test: The name of the module under test.
        name: The ``module`` argument of the call; "" targets the module under test.

    Returns:
        The targeted module, or the message refusing a module the analysis
        did not load for the module under test.
    """
    if module_under_test not in analysed_modules:
        return NO_CONTEXT

    if not name:
        return analysed_modules[module_under_test]

    module = analysed_modules.get(name)

    if module is not None:
        return module

    return f"module {name!r} was not loaded when analysing the module under test"


def _source_file(module: ModuleType) -> Path | None:
    """The source file of the module, or None when there is none to read.

    Args:
        module: The module to read.

    Returns:
        The source file path, or None when the module has no source file.
    """
    file_name = getattr(module, "__file__", None)

    if not file_name:
        return None

    path = Path(file_name)

    if path.suffix != ".py" or not path.is_file():
        return None

    return path.resolve()


def _source_lines(module: ModuleType) -> list[str] | None:
    """The module's source lines, read from its file."""
    path = _source_file(module)

    if path is None:
        return None

    try:
        return path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        _logger.debug("Could not read source file %s", path, exc_info=True)
        return None


def _coverage_hint(annotations: list[LineAnnotation], start: int, end: int) -> str:
    """Diagnoses one callable's coverage the way the iteration prompts phrase it.

    Args:
        annotations: The report's line annotations.
        start: The callable's first line.
        end: The callable's last line.

    Returns:
        The hint, or "" when the callable is fully covered.
    """
    inside = [line for line in annotations if start <= line.line_no <= end]
    covered = sum(line.total.covered for line in inside)
    total = sum(line.total.existing for line in inside)

    if total == 0 or covered >= total:
        return ""

    if covered == 0:
        return (
            "Never reached: the setup likely fails before the call is made. "
            "Construct valid inputs/state and invoke it directly"
        )

    missing = [
        f"line {line.line_no} took {line.branches.covered}/{line.branches.existing} outcomes"
        for line in inside
        if line.branches.existing > line.branches.covered
    ]

    if missing:
        return (
            "Partially covered: "
            + ", ".join(missing[:6])
            + ". Find the input that takes the missing outcome"
        )

    uncovered = [line.line_no for line in inside if line.total.existing and not line.total.covered]
    listed = ", ".join(str(line) for line in uncovered[:10])

    return f"Lines {listed} never executed. What input reaches them?" if uncovered else ""


def _truncate_result(result: str, how: str) -> str:
    """Caps one tool result at ``MAX_RESULT_CHARS`` with a continuation.

    Args:
        result: The full tool result.
        how: How the model fetches the rest, in the tool's own terms.

    Returns:
        The result, or its head up to a line boundary plus ``how``.
    """
    if len(result) <= MAX_RESULT_CHARS:
        return result

    head = result[:MAX_RESULT_CHARS]
    cut = head.rfind("\n")

    if cut > 0:
        head = head[:cut]

    shown = head.count("\n") + 1

    return head + f"\n[output truncated after {shown} lines: {how} to continue]"


def _paginate(
    items: list[Any],
    offset: int,
    limit: int | None,
    cap: int,
    noun: str,
    *,
    more: str = "",
) -> tuple[int, list[Any], str]:
    """Pages one tool's listing through the call's offset and limit.

    Args:
        items: The full listing, in the order the tool shows it.
        offset: How many (already seen) entries to skip; unusable values page
            from the top.
        limit: How many entries to show; None takes the cap.
        cap: The most entries one page shows.
        noun: What one entry is called, e.g. "name"; the notices pluralize it.
        more: A note on the rest, appended to the notice pointing at it.

    Returns:
        The position the page starts at, the page's entries, and the note that
        follows them: where the rest is, or that the listing ended.
    """
    try:
        start = max(0, int(offset))
        count = cap if limit is None else min(cap, max(1, int(limit)))
    except (TypeError, ValueError):
        start = 0
        count = cap

    page = items[start : start + count]
    rest = len(items) - start - len(page)

    if not page:
        return start, page, f"\n# no {noun} beyond position {start} ({len(items)} in total)"

    if rest:
        again = f"call again with offset={start + len(page)}"
        return start, page, f"\n# {rest} more {noun}s{more}: {again}"

    return start, page, "\n# end of the list"


def _join_suite(source: str, block: str) -> str:
    """Appends one block of suite source to another with the right spacing.

    Args:
        source: The suite source to append to, possibly empty.
        block: The block to append; its outer blank lines are dropped.

    Returns:
        The joined suite source.
    """
    if not source or source.endswith("\n\n"):
        joiner = ""
    elif source.endswith("\n"):
        joiner = "\n"
    else:
        joiner = "\n\n"

    return f"{source}{joiner}{block.strip()}\n"


def _pytest_outcomes(output: str) -> dict[str, str]:
    """The per-test outcome lines of a ``pytest -q -rA`` run's output.

    Args:
        output: The captured pytest output.

    Returns:
        The dict of test name to status, empty when the run collected nothing.
    """
    outcomes: dict[str, str] = {}
    rank = {"PASSED": 0, "SKIPPED": 1, "XFAIL": 1, "XPASS": 2, "FAILED": 3, "ERROR": 4}

    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in rank and "::" in parts[1]:
            status = parts[0]
            name = parts[1].rsplit("::", 1)[-1]
            if rank[status] >= rank.get(outcomes.get(name, ""), -1):
                outcomes[name] = status

    return outcomes


def _test_function_names(source: str) -> list[str]:
    """The module-level test function names of a suite source, in order.

    Args:
        source: The suite source code (may be empty or unparseable).

    Returns:
        The ``test_...`` function names, or an empty list when the source does
        not parse.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    return [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test")
    ]


def _defines_function(source: str, name: str) -> bool:
    """Whether the source is a module-level function with this name.

    Args:
        source: The code to parse (may not parse).
        name: The function name to look for.

    Returns:
        True when the source parses to code holding a ``def name(...)``.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False

    return any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body)


def _numbered_lines(lines: list[str], start: int, end: int, grep: str = "") -> list[str]:
    """The 1-based numbered lines of ``lines[start..end]`` (inclusive).

    Args:
        lines: The source lines to number.
        start: The first line to number, 1-based.
        end: The last line to number, 1-based.
        grep: Only keep lines containing this text (case-insensitive).

    Returns:
        The numbered lines, long ones truncated.
    """
    kept = []

    for number in range(start, end + 1):
        line = lines[number - 1]

        if grep and grep.lower() not in line.lower():
            continue

        kept.append(f"{number:4d} | {line[:MAX_LINE_LEN]}")

    return kept


def _final_block(text: str) -> str | None:
    """The last fenced code block of an answer, when nothing follows it.

    A block left open by an answer cut off mid generation counts too.

    Args:
        text: The text of an assistant answer.

    Returns:
        The last block's text (possibly truncated), or None when the answer
        holds no block at its end.
    """
    closed: tuple[str, int] | None = None
    open_body: str | None = None
    inside = False
    body_start = 0

    for fence in _BLOCK_FENCE.finditer(text):
        if inside:
            closed = (text[body_start : fence.start()], fence.end())
        else:
            body_start = text.find("\n", fence.start()) + 1
        inside = not inside

    if inside:
        open_body = text[body_start:]

    if open_body is not None:
        return open_body or None

    if closed is None or text[closed[1] :].strip():
        return None

    return closed[0] or None


def _module_source_path() -> Path | None:
    """The source file of the module under test.

    Returns:
        The file, or None when the module cannot be imported or has none.
    """
    with contextlib.suppress(Exception):
        module = importlib.import_module(config.configuration.module_name)
        source = inspect.getsourcefile(module) or getattr(module, "__file__", None)
        if source and Path(source).is_file():
            return Path(source)

    return None


class Conversation:
    """The suite state one test-generation conversation shares.

    The model's current answer, the suite source, the coverage report of the
    last run, and the counters the finish_guard judges the model's attempt to
    end against.
    """

    def __init__(self, deadline: float | None = None) -> None:
        """Creates the conversation state.

        Args:
            deadline: The wall-clock deadline of the conversation, or *None*
                for no deadline.
        """
        self.deadline = deadline
        self.last_answer = ""
        self.suite_source = ""
        self.backup = ""
        self.coverage: CoverageReport | None = None
        self.last_run: dict[str, Any] = {}
        self.pytest_runs = 0
        self.last_run_digest = ""
        self.last_failure_tail = ""
        self.pytest_dir: Path | None = None
        self.unrun_edits = 0
        self.empty_commit_streak = 0
        self.guard_refusals = 0
        self.speed: float | None = None

    def bank_backup(self, text: str) -> bool:
        """Keeps the suite text of an answer that was cut off mid generation.

        Args:
            text: The partial answer text.

        Returns:
            True if a block was banked (the loop then says so in its notice).
        """
        block = _final_block(text)

        if not block or not block.strip():
            return False

        self.backup = block

        return True

    def submit_guard(self, message: str) -> str:
        """Counts one suite edit and pushes the model to submit past a bound.

        Args:
            message: The edit tool's result message.

        Returns:
            The message, with a stronger submit instruction when edits piled up.
        """
        self.unrun_edits += 1

        if self.unrun_edits >= _UNRUN_EDIT_NUDGE:
            return (
                f"{message}\nNext concrete step: call submit_suite now to run "
                f"these {self.unrun_edits} unrun edits. Their failures and "
                "coverage are what your next edits should be based on."
            )

        return message

    def finish_guard(self) -> str | None:
        """Judges the model's attempt to end the conversation with a plain answer.

        Returns:
            None to end the conversation, or the message the model gets back.
        """
        deadline = self.deadline
        if deadline is not None and deadline - time.monotonic() <= 0:
            return None

        self.guard_refusals += 1
        empty = self.pytest_runs == 0

        if self.guard_refusals > (_MAX_EMPTY_SESSION_REFUSALS if empty else _MAX_GUARD_REFUSALS):
            return None

        if empty:
            banked = (
                " You have a banked half-suite from a cut-off answer: call "
                "use_backup instead of writing it again."
                if self.backup.strip()
                else ""
            )
            return (
                "You have not submitted any test yet, so nothing was ever run "
                "or measured: that answer ends a run with no evidence it could "
                "have gone further. Write one test with replace_test(name, "
                "code) and run it with submit_suite now." + banked
            )

        run = self.last_run
        outcomes: dict[str, str] = run.get("outcomes") or {}
        failed = [name for name, status in outcomes.items() if status in {"FAILED", "ERROR"}]

        if failed:
            return (
                f"{len(failed)} of your tests failed in the last pytest run "
                f"({', '.join(failed[:5])}). Fix them with replace_test(name, "
                "code) and submit_suite again. If a test asserts behaviour the "
                "module truly does not have, delete it. When everything runs "
                "and you cannot raise the coverage further, answer without a "
                "tool call once more to end the session."
            )

        return (
            f"The last pytest run covered {run.get('percent', 0):.0f}% of the "
            "module. If you are confident nothing more can be covered, answer "
            "without a tool call once more to end the session. Otherwise check "
            "get_coverage_overview for the callables still uncovered and write "
            "tests for them."
        )


def _run_suite(conversation: Conversation) -> str:
    """Runs and measures the conversation's suite with real pytest, from the scored folder.

    Args:
        conversation: The conversation whose suite is run and whose state updates.

    Returns:
        The per-test and coverage report for the model.
    """
    python_code = conversation.suite_source

    if not python_code.strip():
        return "submit_suite: your suite is empty. Write it with write_suite first."

    digest = hashlib.sha256(python_code.encode("utf-8")).hexdigest()

    if digest == conversation.last_run_digest:
        return (
            f"submit_suite: your suite is UNCHANGED since your last run, so"
            f" nothing re-ran: it still passes/fails exactly as reported: "
            f"coverage {conversation.last_run.get('percent', 0):.0f}%. Change it "
            "first: fix a failed test with replace_test(name, code), or add "
            "a test for a callable get_coverage_overview still lists as "
            "uncovered, then submit again."
        )

    tests_dir = Path(config.configuration.test_case_output.output_path)
    tests_dir.mkdir(parents=True, exist_ok=True)
    module_alias_part = config.configuration.module_name.rsplit(".", 1)[-1]
    suite_file = tests_dir / f"test_{module_alias_part}.py"
    suite_file.write_text(python_code, encoding="utf-8")
    conversation.pytest_dir = tests_dir
    conversation.pytest_runs += 1
    conversation.unrun_edits = 0

    run = _exec_pytest(conversation, tests_dir, suite_file)
    conversation.last_run = run
    conversation.last_run_digest = digest
    _refresh_coverage_snapshot(conversation)

    return _pytest_report(conversation, python_code, run)


def _exec_pytest(conversation: Conversation, tests_dir: Path, suite_file: Path) -> dict[str, Any]:
    """Runs the suite file under coverage.py and parses its pytest outcome.

    Args:
        conversation: The conversation whose deadline bounds the run.
        tests_dir: The folder to run pytest in (holds the suite file).
        suite_file: The suite file to run.

    Returns:
        A dict with the exit code, coverage percent, per-test outcome
        lines, and the tail of the pytest output.
    """
    # The subprocess must resolve the same module the conversation reads:
    # it gets this process's sys.path through PYTHONPATH.
    env = dict(os.environ)
    joined = os.pathsep.join(sys.path)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{existing}{os.pathsep}{joined}" if existing else joined

    command = [
        sys.executable,
        "-m",
        "coverage",
        "run",
        "--branch",
        "--data-file",
        ".coverage.harness",
    ]

    source_path = _module_source_path()
    if source_path is not None:
        command += ["--include", str(source_path)]

    command += [
        "-m",
        "pytest",
        suite_file.name,
        "-q",
        "-rA",
        "--no-header",
        "-p",
        "no:cacheprovider",
    ]
    timeout = _pytest_timeout(conversation)

    try:
        proc = subprocess.run(  # noqa: S603
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=tests_dir,
            env=env,
            check=False,
        )
        output = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        output = f"(the pytest run was killed after {timeout}s)"
        exit_code = 124
    except OSError as error:
        output = f"(could not start pytest: {error})"
        exit_code = 127

    percent = _coverage_percent(tests_dir)

    return {
        "exit": exit_code,
        "percent": percent,
        "outcomes": _pytest_outcomes(output),
        "output": output,
    }


def _pytest_timeout(conversation: Conversation) -> int:
    """The seconds a single submit's pytest run may take.

    A hanging test would otherwise sit on the conversation's remaining budget.

    Args:
        conversation: The conversation whose deadline bounds the run.

    Returns:
        The subprocess timeout in seconds.
    """
    deadline = conversation.deadline

    if deadline is None:
        return _PYTEST_TIMEOUT

    allowed = deadline - time.monotonic() + _PYTEST_TIMEOUT_GRACE

    return int(max(_PYTEST_TIMEOUT_GRACE, min(_PYTEST_TIMEOUT, allowed)))


def _coverage_percent(tests_dir: Path) -> float:
    """The module's coverage percent of the last ``coverage run`` in the folder.

    Args:
        tests_dir: The folder the ``coverage run`` wrote its data file into.

    Returns:
        The statement percent of the first measured file, 0.0 when nothing
        measured.
    """
    json_file = tests_dir / "coverage.harness.json"

    try:
        subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                "coverage",
                "json",
                "--data-file",
                ".coverage.harness",
                "-o",
                json_file.name,
            ],
            capture_output=True,
            text=True,
            timeout=_COVERAGE_JSON_TIMEOUT,
            cwd=tests_dir,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return 0.0

    if not json_file.is_file():
        return 0.0

    try:
        data = json.loads(json_file.read_text(errors="replace"))
    except ValueError:
        return 0.0

    files: dict[str, Any] = data.get("files") or {}
    entry: dict[str, Any] = next(iter(files.values()), {})
    summary: dict[str, Any] = entry.get("summary") or {}

    statements = summary.get("num_statements")

    if statements:
        return 100.0 * summary.get("covered_lines", 0) / statements

    return 0.0


def _branch_totals(entry: dict[str, Any]) -> dict[int, list[int]]:
    """The branch outcomes of the lines the json's arcs start from.

    Args:
        entry: One file's entry of the ``coverage json`` output.

    Returns:
        The dict of line number to ``[taken, total]`` branch outcomes.
    """
    totals: dict[int, list[int]] = {}

    for arc in entry.get("executed_branches") or []:
        outcomes = totals.setdefault(arc[0], [0, 0])
        outcomes[0] += 1
        outcomes[1] += 1

    for arc in entry.get("missing_branches") or []:
        totals.setdefault(arc[0], [0, 0])[1] += 1

    return totals


def _coverage_json_entry(conversation: Conversation) -> tuple[list[str], dict[str, Any]]:
    """The source and json entry of the file the last ``coverage run`` measured.

    Args:
        conversation: The conversation whose run folder holds the json report.

    Returns:
        The module's source lines and the first file's json entry.

    Raises:
        Exception: When the module or the json report cannot be read.
    """
    module = importlib.import_module(config.configuration.module_name)
    source = inspect.getsourcelines(module)[0]
    json_file = (conversation.pytest_dir or Path.cwd()) / "coverage.harness.json"
    data = json.loads(json_file.read_text(errors="replace"))
    files: dict[str, Any] = data.get("files") or {}

    return source, next(iter(files.values()), {})


def _refresh_coverage_snapshot(conversation: Conversation) -> None:
    """Records the pytest run's coverage.py result as the coverage tools' report.

    Args:
        conversation: The conversation whose coverage report the tools answer from.
    """
    try:
        source, entry = _coverage_json_entry(conversation)
        executed = set(entry.get("executed_lines") or [])
        missing = set(entry.get("missing_lines") or [])
        branch_totals = _branch_totals(entry)
    except Exception:  # noqa: BLE001
        _logger.debug("Could not build the coverage snapshot from pytest", exc_info=True)
        return

    annotations = []
    for index in range(len(source)):
        line_no = index + 1
        existing = 1 if line_no in executed | missing else 0
        covered = 1 if line_no in executed else 0
        entry_totals = CoverageEntry(covered=covered, existing=existing)
        taken, total = branch_totals.get(line_no, [0, 0])
        annotations.append(
            LineAnnotation(
                line_no,
                entry_totals,
                CoverageEntry(covered=taken, existing=total),
                CoverageEntry(),
                entry_totals,
            )
        )

    existing_lines = len(executed) + len(missing)
    conversation.coverage = CoverageReport(
        module=config.configuration.module_name,
        source=source,
        branches=CoverageEntry(
            covered=sum(t[0] for t in branch_totals.values()),
            existing=sum(t[1] for t in branch_totals.values()),
        ),
        branchless_code_objects=CoverageEntry(),
        lines=CoverageEntry(covered=len(executed), existing=existing_lines),
        line_annotations=annotations,
        line_coverage=len(executed) / existing_lines if existing_lines else 0.0,
    )


def _pytest_report(conversation: Conversation, python_code: str, run: dict[str, Any]) -> str:
    """Builds the submit result message of a pytest run.

    Args:
        conversation: The conversation remembering the failure tail already shown.
        python_code: The suite source that was run.
        run: The outcome dict of ``_exec_pytest``.

    Returns:
        The report for the model: per-test outcome, coverage, failure detail.
    """
    outcomes: dict[str, str] = run["outcomes"]
    tests = _test_function_names(python_code)
    # parametrize expands test_a into test_a[1], test_a[2], ...: the base
    # name owns its cases, which count as passed only when all of them did.
    case_results: dict[str, set[str]] = {}

    for name, status in outcomes.items():
        case_results.setdefault(name.split("[", 1)[0], set()).add(status)

    passed = [
        name
        for name in tests
        if case_results.get(name) and case_results[name] <= {"PASSED", "SKIPPED", "XFAIL"}
    ]
    failed = [name for name in tests if name not in passed and case_results.get(name)]
    parts = [
        f"pytest ran your suite: {len(tests)} test functions, "
        f"{len(passed)} passed, {len(failed)} failed "
        f"(exit {run['exit']}). Module coverage {run['percent']:.0f}%."
    ]

    if outcomes:
        known = set(tests)
        lines = [
            f"{status} {name}"
            for name, status in outcomes.items()
            if name.split("[", 1)[0] in known
        ] or [f"{status} {name}" for name, status in list(outcomes.items())[:40]]
        parts.append("Per test:\n" + "\n".join(lines[:60]))

    if run["exit"] == 124:
        parts.append(
            "The suite hit the pytest timeout: split or delete the test that"
            " hangs (an infinite loop inside the module is worth a test that "
            "shows it with a bounded input)."
        )

    if not outcomes and "ERROR collecting" in run["output"]:
        parts.append(_COLLECTION_ERROR_RECIPE)

    if failed or run["exit"] not in {0, 1}:
        tail = run["output"][-_FAILURE_TAIL_CHARS:]
        # Compare without pytest's final "N failed in 4.20s" line: its
        # timing moves on every run, the failures are what may repeat.
        key = re.sub(r"\n?=*\s*\d[^=\n]* in [0-9][0-9:.msh]*\s*$", "", tail)
        if key == conversation.last_failure_tail:
            parts.append(
                "Failures: the same failures as your last run (their "
                "tracebacks are in the previous report). Fix the test the "
                "traceback names with replace_test(name, code) before "
                "submitting again."
            )
        else:
            parts.append("Failures (fix each with replace_test(name, code)):\n" + tail)
        conversation.last_failure_tail = key
    else:
        conversation.last_failure_tail = ""

    if not tests:
        parts.append(
            "Your file defines no test_ functions: pytest collected nothing."
            " Define module-level functions named test_<name>."
        )

    return "\n".join(parts)


class Tool(Protocol):
    """One tool of a test-generation conversation.

    The schema is what the model is offered: calling the tool with the
    JSON-decoded arguments of a model's call returns the result message for
    the model, errors described to it rather than raised.
    """

    schema: dict[str, Any]

    def __call__(self, **arguments: Any) -> str:
        """Answers one call of this tool with the model's JSON arguments.

        Args:
            **arguments: The model's JSON-decoded arguments.

        Returns:
            The result message for the model, or an error description.
        """
        ...


class ListModulesTool:
    """The ``list_modules`` tool: the names the analysis loaded."""

    schema = _tool(
        "list_modules",
        "List the modules loaded while analysing the module under test. "
        f"Lists at most {MODULES_LIMIT} names, `offset` pages past the ones you "
        "already saw.",
        {
            "offset": {
                "type": "integer",
                "description": "How many names to skip (0-based).",
            },
            "limit": {
                "type": "integer",
                "description": f"How many names to list, at most {MODULES_LIMIT}.",
            },
            "grep": {
                "type": "string",
                "description": (
                    "Only keep names containing this case-insensitive text, "
                    "e.g. a package prefix to find its submodules."
                ),
            },
        },
        [],
    )

    def __init__(self, module_under_test: str, analysed_modules: dict[str, ModuleType]) -> None:
        """Creates the tool.

        Args:
            module_under_test: The name of the module under test; when it is
                not among the analysed modules, the tool answers without context.
            analysed_modules: The modules the test cluster analysed, by name (the
                module under test plus its transitive imports).
        """
        self._module_name = module_under_test
        self._analysed_modules = analysed_modules

    def __call__(self, offset: int = 0, limit: int | None = None, grep: str = "") -> str:
        """Lists the analysed modules by name.

        Args:
            offset: How many (already seen) names to skip; 0 starts at the first one.
            limit: How many names to list; omit it for the default, and either
                way capped at ``MODULES_LIMIT``.
            grep: Only keep names containing this text (case-insensitive).

        Returns:
            The names, or a notice that no context is available.
        """
        if self._module_name not in self._analysed_modules:
            return NO_CONTEXT

        names = sorted(self._analysed_modules)

        if grep:
            names = [name for name in names if grep.lower() in name.lower()]

        if not names:
            return f"(no analysed module name contains {grep!r})"

        start, page, footer = _paginate(names, offset, limit, MODULES_LIMIT, "name")
        header = f"# modules analysed for `{self._module_name}`"

        if not page:
            return header + footer

        return _truncate_result(
            header
            + f"\nnames {start + 1}-{start + len(page)} of {len(names)}:\n"
            + "\n".join(f"  {name}" for name in page)
            + footer,
            _OFFSET_HINT,
        )


class GetModuleOutlineTool:
    """The ``get_module_outline`` tool: a module's symbols and body ranges."""

    schema = _tool(
        "get_module_outline",
        "List the symbols of a module with their signature and the line range "
        "of their body, e.g. '1-13 | def foo(bar: str) -> int'. Use it to find "
        "out what the module defines and which source lines to read. Lists at "
        f"most {OUTLINE_LIMIT} definitions, `offset` pages past the ones you "
        "already saw.",
        {
            "module": {
                "type": "string",
                "description": (
                    "Name of the module to list, omit it for the module under "
                    "test. Only the module under test and the modules loaded when "
                    "analysing it can be listed."
                ),
            },
            "offset": {
                "type": "integer",
                "description": "How many definitions to skip (0-based).",
            },
            "limit": {
                "type": "integer",
                "description": f"How many definitions to list, at most {OUTLINE_LIMIT}.",
            },
        },
        [],
    )

    def __init__(self, module_under_test: str, analysed_modules: dict[str, ModuleType]) -> None:
        """Creates the tool.

        Args:
            module_under_test: The name of the module under test; when it is
                not among the analysed modules, the tool answers without context.
            analysed_modules: The modules the test cluster analysed, by name (the
                module under test plus its transitive imports).
        """
        self._module_name = module_under_test
        self._analysed_modules = analysed_modules

    def __call__(self, module: str = "", offset: int = 0, limit: int | None = None) -> str:
        """Lists the module's symbols with signatures and body line ranges.

        Args:
            module: The module to list: "" lists the module under test, a name
                must be a module the analysis loaded for it.
            offset: How many (already seen) definitions to skip, 0 starts at the
                first one.
            limit: How many definitions to list, omit it for the default, and
                either way capped at ``OUTLINE_LIMIT``.

        Returns:
            The outline, or a notice that no context is available.
        """
        target = _target(self._analysed_modules, self._module_name, module)
        if isinstance(target, str):
            return target

        lines = _source_lines(target)
        if lines is None:
            return f"get_module_outline: no source file available for {target.__name__}"

        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            return f"get_module_outline: the source of {target.__name__} does not parse"

        definitions: list[str] = []
        for node in tree.body:
            self._outline_node(node, definitions)

        header = (
            f"# outline of {target.__name__} ({len(lines)} lines; the "
            "line range is the symbol's body, shown by get_function_coverage "
            "or read with read_module)\n"
        )
        if not definitions:
            return header + f"# {target.__name__}: no top-level definitions"

        start, page, footer = _paginate(definitions, offset, limit, OUTLINE_LIMIT, "definition")

        if not page:
            return header + footer

        return _truncate_result(
            header
            + f"definitions {start + 1}-{start + len(page)} of {len(definitions)}:\n"
            + "\n".join(page)
            + footer,
            _OFFSET_HINT,
        )

    @staticmethod
    def _outline_node(node: ast.stmt, out: list[str], indent: str = "") -> None:
        """Appends one node's outline to the list, recursing into classes.

        Args:
            node: The AST node to outline.
            out: The list to append the outline to.
            indent: The current indentation level.
        """
        end = node.end_lineno or node.lineno

        if isinstance(node, ast.ClassDef):
            out.append(f"{node.lineno}-{end} | {indent}class {node.name}")

            for child in node.body:
                GetModuleOutlineTool._outline_node(child, out, indent + "  ")
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            out.append(f"{node.lineno}-{end} | {indent}{GetModuleOutlineTool._signature_of(node)}")
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            out.append(f"{node.lineno} | {indent}{ast.unparse(node)[:100]}")

    @staticmethod
    def _signature_of(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        """Renders a compact signature line for a parsed function definition.

        Args:
            node: The function or method node.

        Returns:
            One line like ``def name(a, b: int) -> str``.
        """
        parts: list[str] = []

        if node.args.vararg:
            parts.append("*" + node.args.vararg.arg)
        elif node.args.kwonlyargs:
            parts.append("*")

        for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
            if arg.annotation is not None:
                parts.append(f"{arg.arg}: {ast.unparse(arg.annotation)}")
            else:
                parts.append(arg.arg)

        if node.args.kwarg:
            parts.append("**" + node.args.kwarg.arg)
        if node.args.posonlyargs:
            parts.insert(len(node.args.posonlyargs), "/")

        returns = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
        kind = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"

        return f"{kind} {node.name}({', '.join(parts)}){returns}"


class ReadModuleTool:
    """The ``read_module`` tool: numbered lines of a module's source."""

    schema = _tool(
        "read_module",
        "Read numbered lines from the source file of a module; lines longer "
        f"than {MAX_LINE_LEN} characters are truncated. `offset` "
        f"is the line to start reading from and `limit` how many lines to read; "
        f"both omitted reads from the top of the file. A read never returns "
        f"more than {MAX_LINES} lines: use the outline's line numbers to read "
        "the body of the function you are testing, or the `grep` parameter, rather than "
        "walking the whole file.",
        {
            "module": {
                "type": "string",
                "description": (
                    "Name of the module to read, omit it for the module under "
                    "test. Only the module under test and the modules loaded when "
                    "analysing it can be read."
                ),
            },
            "offset": {
                "type": "integer",
                "description": "The line to start reading from (1-based).",
            },
            "limit": {
                "type": "integer",
                "description": f"How many lines to read, at most {MAX_LINES}.",
            },
            "grep": {
                "type": "string",
                "description": "Only keep lines containing this case-insensitive text.",
            },
        },
        [],
    )

    def __init__(self, module_under_test: str, analysed_modules: dict[str, ModuleType]) -> None:
        """Creates the tool.

        Args:
            module_under_test: The name of the module under test; when it is
                not among the analysed modules, the tool answers without context.
            analysed_modules: The modules the test cluster analysed, by name (the
                module under test plus its transitive imports).
        """
        self._module_name = module_under_test
        self._analysed_modules = analysed_modules

    def __call__(
        self,
        module: str = "",
        offset: int | None = None,
        limit: int | None = None,
        grep: str = "",
    ) -> str:
        """Reads numbered lines from the module's source file.

        Args:
            module: The module to read, "" reads the module under test, a name
                must be a module the analysis loaded for it.
            offset: The line to start reading from, 1-based; omit it to start
                at line 1.
            limit: How many lines to read; omit it for the default, and either
                way capped at ``MAX_LINES``.
            grep: Only keep lines containing this text (case-insensitive).

        Returns:
            The numbered lines, or a notice about the invalid or empty range.
        """
        target = _target(self._analysed_modules, self._module_name, module)

        if isinstance(target, str):
            return target

        lines = _source_lines(target)

        if lines is None:
            return f"read_module: no source file available for {target.__name__}"

        try:
            start = 1 if offset is None else max(1, int(offset))
            count = MAX_LINES if limit is None else max(1, int(limit))
        except (TypeError, ValueError):
            return "error: offset and limit must be integers"

        count = min(count, MAX_LINES)

        if start > len(lines):
            return f"(the file has {len(lines)} lines: offset={start} is out of range)"

        end = min(start + count - 1, len(lines))

        kept = _numbered_lines(lines, start, end, grep)

        if grep and not kept:
            return f"(no line between {start} and {end} contains {grep!r})"

        header = f"# {target.__name__}, lines {start}-{end} of {len(lines)}"

        return _truncate_result(
            header + "\n" + "\n".join(kept),
            "read the lines of the callable you are about to test (their"
            " numbers are in the outline), not the next chunk of the file ",
        )


class GetCoverageOverviewTool:
    """The ``get_coverage_overview`` tool: per-callable coverage, worst first."""

    schema = _tool(
        "get_coverage_overview",
        "Show the coverage the current test suite reached: the module totals "
        "and the callables (function, method or constructor) with their "
        "statement coverage and start-to-end line range, least covered first. "
        "`offset` is the position to start listing from and `limit` how many to "
        f"list (default and maximum {COVERAGE_LIMIT}). Use it to pick which "
        "callable increases coverage the most, drill into it with "
        "get_function_coverage.",
        {
            "offset": {
                "type": "integer",
                "description": (
                    "The position to start listing from (0-based); 0 lists the "
                    "least covered callables first."
                ),
            },
            "limit": {
                "type": "integer",
                "description": f"How many callables to list, at most {COVERAGE_LIMIT}.",
            },
        },
        [],
    )

    def __init__(
        self,
        module_under_test: str,
        module: ModuleType | None,
        conversation: Conversation,
    ) -> None:
        """Creates the tool.

        Args:
            module_under_test: The name of the module under test.
            module: The module under test itself, the overview lists its
                definitions from its source file.
            conversation: The conversation whose coverage report of the last
                run this tool answers from.
        """
        self._module_name = module_under_test
        self._module = module
        self._conversation = conversation

    def __call__(self, offset: int = 0, limit: int | None = None) -> str:
        """Shows per-callable coverage, least covered callables first, one slice.

        Args:
            offset: How many (already seen) callables to skip, 0 starts at the
                least covered one.
            limit: How many callables to list, omit it for the default, and
                either way capped at ``COVERAGE_LIMIT``.

        Returns:
            The module totals plus at most ``COVERAGE_LIMIT`` callables, or a
            notice.
        """
        report = self._conversation.coverage

        if report is None:
            return _NO_TESTS_MESSAGE

        definitions = self._definitions_of()
        if definitions is None:
            return "get_coverage_overview: the module source is not readable."

        entries = [
            self._entry(report.line_annotations, name, start, end)
            for name, start, end in definitions
        ]
        header = f"# coverage of {report.module}:"

        if report.lines.existing:
            header += f" lines {report.lines.covered}/{report.lines.existing}"
        if report.branches.existing:
            header += f", branches {report.branches.covered}/{report.branches.existing}"

        if not entries:
            return header + "\n# the module defines no inspectable callables"

        entries.sort(key=operator.itemgetter(0, 1))

        start, page, footer = _paginate(
            entries, offset, limit, COVERAGE_LIMIT, "callable", more=", all better covered"
        )
        page = [text for _, text in page]

        if not page:
            return header + footer

        return _truncate_result(
            header + f"\nCallables {start + 1}-{start + len(page)} of {len(entries)}, "
            "least covered first (drill into one with "
            "get_function_coverage(symbol=...)):\n" + "\n".join(page) + footer,
            _OFFSET_HINT,
        )

    def _entry(
        self,
        annotations: list[LineAnnotation],
        name: str,
        start: int,
        end: int,
    ) -> tuple[float, str]:
        """The overview listing line of one callable, with its diagnosis hint.

        Args:
            annotations: The report's line annotations.
            name: The callable's qualified name.
            start: The callable's first line.
            end: The callable's last line.

        Returns:
            The coverage ratio and the overview line, with a hint when the
            callable is not fully covered.
        """
        covered = sum(line.total.covered for line in annotations if start <= line.line_no <= end)
        total = sum(line.total.existing for line in annotations if start <= line.line_no <= end)
        ratio = covered / total if total else 0.0
        text = f"- {name} (lines {start}-{end}): {covered}/{total} statements ({ratio:.0%})"
        hint = _coverage_hint(annotations, start, end)

        return ratio, f"{text}\n  Hint: {hint}" if hint else text

    def _definitions_of(self) -> list[tuple[str, int, int]] | None:
        """The (qualified name, first, last) definitions of the module, from its file.

        Returns:
            A list of (qualified name, first line, last line) tuples, or None if the
            module's source cannot be retrieved.
        """
        if self._module is None:
            return None

        lines = _source_lines(self._module)

        if lines is None:
            return None

        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            return None

        definitions: list[tuple[str, int, int]] = []
        self._collect_definitions(tree.body, "", definitions)

        return definitions

    @staticmethod
    def _collect_definitions(
        body: list[ast.stmt],
        prefix: str,
        out: list[tuple[str, int, int]],
    ) -> None:
        """Collects (qualified name, first line, last line) of functions and classes.

        Args:
            body: The AST nodes to inspect.
            prefix: The qualified name prefix for nested definitions.
            out: The list to append the definitions to.
        """
        for node in body:
            if isinstance(node, ast.ClassDef):
                methods: list[tuple[str, int, int]] = []
                GetCoverageOverviewTool._collect_definitions(node.body, "", methods)

                if methods:
                    out.extend((f"{prefix}{node.name}.{m}", s, e) for m, s, e in methods)
                else:
                    end = node.end_lineno or node.lineno
                    out.append((f"{prefix}{node.name}", node.lineno, end))

            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                end = node.end_lineno or node.lineno
                out.append((f"{prefix}{node.name}", node.lineno, end))


class GetFunctionCoverageTool:
    """The ``get_function_coverage`` tool: one callable, line by line."""

    schema = _tool(
        "get_function_coverage",
        "Show one callable line by line: each of its source lines marked "
        "'+' (executed) or '-' (never executed), with the branch outcomes per line when the "
        "line has branches (e.g. '1/2 branches' means one of its two branch "
        "outcomes was never taken). Use it to write tests that hit exactly the "
        "missing lines and branch outcomes.",
        {
            "symbol": {
                "type": "string",
                "description": (
                    "Name of the callable, e.g. 'moving_average' or 'Statistics.mean' for a method."
                ),
            },
        },
        ["symbol"],
    )

    def __init__(
        self,
        module_under_test: str,
        module: ModuleType | None,
        conversation: Conversation,
    ) -> None:
        """Creates the tool.

        Args:
            module_under_test: The name of the module under test.
            module: The module under test itself, the overview lists its
                definitions from its source file.
            conversation: The conversation whose coverage report of the last
                run this tool answers from.
        """
        self._module_name = module_under_test
        self._module = module
        self._conversation = conversation

    def __call__(self, symbol: str) -> str:
        """Shows one callable's source lines marked '+' (executed) or '-' (never).

        Args:
            symbol: The dotted callable name ('Class.method' for a method).

        Returns:
            The annotated lines, or a notice.
        """
        report = self._conversation.coverage

        if report is None:
            return "get_function_coverage: " + _NO_TESTS_MESSAGE

        if self._module is None:
            return "get_function_coverage: the module under test is not in memory"

        if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol):
            return "get_function_coverage: invalid symbol name"

        obj = self._resolve_symbol(self._module, symbol)
        if obj is None:
            return f"get_function_coverage: {symbol!r} not found in the module under test"

        try:
            _, start = inspect.getsourcelines(obj)
            end = start + len(inspect.getsourcelines(obj)[0]) - 1
        except (TypeError, OSError):
            return f"get_function_coverage: no source lines for {symbol!r}"

        lines = _source_lines(self._module)
        if lines is None:
            return f"get_function_coverage: no source file for {self._module_name}"

        out = self._annotate_coverage_lines(report, lines, start, end)
        if not out:
            return f"get_function_coverage: no executable line found inside {symbol!r}"

        hint = _coverage_hint(report.line_annotations, start, end)
        header = f"# {symbol}, lines {start}-{end} ('-' = never executed, '+' = executed)"

        if hint:
            header += f"\n# Hint: {hint}"

        return _truncate_result(
            header + "\n" + "\n".join(out),
            "call this tool again for a smaller part (e.g. fewer symbols)",
        )

    @staticmethod
    def _resolve_symbol(module: ModuleType, symbol: str) -> Any | None:
        """Resolves a dotted symbol through ``vars()`` only.

        ``vars()`` is used instead of ``getattr`` so that a module-level
        ``__getattr__`` never runs module code while the tracer is inactive.

        Args:
            module: The module to resolve the symbol in.
            symbol: The dotted symbol name.

        Returns:
            The resolved object, or None when the symbol is not found.
        """
        obj: Any = module

        for part in symbol.split("."):
            if not isinstance(obj, ModuleType | type):
                return None

            namespace = vars(obj)

            if part not in namespace:
                return None

            obj = namespace[part]

        return obj

    @staticmethod
    def _annotate_coverage_lines(
        report: CoverageReport,
        lines: list[str],
        start: int,
        end: int,
    ) -> list[str]:
        """Build the annotated source lines for a coverage report.

        Args:
            report: The coverage report to annotate.
            lines: The module's source lines.
            start: The first line of the callable.
            end: The last line of the callable.

        Returns:
            The annotated lines, or an empty list when the callable has no
            executable lines.
        """
        by_line = {annotation.line_no: annotation for annotation in report.line_annotations}
        out = []

        for number in range(start, min(end, len(lines)) + 1):
            annotation = by_line.get(number)

            if annotation is None or annotation.total.existing == 0:
                continue  # not executable (blank lines, decorators, comments)

            mark = "+ " if annotation.total.covered else "- "
            extra = ""

            if annotation.branches.existing:
                branches = annotation.branches
                extra = f"  <- {branches.covered}/{branches.existing} branch outcomes"

            out.append(f"{number:4d} |{mark}{lines[number - 1][:MAX_LINE_LEN]}{extra}")

        return out


class SubmitSuiteTool:
    """The ``submit_suite`` tool: run the stored suite with real pytest."""

    schema = _tool(
        "submit_suite",
        "Run your stored test suite with real pytest and coverage.py: every "
        "test function of the file runs exactly as pytest runs it (fixtures, "
        "parametrize, mocks all work) and the report gives each test's "
        "PASSED/FAILED status, the module's coverage percent, and the full "
        "failure tracebacks. Write or change the source first (write_suite, "
        "replace_test, edit) then submit again after every few edits. Only "
        "submitted tests score, and the coverage this tool reports is exactly "
        "the coverage your suite is scored on.",
        {},
        [],
    )

    def __init__(self, conversation: Conversation) -> None:
        """Creates the tool.

        Args:
            conversation: The conversation whose suite this tool runs and measures.
        """
        self._conversation = conversation

    def __call__(self) -> str:
        """Runs the suite source, measures it and reports the result.

        Returns:
            The per-test and coverage report for the model.
        """
        return _run_suite(self._conversation)


class WriteSuiteTool:
    """The ``write_suite`` tool: commit the whole suite source in one call."""

    schema = _tool(
        "write_suite",
        "Commit the test suite you wrote in your message: end this message "
        "with one ```python block holding the whole suite (the imports and "
        "every test_ function) and call write_suite with no arguments. This "
        "overwrites your suite with that block (prefer replace_test or edit "
        "to change one test of an existing suite). The source is stored, not "
        "run: call submit_suite to measure it, or pass run=true to write and "
        "run in one call.",
        {
            "run": {
                "type": "boolean",
                "description": (
                    "True runs the suite right away (like submit_suite) and "
                    "answers with its coverage report. The default false "
                    "only stores it."
                ),
            }
        },
        [],
    )

    def __init__(self, conversation: Conversation) -> None:
        """Creates the tool.

        Args:
            conversation: The conversation whose suite source this tool commits to.
        """
        self._conversation = conversation

    def __call__(self, *, run: bool = False) -> str:
        """Commits the last code block of the model's current answer.

        Args:
            run: True runs the suite right away and reports its coverage.

        Returns:
            The result message for the model, the submit report when ``run``.
        """
        conversation = self._conversation
        source = _final_block(conversation.last_answer) or ""

        if not source.strip():
            conversation.empty_commit_streak += 1
            extra = ""

            if conversation.empty_commit_streak >= _MAX_EMPTY_COMMIT_REFUSALS:
                extra = _EMPTY_COMMIT_ESCAPE

            return (
                "write_suite: nothing to commit: your message held no "
                "```python block. Put the FULL suite source (imports and "
                "every test_ function) in one ```python block at the END of "
                "THIS message and call write_suite again. A message that only "
                f"announces the tests commits nothing.{' ' + extra if extra else ''}"
            )

        conversation.empty_commit_streak = 0
        conversation.suite_source = source

        if run:
            return _run_suite(conversation)

        return conversation.submit_guard(
            f"write_suite: your suite source now holds "
            f"{len(_test_function_names(source))} test functions. Call "
            "submit_suite to run them."
        )


class UseBackupTool:
    """The ``use_backup`` tool: take the text banked from a cut-off answer."""

    schema = _tool(
        "use_backup",
        "Take the suite text kept when your last answer was cut off at the "
        "output limit, instead of writing it again: with mode='append' "
        "(default) it joins your current suite, with mode='overwrite' it "
        "replaces it. The text may end mid statement: fix that with edit "
        "then submit_suite.",
        {
            "mode": {
                "type": "string",
                "enum": ["append", "overwrite"],
                "description": "How the kept text joins your suite. Default append.",
            }
        },
        [],
    )

    def __init__(self, conversation: Conversation) -> None:
        """Creates the tool.

        Args:
            conversation: The conversation holding the banked text and the suite.
        """
        self._conversation = conversation

    def __call__(self, mode: str = "append") -> str:
        """Joins or replaces the suite with the banked text.

        Args:
            mode: ``append`` onto the current suite (the default) or
                ``overwrite`` it with the banked text.

        Returns:
            The result message for the model.
        """
        conversation = self._conversation

        if not conversation.backup.strip():
            return (
                "use_backup: nothing is banked. The backup holds the suite "
                "text of an answer cut off at the output limit. Keep writing "
                "instead."
            )

        if str(mode).strip().lower() == "overwrite":
            conversation.suite_source = conversation.backup
            total = len(_test_function_names(conversation.suite_source))
            return conversation.submit_guard(
                f"use_backup: your suite source is now the banked text "
                f"({len(conversation.backup.splitlines())} lines, {total} test "
                "functions). Fix its cut-off end with edit then call "
                "submit_suite to run it."
            )

        conversation.suite_source = _join_suite(conversation.suite_source, conversation.backup)
        total = len(_test_function_names(conversation.suite_source))

        return conversation.submit_guard(
            f"use_backup: the banked text is appended to your suite "
            f"({total} test functions). Fix its cut-off end with edit then "
            "call submit_suite to run it."
        )


class ReadSuiteTool:
    """The ``read_suite`` tool: the suite source with line numbers."""

    schema = _tool(
        "read_suite",
        "Read your current test suite source: its imports and test functions, "
        "as you last wrote it, with line numbers. Also shows which functions "
        "ran cleanly at the last submit_suite.",
        {
            "offset": {
                "type": "integer",
                "description": "First line to show (1-based, default 1).",
            },
            "limit": {
                "type": "integer",
                "description": "How many lines to show (default and cap 400).",
            },
        },
        [],
    )

    def __init__(self, conversation: Conversation) -> None:
        """Creates the tool.

        Args:
            conversation: The conversation whose suite source this tool reads.
        """
        self._conversation = conversation

    def __call__(self, offset: int = 1, limit: int | None = None) -> str:
        """Shows the suite source as numbered lines.

        Args:
            offset: The 1-based first line to show.
            limit: How many lines to show, capped at ``MAX_LINES``.

        Returns:
            The numbered suite source, or a notice when it is still empty.
        """
        source = self._conversation.suite_source

        if not source.strip():
            return (
                "read_suite: your suite is empty. Write the first test with "
                "replace_test(name, code) then submit_suite to run it."
            )

        lines = source.splitlines()

        try:
            start = max(1, int(offset))
            count = MAX_LINES if limit is None else min(MAX_LINES, max(1, int(limit)))
        except (TypeError, ValueError):
            start = 1
            count = MAX_LINES

        if start > len(lines):
            return f"(the suite has {len(lines)} lines: offset={start} is out of range)"

        end = min(len(lines), start + count - 1)
        numbered = "\n".join(_numbered_lines(lines, start, end))
        names = ", ".join(_test_function_names(source)) or "(none yet)"
        header = f"Your suite ({len(lines)} lines, tests: {names}):"

        if end == len(lines):
            return f"{header}\n{numbered}"

        next_page = f"read_suite(offset={end + 1})"
        return f"{header}\n{numbered}\n[{len(lines) - end} more lines: {next_page}]"


class ReplaceTestTool:
    """The ``replace_test`` tool: replace, add or delete one test function."""

    schema = _tool(
        "replace_test",
        "Replace one test function of your suite, or add one (a name not in "
        "the suite yet is appended). Give the full new function, starting "
        "with `def <name>(...)`. This is how you fix a failing test: replace "
        "only that function, not the whole suite.",
        {
            "name": {
                "type": "string",
                "description": "The test function to replace or add.",
            },
            "code": {
                "type": "string",
                "description": "The full function source, as plain code.",
            },
            "delete": {
                "type": "boolean",
                "description": "True deletes the function instead of replacing it.",
            },
        },
        ["name"],
    )

    def __init__(self, conversation: Conversation) -> None:
        """Creates the tool.

        Args:
            conversation: The conversation whose suite source this tool edits.
        """
        self._conversation = conversation

    def __call__(self, name: str = "", code: str = "", *, delete: bool = False) -> str:
        """Replaces, appends or deletes one module-level test function.

        Args:
            name: The test function to replace, add or delete.
            code: The full function source of the replacement or addition.
            delete: True deletes the function instead of replacing it.

        Returns:
            The result message for the model.
        """
        conversation = self._conversation
        name = str(name).strip()

        if not name:
            return "replace_test: pass the `name` of the test function."

        if delete:
            updated = self._deleted(conversation.suite_source, name)

            if updated is None:
                return f"replace_test: no function {name} in your suite to delete."

            conversation.suite_source = updated
            return conversation.submit_guard(
                f"replace_test: deleted {name}. Call submit_suite to re-measure."
            )

        code = code if isinstance(code, str) else str(code)

        if not code.strip():
            return (
                f"replace_test: `code` must hold the full function, starting with `def {name}():`."
            )

        updated = self._replaced(conversation.suite_source, name, code)

        if updated is not None:
            conversation.suite_source = updated
            total = len(_test_function_names(conversation.suite_source))
            return conversation.submit_guard(
                f"replace_test: replaced {name}, your suite has {total} test "
                "functions. Call submit_suite to run them."
            )

        if self._function_span(conversation.suite_source, name) is not None:
            return (
                f"replace_test: the replacement for {name} must be the full "
                f"function `def {name}():...` and parse as Python. Nothing was "
                "changed."
            )

        if not _defines_function(code, name):
            return (
                f"replace_test: `code` must be the new function itself, "
                f"starting with `def {name}():`. Nothing was changed."
            )

        conversation.suite_source = _join_suite(conversation.suite_source, code)
        total = len(_test_function_names(conversation.suite_source))

        return conversation.submit_guard(
            f"replace_test: added {name}, your suite has {total} test "
            "functions. Call submit_suite to run them."
        )

    @staticmethod
    def _function_span(source: str, name: str) -> tuple[int, int] | None:
        """The line span of one module-level function of a suite source.

        Args:
            source: The suite source code.
            name: The function name to locate.

        Returns:
            The first and last 1-based line of the function, decorators
            included, or None when it does not parse or is not there.
        """
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return None

        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                first = min(
                    [node.lineno, *(d.lineno for d in node.decorator_list)], default=node.lineno
                )
                if node.end_lineno is None:
                    return None

                return first, node.end_lineno

        return None

    @staticmethod
    def _replaced(source: str, name: str, code: str) -> str | None:
        """Replaces one module-level function of a suite source with new code.

        Args:
            source: The suite source code.
            name: The function to replace; it must exist in the source.
            code: The source of the replacement function (a full ``def name(...)``).

        Returns:
            The new suite source, or None when the replacement does not parse
            as a function with the same name.
        """
        span = ReplaceTestTool._function_span(source, name)

        if span is None:
            return None

        replacement = code.strip("\n")

        if not _defines_function(replacement, name):
            return None

        lines = source.splitlines(keepends=True)
        first, last = span

        return "".join(lines[: first - 1]) + replacement + "\n" + "".join(lines[last:])

    @staticmethod
    def _deleted(source: str, name: str) -> str | None:
        """Deletes one module-level function of a suite source.

        Args:
            source: The suite source code.
            name: The function to delete.

        Returns:
            The new suite source, or None when the source does not parse or
            the function is not there.
        """
        span = ReplaceTestTool._function_span(source, name)

        if span is None:
            return None

        lines = source.splitlines(keepends=True)
        first, last = span

        return "".join(lines[: first - 1]) + "".join(lines[last:])


class EditTool:
    """The ``edit`` tool: exact find/replace steps on the suite source."""

    schema = _tool(
        "edit",
        "Find and replace exact text in your suite source: for imports, "
        "constants, or a change inside a test function. Send a list of "
        "edits, applied in order. Each `find` must match exactly (add "
        "context if it does not), unless replace_all makes it replace every "
        "occurrence. This cannot silently rewrite the wrong test.",
        {
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "find": {
                            "type": "string",
                            "description": "The exact current text to replace.",
                        },
                        "replace": {
                            "type": "string",
                            "description": "The text to put in its place.",
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": (
                                "True replaces every occurrence of `find`, not just a unique one."
                            ),
                        },
                    },
                    "required": ["find", "replace"],
                    "additionalProperties": False,
                },
                "description": "The edits to apply to the suite source, in order.",
            }
        },
        ["edits"],
    )

    def __init__(self, conversation: Conversation) -> None:
        """Creates the tool.

        Args:
            conversation: The conversation whose suite source this tool edits.
        """
        self._conversation = conversation

    def __call__(self, edits: list[Any] | None = None) -> str:
        """Applies the find/replace steps to the suite source, in order.

        A step that does not match fails the whole call and leaves the source
        untouched.

        Args:
            edits: The find/replace steps to apply.

        Returns:
            The result message for the model.
        """
        if not isinstance(edits, list) or not edits:
            return "edit: pass `edits`, a list of find/replace steps."

        source = self._conversation.suite_source
        applied = 0

        for index, step in enumerate(edits):
            if not isinstance(step, dict):
                return f"edit: step {index + 1} is not a find/replace object."

            find = str(step.get("find") or "")
            replace = str(step.get("replace") or "")

            if not find:
                return f"edit: step {index + 1} has an empty `find`."

            count = source.count(find)

            if count == 0:
                return (
                    f"edit: step {index + 1}, the `find` text is not in your "
                    "suite (it must match exactly, including indentation). "
                    "read_suite shows the current source. Nothing was changed."
                )

            if count > 1 and not step.get("replace_all"):
                return (
                    f"edit: step {index + 1}, the `find` text occurs {count} "
                    "times. Add surrounding lines so it matches exactly one "
                    "place, or set replace_all. Nothing was changed."
                )

            if step.get("replace_all"):
                source = source.replace(find, replace)
            else:
                source = source.replace(find, replace, 1)
            applied += 1

        self._conversation.suite_source = source

        return self._conversation.submit_guard(
            f"edit: applied {applied} edit{'s' if applied != 1 else ''}."
            " Call submit_suite to run the suite again."
        )


class RunPythonTool:
    """The ``run_python`` tool: a throwaway snippet in the module's environment."""

    schema = _tool(
        "run_python",
        "Execute a throwaway Python snippet in the same environment as your "
        "tests and report its stdout and traceback. With mode='pytest' the "
        "snippet runs under pytest: use this to DEBUG a failing test (paste "
        "the test into a probe and read its exact pytest traceback) or to "
        "check a risky expectation before committing it. Do not use it to "
        "explore the module before writing: exploration banks nothing, a "
        "submitted test does.",
        {
            "code": {
                "type": "string",
                "description": "The snippet to execute. Import the module under test yourself.",
            },
            "mode": {
                "type": "string",
                "enum": ["plain", "pytest"],
                "description": (
                    "'plain' runs the snippet as a script (default), 'pytest' "
                    "runs it as a test file and reports the pytest output."
                ),
            },
        },
        ["code"],
    )

    def __call__(self, code: str = "", mode: str = "plain") -> str:
        """Executes the snippet in a subprocess and reports what it printed.

        Args:
            code: The snippet to execute.
            mode: ``plain`` runs it as a script, ``pytest`` as a test file.

        Returns:
            The snippet's stdout and error, or the launch failure.
        """
        code = code if isinstance(code, str) else str(code)

        if not code.strip():
            return "run_python: pass Python code to execute."

        as_pytest = str(mode).strip().lower() == "pytest"
        label = "pytest" if as_pytest else "probe"

        try:
            if as_pytest:
                # pytest only collects test_*.py, so the scratch file must be
                # named for it; it runs inside the with, where the file is.
                with tempfile.NamedTemporaryFile(
                    mode="w", prefix="test_probe_", suffix=".py", encoding="utf-8"
                ) as handle:
                    handle.write(code)
                    handle.flush()
                    proc = subprocess.run(  # noqa: S603
                        [
                            sys.executable,
                            "-m",
                            "pytest",
                            "-q",
                            "--no-header",
                            "-p",
                            "no:cacheprovider",
                            handle.name,
                        ],
                        capture_output=True,
                        text=True,
                        timeout=_RUN_PYTHON_TIMEOUT,
                        check=False,
                    )
            else:
                proc = subprocess.run(  # noqa: S603
                    [sys.executable, "-c", code],
                    capture_output=True,
                    text=True,
                    timeout=_RUN_PYTHON_TIMEOUT,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            return (
                f"run_python: the snippet ran for {_RUN_PYTHON_TIMEOUT}s "
                "without finishing (timeout)."
            )
        except OSError as error:
            return f"run_python: could not start the probe process: {error}"

        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        parts = [f"{label} exit={proc.returncode}"]

        if out:
            parts.append(f"stdout:\n{out[-_PROBE_OUTPUT_CHARS:]}")

        if err:
            parts.append(f"stderr:\n{err[-_PROBE_OUTPUT_CHARS:]}")

        if not out and not err:
            parts.append("(no output: print() what you want to see)")

        return "\n".join(parts)


class BudgetLeftTool:
    """The ``budget_left`` tool: the conversation's wall-clock budget and speed."""

    schema = _tool(
        "budget_left",
        "Report what is left of this session's wall-clock budget and your"
        " generation speed (output tokens/s): how long you have before the "
        "budget runs out and your unsubmitted work is lost. Call it before "
        "starting anything long (a big suite) to decide how much you can "
        "still afford.",
        {},
        [],
    )

    def __init__(self, conversation: Conversation) -> None:
        """Creates the tool.

        Args:
            conversation: The conversation whose deadline and token rate this
                tool reports.
        """
        self._conversation = conversation

    def __call__(self) -> str:
        """Reports the seconds left of the budget and the generation speed.

        Returns:
            The seconds left and the speed, or that no time limit is configured.
        """
        deadline = self._conversation.deadline

        if deadline is None:
            return f"budget_left: this session has no wall-clock limit; {self._speed_text()}."

        left = deadline - time.monotonic()

        if left <= 0:
            return "budget_left: the budget is used up; submit anything left."

        return f"budget_left: {left:.0f} of the budget's seconds are left; {self._speed_text()}."

    def _speed_text(self) -> str:
        """The conversation's output-token rate as prose.

        Returns:
            The rate with the test-writing hint, or that nothing is measurable
            yet.
        """
        rate = self._conversation.speed

        if rate is None or rate <= 0:
            return "speed unknown (no completed LLM call yet)"

        return (
            f"speed {rate:.0f} output tokens/s so far (~50-100 tokens per test"
            f" function, so about {rate / 75:.2f} test functions/s)"
        )
