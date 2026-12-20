#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the LLM harness: an agentic test-generation loop driven by Pynguin tools."""

from __future__ import annotations

import ast
import contextlib
import copy
import datetime
import importlib
import inspect
import json
import logging
import os
import re
import subprocess  # noqa: S404
import sys
import tempfile
import time
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import pynguin.configuration as config
import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.dynamosaalgorithm import DynaMOSAAlgorithm, GoalsManager
from pynguin.ga.algorithms.llmonlyalgorithm import LLMOnlyAlgorithm
from pynguin.ga.algorithms.llmosalgorithm import describe_failing_tests
from pynguin.ga.algorithms.mosaalgorithm import MOSAAlgorithm
from pynguin.ga.stoppingcondition import MaxSearchTimeStoppingCondition, StoppingCondition
from pynguin.ga.testcasechromosome import TestCaseChromosome
from pynguin.large_language_model.llmagent import (
    get_context_tool_instructions,
    get_importable_module_path,
    get_module_path,
    get_visibility_instructions,
)
from pynguin.large_language_model.llmtestcasehandler import (
    LLMGeneration,
    track_statement_ratio,
)
from pynguin.large_language_model.parsing.deserializer import (
    ParseStatus,
    deserialize_code_to_testcases,
    format_statement_drops,
)
from pynguin.large_language_model.prompts.harnessprompt import HarnessPrompt
from pynguin.large_language_model.tools import ModuleContextTools
from pynguin.utils.report import (
    CoverageEntry,
    CoverageReport,
    LineAnnotation,
    get_coverage_report,
    record_coverage_report,
)
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pynguin.ga.computations as ff
    import pynguin.ga.testsuitechromosome as tsc
    import pynguin.testcase.testcase as tc
    from pynguin.ga.algorithms.abstractmosaalgorithm import AbstractMOSAAlgorithm
    from pynguin.ga.algorithms.archive import CoverageArchive
    from pynguin.ga.chromosomefactory import ChromosomeFactory

_logger = logging.getLogger(__name__)

# The searches the harness can run on its own population: MOSA ranks against the
# archive's uncovered goals, DynaMOSA selects them dynamically; both over the
# shared archive, which is what makes a later submission blend with the search's
# tests.  MIO and the suite-level algorithms need machinery the harness does not
# share, so they are not offered.
_HARNESS_SEARCHES = (config.Algorithm.MOSA, config.Algorithm.DYNAMOSA)

#: Consecutive finish attempts the guard refuses before it accepts the end of the
#: session: a weak model insists on ending, and refusing again only burns turns.
_MAX_GUARD_REFUSALS = 2

#: Finish attempts without any measured work between them that a session with
#: zero submissions must survive before the guard accepts the end.  An answer
#: that claims completion is not evidence (a coding agent's reviewer judges the
#: tool results, not the claim); measured: a 27b model quit after 2 refusals
#: with 41 of its 60 turns unspent and nothing submitted.
_MAX_EMPTY_SESSION_REFUSALS = 5

#: Suite edits after which the edit tools press the model to run them: a model
#: that only edits never learns what its tests do (measured: 20 replace_test
#: calls, 0 submits, an empty archive at the turn bound).
_UNRUN_EDIT_NUDGE = 3

#: Consecutive announcement-style endings ("I'll now write the tests...") the
#: guard sends back without counting them as finish attempts: the model was not
#: trying to end, it forgot to act; after this many it is treated as an end.
_MAX_ANNOUNCEMENT_REFUSALS = 2

#: A plain answer that reads like an announcement rather than a completion claim.
_ANNOUNCEMENT_RE = re.compile(
    r"\b(i'?ll|i will|let me|now i|now let|time to|first,? i|next i)\b", re.IGNORECASE
)


def search_deadline(stopping_conditions: Iterable[StoppingCondition]) -> float | None:
    """The ``time.monotonic`` point the search time budget runs out at.

    Args:
        stopping_conditions: The stopping conditions of the search.

    Returns:
        The deadline of the maximum search time, or *None* when no such stopping
        condition is configured.
    """
    for stopping_condition in stopping_conditions:
        if isinstance(stopping_condition, MaxSearchTimeStoppingCondition):
            return (
                time.monotonic() + stopping_condition.limit() - stopping_condition.current_value()
            )
    return None


def _pytest_outcomes(output: str) -> dict[str, str]:
    """The per-test outcome lines of a ``pytest -q -rA`` run's output.

    The ``-rA`` short summary writes one ``STATUS path::name`` line per test.
    The bare name (after the last ``::``) keys the dict: the suite file's name
    is noise for a model that knows its own test names.  Repeated statuses of
    one name (a flaky re-run) keep the worst one, PASSED last wins over PASSED.

    Args:
        output: The captured pytest output.

    Returns:
        ``{test name: status}``, empty when the run collected nothing.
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


def _test_function_span(source: str, name: str) -> tuple[int, int] | None:
    """The line span of one module-level function of a suite source.

    Args:
        source: The suite source code.
        name: The function name to locate.

    Returns:
        The ``(first, last)`` 1-based lines of the function including its
        decorators, or None when it does not parse or is not there.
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


def _replace_function_body(source: str, name: str, code: str) -> str | None:
    """Replaces one module-level function of a suite source with new code.

    Args:
        source: The suite source code.
        name: The function to replace; it must exist in the source.
        code: The source of the replacement function (a full ``def name(...)``).

    Returns:
        The new suite source, or None when the replacement does not parse as a
        function with the same name.
    """
    span = _test_function_span(source, name)
    if span is None:
        return None
    replacement = code.strip("\n")
    try:
        tree = ast.parse(replacement)
    except SyntaxError:
        return None
    if not any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body):
        return None
    lines = source.splitlines(keepends=True)
    first, last = span
    return "".join(lines[: first - 1]) + replacement + "\n" + "".join(lines[last:])


def _delete_function(source: str, name: str) -> str | None:
    """Deletes one module-level function of a suite source.

    Args:
        source: The suite source code.
        name: The function to delete.

    Returns:
        The new suite source, or None when the source does not parse or the
        function is not there.
    """
    span = _test_function_span(source, name)
    if span is None:
        return None
    lines = source.splitlines(keepends=True)
    first, last = span
    return "".join(lines[: first - 1]) + "".join(lines[last:])


_PRELUDE_KINDS = ast.ClassDef | ast.FunctionDef | ast.Assign | ast.AnnAssign


def _empty_tests_note(source: str, kept: int) -> str:
    """Warns about suite tests that deserialised to nothing.

    The deserialiser drops a test function whose body it cannot represent: an
    ``@pytest.mark.parametrize`` function parses, but every statement is
    dropped, so only the test-case count reveals the loss. When fewer test
    cases came out than the source defines, this names the decorated tests (the
    known culprit) and gives the plain-loop rewrite, so "Ran N test functions"
    with no coverage gain is not silently misread.

    Args:
        source: The suite source that was deserialised.
        kept: How many test cases the deserialiser produced.

    Returns:
        The note for the tool result, or '' when nothing is missing.
    """
    try:
        module = ast.parse(source)
    except SyntaxError:
        return ""
    tests = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]
    missing = len(tests) - kept
    if missing <= 0:
        return ""
    decorated = [node.name for node in tests if node.decorator_list]
    named = f" ({', '.join(decorated[:missing])})" if decorated else ""
    return (
        f"Warning: {missing} of your {len(tests)} test functions deserialised to"
        f" nothing and ran no statements{named}. A decorated test such as"
        " `@pytest.mark.parametrize` is deserialised as empty; rewrite it as a"
        " plain `def test_...()` that loops over its inputs."
    )


def _inline_module_preamble(source: str) -> str:
    """Copies the module-level definitions of a suite into every test function.

    The deserialiser reads each ``test_`` function in isolation: a module-level
    fake class or helper function -- the very idiom with which an agent covers
    hardware-bound modules (subclass the SUT, drive it with fakes) -- is gone
    by the time the test runs, and the test degrades to its uncovered-name
    leftovers.  Inlining the preamble as the first statements of each test
    body keeps that idiom alive through deserialisation, execution, and the
    exported suite (the deserialiser turns nested classes into dynamic
    ``type(...)`` assignments and keeps the rest verbatim).

    Imports stay out: the deserialiser hoists the module imports a function
    references on its own.  Anything that does not parse is returned as-is for
    the deserialiser to report.

    Args:
        source: The suite source code.

    Returns:
        The source with the preamble (classes, helper functions, constants)
        repeated at the top of every test function, or the input unchanged
        when there is no preamble to move.
    """
    try:
        module = ast.parse(source)
    except SyntaxError:
        return source
    prelude = [
        node
        for node in module.body
        if isinstance(node, _PRELUDE_KINDS)
        and not (isinstance(node, ast.FunctionDef) and node.name.startswith("test_"))
    ]
    tests = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]
    if not prelude or not tests:
        return source
    prelude = [copy.deepcopy(node) for node in prelude]
    for node in prelude:
        # A module-level decorator (``@pytest.fixture``) wraps the function into
        # an object that is not callable inside a test body; in the copy the
        # definition is what the test needs, so drop the decorators.
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    for test in tests:
        body = list(test.body)
        start = 0
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            start = 1  # keep the docstring first
        test.body = [*body[:start], *copy.deepcopy(prelude), *body[start:]]
    ast.fix_missing_locations(module)
    return ast.unparse(module)


def _render_archive_source(solutions: Iterable[Any]) -> str:
    """Renders archive chromosomes back into one suite source.

    The search's tests have no source in the conversation; this turns what the
    archive kept into editable source again (imports first, then the test
    functions), which is what re-synchronises the harness suite string after a
    search.

    Args:
        solutions: The archive's chromosomes, in archive order.

    Returns:
        A suite source: the union of the tests' imports, then one function per
        test. May be empty when there are no solutions.
    """
    imports: list[str] = []
    bodies: list[str] = []
    for index, solution in enumerate(solutions):
        test_case = solution.test_case
        for import_code in test_case.external_imports:
            if import_code not in imports:
                imports.append(import_code)
        bodies.append(test_case.to_test_function(index).code.strip())
    if not bodies:
        return ""
    header = "\n".join(imports)
    return f"{header}\n\n" + "\n\n".join(bodies) if header else "\n\n".join(bodies)


_BLOCK_FENCE = re.compile(r"^[ \t]*```[ \t]*[A-Za-z0-9_+-]*[ \t]*$", re.MULTILINE)


def _final_block(text: str) -> str | None:
    """The last fenced code block of an answer, when nothing follows it.

    The harness writes suites from the answer's prose (``write_suite`` commits
    what the model just wrote), so a block only counts as the suite when it is
    the LAST thing in the answer: a block the model then comments on was
    illustrative, not meant to be stored.  A block left OPEN is the answer of
    a stream cut off mid generation: its text is what the model was writing,
    so it counts too (the banked half-suite, see ``use_backup``).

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


def _harness_tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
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
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


class _EmbeddedSearchMixin:
    """Shared bootstrap for the searches the harness runs on its own archive.

    Mixed in before a MOSA/DynaMOSA algorithm class, whose public wiring the
    harness performs with the shared components (executor, archive, factory, ...).
    The population starts from the harness archive so the search evolves the tests
    the model has already contributed; random chromosomes fill the rest.
    """

    if TYPE_CHECKING:
        _archive: CoverageArchive
        _chromosome_factory: ChromosomeFactory
        _population: list[TestCaseChromosome]

    def bootstrap(self) -> None:
        """Seeds the initial population from the archive solutions."""
        self._population = [chromosome.clone() for chromosome in self._archive.solutions]
        while len(self._population) < config.configuration.search_algorithm.population:
            self._population.append(self._chromosome_factory.get_chromosome())


class _EmbeddedMOSA(_EmbeddedSearchMixin, MOSAAlgorithm):
    """MOSA over the harness's population and archive."""


class _EmbeddedDynaMOSA(_EmbeddedSearchMixin, DynaMOSAAlgorithm):
    """DynaMOSA over the harness's population and archive."""

    def bootstrap(self) -> None:
        """Seeds the population and sets up the dynamic goal selection."""
        super().bootstrap()
        self._goals_manager = GoalsManager(
            self._test_case_fitness_functions,
            self._archive,
            self._executor.subject_properties,
        )
        self._goals_manager.update(self._population)
        fronts = self._ranking_function.compute_ranking_assignment(
            self._population, self._goals_manager.current_goals
        )
        self._init_speciation(fronts)


_EMBEDDED_SEARCHES: dict[config.Algorithm, type] = {
    config.Algorithm.MOSA: _EmbeddedMOSA,
    config.Algorithm.DYNAMOSA: _EmbeddedDynaMOSA,
}


class LLMHarnessAlgorithm(LLMOnlyAlgorithm):
    """Drives an LLM as an agentic test-generation harness.

    One persistent conversation spans the whole generation: the model reads the
    module through the context tools, probes the API with throwaway snippets, and
    maintains its test suite as a source string it writes whole (``write_suite``)
    or edits function by function (``replace_test``, ``edit``) and runs through
    ``submit_suite``, with the
    failures and the coverage gain reported back into the conversation.  When
    ``large_language_model.harness_search`` is set, a genetic search can mutate
    the archive's tests; its result is rendered back into the suite source.  The
    conversation ends when the model answers without calling a tool (accepted by
    the finish guard once the goals are covered or nothing can be gained), or
    when the turn or search budget is used up; the suite is whatever the archive
    kept from all submissions and search generations.
    """

    _logger = logging.getLogger(__name__)

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        self._search: Any | None = None
        self._search_kind: config.Algorithm | None = None
        self._submissions = 0
        self._search_calls = 0
        # Suite edits since the last measured run (submit or search): the edit
        # tools nudge past a bound, and a session that ends with a nonzero
        # count gets one last safety run of the suite.
        self._unrun_edits = 0
        # How many finish attempts the guard refused since the model last worked;
        # after _MAX_GUARD_REFUSALS more attempts it accepts the end.
        self._guard_refusals = 0
        # How many announcement-style endings ("I'll now write...") the guard was
        # sent back without a refusal count; further ones count normally.
        self._announce_refusals = 0
        # The model's test suite as source code: the single view the edit tools
        # work on. It is only deserialised and executed by submit_suite, and it
        # is re-rendered from the archive after a search.
        self._suite_source = ""
        # The text of the model's last answer that was cut off mid suite block
        # (output cap or dead stream), offered back through ``use_backup``.
        self._backup = ""
        self._backups_banked = 0
        self._backups_taken = 0
        # Consecutive write_suite calls whose answer held no block: from the
        # second one the refusal points at replace_test, the escape from an
        # announce-loop (measured r14: 48 pure announcements, 9b stuck).
        self._empty_commit_streak = 0
        # The time.monotonic point the search budget runs out at (None: no cap).
        self._deadline: float | None = None
        # pytest mode (``harness_pytest``): the scratch folder the suite is
        # written to and run in (None until the first submit), how many pytest
        # runs happened, and the last run's outcome for the summary prose.
        self._pytest_dir: Path | None = None
        self._pytest_runs = 0
        self._last_pytest: dict[str, Any] | None = None
        # pytest mode: the source the export writes verbatim (set on every
        # submit; read by generator.finalize_generation_result).
        self.raw_export_source: str | None = None

    # ------------------------------------------------------------------
    # The search main loop
    # ------------------------------------------------------------------

    def generate_tests(self) -> tsc.TestSuiteChromosome:  # noqa: D102
        self.before_search_start()
        self._deadline = search_deadline(getattr(self, "_stopping_conditions", ()))
        self.model.set_search_deadline(self._deadline)
        self._number_of_goals = len(self._test_case_fitness_functions)
        stat.set_output_variable_for_runtime_variable(RuntimeVariable.Goals, self._number_of_goals)
        self._reset_llm_statistics()
        self.before_first_search_iteration(self.create_test_suite(self._archive.solutions))
        try:
            self._run_conversation()
        finally:
            if hasattr(self.model, "cancel_all"):
                self.model.cancel_all()
        self._final_safety_run()
        stat.track_output_variable(RuntimeVariable.LLMOnlyIterations, self._iterations)
        return self._finalize_generation()

    def _finalize_generation(self) -> tsc.TestSuiteChromosome:
        """Exports the archive's solutions, plus the last submission's failing tests.

        With ``large_language_model.harness_export_failing``, the tests that raised
        in the last executed submission join the exported suite: like the search
        algorithms' failing tests they are truncated at the statement that raised
        and exported with ``@pytest.mark.xfail(strict=True)``, so the executed
        prefix still counts for coverage. An agent writing its suite with pytest
        gets exactly that: coverage.py counts the lines a failing test executed.
        Without the option (default), only clean tests are exported.

        Returns:
            The final test-suite chromosome.
        """
        self.after_search_finish()
        population = list(self._archive.solutions)
        if config.configuration.large_language_model.harness_export_failing:
            population.extend(f.clone() for f in self._last_failures if f.size() > 0)
        return self.create_test_suite(population)

    def _final_safety_run(self) -> None:
        """Runs the suite one last time when the session ends on unrun edits.

        A model can edit its suite until the turn budget runs out without ever
        calling submit_suite (measured: 20 edit calls, 0 submits, an empty
        archive exported).  Whatever it wrote is still the best candidate suite
        the run has, so it gets measured once: executing is the harness's job,
        and the archive keeps only what actually covers goals.
        """
        if not self._unrun_edits or not _test_function_names(self._suite_source):
            return
        self._logger.info(
            "The conversation ended with %d unrun suite edits; running the"
            " suite once before finalising.",
            self._unrun_edits,
        )
        try:
            self._tool_submit_suite({})
        except Exception:  # noqa: BLE001
            self._logger.warning("The final safety run failed", exc_info=True)

    def _run_conversation(self) -> None:
        """Opens the harness conversation and lets the model drive it."""
        llm_config = config.configuration.large_language_model
        prompt = HarnessPrompt(
            module_name=config.configuration.module_name,
            module_path=get_importable_module_path(),
            tool_instructions=get_context_tool_instructions(),
            search_instructions=self._search_instructions(),
            session_info=self._session_info(),
            visibility_instructions=get_visibility_instructions(),
            harness_pytest=llm_config.harness_pytest,
        )
        candidate = ModuleContextTools.for_module_under_test()
        toolkit: ModuleContextTools | None = candidate if candidate.available else None
        handlers: dict[str, Any] = {
            "submit_suite": self._tool_submit_suite,
            "write_suite": self._tool_write_suite,
            "use_backup": self._tool_use_backup,
            "read_suite": self._tool_read_suite,
            "replace_test": self._tool_replace_test,
            "edit": self._tool_edit,
            "run_python": self._tool_run_python,
            "budget_left": self._tool_budget_left,
        }
        schemas = self._harness_tool_schemas()
        if llm_config.harness_search is not None:
            handlers["run_search"] = self._tool_run_search
        _logger.info(
            "Starting the LLM harness conversation (%d tools, search: %s).",
            len(schemas),
            llm_config.harness_search,
        )
        self.model.run_harness(
            prompt.render_request(),
            prompt,
            toolkit,
            schemas,
            handlers,
            finish_guard=self._finish_guard,
            max_turns=llm_config.harness_max_turns,
            suite_is_empty=lambda: not self._suite_source.strip(),
            on_truncated_output=self._bank_backup,
        )

    # ------------------------------------------------------------------
    # Tool schemas and instructions
    # ------------------------------------------------------------------

    def _default_search(self) -> config.Algorithm:
        """The configured default search algorithm, clamped to what is runnable.

        Returns:
            ``large_language_model.harness_search``, or MOSA when it names something
            the harness cannot run in place.
        """
        default = config.configuration.large_language_model.harness_search
        if default not in _HARNESS_SEARCHES:
            self._logger.warning(
                "harness_search=%s cannot be run by the harness; defaulting to MOSA.",
                default,
            )
            return config.Algorithm.MOSA
        return default

    def _harness_tool_schemas(self) -> list[dict]:
        """The OpenAI schemas of the harness tools for the current configuration.

        Returns:
            ``submit_suite``, the edit tools (``write_suite``, ``use_backup``,
            ``replace_test``, ``edit``, ``read_suite``), ``run_python``,
            ``budget_left``, plus ``run_search`` when
            ``large_language_model.harness_search`` is set.
        """
        llm_config = config.configuration.large_language_model
        pytest_mode = llm_config.harness_pytest
        schemas = [
            _harness_tool(
                "submit_suite",
                (
                    "Run your stored test suite with real pytest and coverage.py:"
                    " every test function of the file runs exactly as pytest runs"
                    " it (fixtures, parametrize, mocks all work) and the report"
                    " gives each test's PASSED/FAILED status, the module's"
                    " coverage percent, and the full failure tracebacks. Write"
                    " or change the source first (write_suite, replace_test,"
                    " `edit`); submit again after every few edits: only submitted"
                    " tests score, and the coverage this tool reports is exactly"
                    " the coverage your suite is scored on."
                    if pytest_mode
                    else "Run your stored test suite: Pynguin deserialises the current"
                    " suite source, executes every test, records the working ones and"
                    " reports how many goals and how much coverage the suite now"
                    " reaches, plus the exact error of every test that failed and"
                    " every statement deserialisation dropped with its reason (fix"
                    " those shapes: a dropped statement earns no coverage). Write"
                    " or change the source first (write_suite, replace_test, `edit`);"
                    " submit again after every few edits: only submitted tests"
                    " survive the session's deadline."
                ),
                {},
                [],
            ),
            _harness_tool(
                "write_suite",
                "Commit the test suite you wrote in your message: end this"
                " message with one ```python block holding the whole suite (the"
                " imports and every test_ function) and call write_suite with no"
                " arguments. This overwrites your suite with that block (prefer"
                " replace_test or `edit` to change one test of an existing"
                " suite). The source is stored, not run: call submit_suite to"
                " measure it, or pass run=true to write and run in one call.",
                {
                    "run": {
                        "type": "boolean",
                        "description": (
                            "True runs the suite right away (like submit_suite)"
                            " and answers with its coverage report; the default"
                            " false only stores it."
                        ),
                    }
                },
                [],
            ),
            _harness_tool(
                "use_backup",
                "Take the suite text Pynguin banked when your last answer was"
                " cut off at the output limit, instead of writing it again: with"
                " mode='append' (default) it joins your current suite, with"
                " mode='overwrite' it replaces it. The text may end mid"
                " statement: fix that with `edit`, then submit_suite.",
                {
                    "mode": {
                        "type": "string",
                        "enum": ["append", "overwrite"],
                        "description": (
                            "How the banked text joins your suite; default"
                            " append."
                        ),
                    }
                },
                [],
            ),
            _harness_tool(
                "read_suite",
                "Read your current test suite source: its imports and test"
                " functions, as you last wrote it, with line numbers. Also shows"
                " which functions ran cleanly at the last submit_suite.",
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
            ),
            _harness_tool(
                "replace_test",
                "Replace one test function of your suite, or add one (a name not"
                " in the suite yet is appended). Give the full new function,"
                " starting with `def <name>(...)`. This is how you fix a failing"
                " test: replace only that function, not the whole suite.",
                {
                    "name": {
                        "type": "string",
                        "description": "The test function to replace or add.",
                    },
                    "code": {
                        "type": "string",
                        "description": (
                            "The full function source, inside a ```python block or plain code."
                        ),
                    },
                    "delete": {
                        "type": "boolean",
                        "description": ("True deletes the function instead of replacing it."),
                    },
                },
                ["name"],
            ),
            _harness_tool(
                "edit",
                "Find and replace exact text in your suite source: for imports,"
                " constants, or a change inside a test function. Send a list of"
                " edits, applied in order; each `find` must match exactly (add"
                " context if it does not), unless replace_all makes it replace"
                " every occurrence. This cannot silently rewrite the wrong test.",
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
                                        "True replaces every occurrence of `find`,"
                                        " not just a unique one."
                                    ),
                                },
                            },
                            "required": ["find", "replace"],
                        },
                        "description": "The edits to apply to the suite source, in order.",
                    }
                },
                ["edits"],
            ),
            _harness_tool(
                "run_python",
                "Execute a throwaway Python snippet in the same environment as"
                " your tests and report its stdout and traceback. If the snippet"
                " defines test_ functions it is run under pytest instead: use"
                " this to DEBUG a failing test -- paste the test into a probe"
                " and read its exact pytest traceback -- or to check a risky"
                " expectation before committing it. Do not use it to explore the"
                " module before writing: exploration banks nothing, a submitted"
                " test does.",
                {
                    "code": {
                        "type": "string",
                        "description": (
                            "The snippet to execute, inside a ```python block or"
                            " plain code. Import the module under test yourself."
                        ),
                    }
                },
                ["code"],
            ),
            _harness_tool(
                "budget_left",
                "Report what is left of this session's wall-clock budget and your"
                " generation speed (output tokens/s): how long you have before"
                " the budget runs out and your unsubmitted work is lost. Call it"
                " before starting anything long (a big suite, a search) to decide"
                " how much you can still afford.",
                {},
                [],
            ),
        ]
        if llm_config.harness_search is not None:
            names = " or ".join(algorithm.value for algorithm in _HARNESS_SEARCHES)
            schemas.insert(
                1,
                _harness_tool(
                    "run_search",
                    "Let a genetic search mutate and recombine the tests that ran"
                    " at your last submit_suite, for a number of generations, and"
                    " report the coverage it gained. Useful when your own edits"
                    " stop finding new coverage. The search's improved tests are"
                    " written back into your suite source: read_suite shows them"
                    " and you can edit them like your own.",
                    {
                        "generations": {
                            "type": "integer",
                            "description": (
                                f"How many generations to run (default and maximum"
                                f" {llm_config.harness_search_generations})."
                            ),
                        },
                        "algorithm": {
                            "type": "string",
                            "enum": [algorithm.value for algorithm in _HARNESS_SEARCHES],
                            "description": (
                                f"Which search ({names}); default"
                                f" {self._default_search().value}. MOSA keeps a fixed"
                                " goal set, DYNAMOSA unfolds goals as tests cover"
                                " them."
                            ),
                        },
                    },
                    [],
                ),
            )
        return schemas

    def _search_instructions(self) -> str:
        """The cross-tool rules for the system prompt.

        The tools and their arguments are described by the schemas sent with every
        turn; this only adds the discipline the schemas cannot express: submit as
        you go, check the budget before anything long, use the search at a
        plateau.

        Returns:
            The instructions.
        """
        lines = [
            "Harness tools: Pynguin runs them and answers in this conversation (see"
            " their schemas). Your test suite is a source file you own: write it as"
            " a ```python block at the end of a message and commit it with"
            " `write_suite` (no arguments; `run=true` measures it right away),"
            " change one test of it with `replace_test` or `edit`,"
            " and run it with `submit_suite`. Rules that govern them:",
            "- Do the work with tool calls, not with prose: describing the tests"
            " you plan to write does nothing, write them as a ```python block and"
            " commit them with `write_suite`, or add one with"
            " `replace_test(name=..., code=...)`, in this turn.",
            "- Use `run_python(code=...)` to DEBUG, not to explore: it runs a"
            " throwaway snippet and shows its output and traceback, so use it"
            " when a test fails and you cannot tell from the error what the"
            " callable did. Write the test first: a wrong guess is cheap, you"
            " see the error, probe the one thing the error asks about, then"
            " fix the test with `replace_test`. Probing many callables before"
            " writing anything banks nothing.",
            "- Run the suite as you go instead of saving tests for the end: the"
            " session ends at a hard deadline and only submitted tests survive."
            " A failing test costs nothing but the fix, and `replace_test` fixes"
            " one function without rewriting the suite.",
            "- Grow the suite one or two tests at a time: the submit result"
            " names what EACH test gained, so add a test, resubmit, and build"
            " on the ones that cover new goals while rewriting the ones that"
            " cover nothing new.",
            "- Before writing a big suite or running a search, check"
            " `budget_left` (it also reports your generation speed) and size the"
            " work to what is still affordable.",
        ]
        if config.configuration.large_language_model.harness_search is not None:
            lines.append(
                "- Call `run_search` when your own tests stop finding new"
                " coverage; its improved tests are written back into your suite"
                " source (read_suite shows them), then aim your next tests at"
                " what it left uncovered."
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Tool handlers
    # ------------------------------------------------------------------

    def _tool_submit_suite(self, arguments: dict) -> str:
        """Runs the ``submit_suite`` tool: run the suite source, measure, report back.

        Args:
            arguments: Unused JSON-decoded tool arguments.

        Returns:
            The result message for the model.
        """
        return self._run_suite()

    def _tool_write_suite(self, arguments: dict) -> str:
        """Runs the ``write_suite`` tool: commit the whole suite source in one call.

        The suite-level counterpart of ``replace_test`` (one function): one call
        replaces the entire source, the way an agent writes a whole file. The
        suite travels in the answer's prose (a ```python block ending the
        message) and this call commits it, so a long suite costs generation
        tokens once, not twice; an explicit ``code`` argument still works (it
        is what a plain answer's suite is routed through). The source is only
        stored, so a model that writes a broken file learns it from the next
        ``submit_suite`` rather than from a refusal here; with ``run`` it gets
        that measurement immediately (write + run in one turn).

        Args:
            arguments: The JSON-decoded tool arguments: optional ``code``,
                optional ``run``, and the answer text the loop injects under
                ``__answer__`` (see :meth:`_HarnessToolState.serve`).

        Returns:
            The result message for the model, the submit report when ``run``.
        """
        raw = arguments.get("code")
        if isinstance(raw, str) and raw.strip():
            code = self.model.extract_python_code_from_llm_output(raw)
        else:
            # Commit mode: the suite is the last block of the answer, kept as
            # written -- a cut-off block is stored too, its parse error is the
            # feedback that tells the model where to continue.
            code = _final_block(str(arguments.get("__answer__") or "")) or ""
        if not code.strip():
            self._empty_commit_streak += 1
            extra = ""
            if self._empty_commit_streak >= 2:
                extra = (
                    " You have now tried this twice without writing the block. Do"
                    " it differently: add the tests one function at a time with"
                    " replace_test(name=..., code=...), which takes the function"
                    " source as an argument -- no code block needed -- then call"
                    " submit_suite."
                )
            return (
                "write_suite: nothing to commit -- your message held no"
                " ```python block. Put the FULL suite source (imports and every"
                " test_ function) in one ```python block at the END of THIS"
                " message and call write_suite again, or pass the source as the"
                " code= argument. A message that only announces the tests"
                " commits nothing." + extra
            )
        self._empty_commit_streak = 0
        self._suite_source = code
        if arguments.get("run"):
            return self._run_suite()
        return self._measured_later(
            f"write_suite: your suite source now holds"
            f" {len(_test_function_names(code))} test functions. Call"
            " submit_suite to run them."
        )

    def _bank_backup(self, text: str) -> bool:
        """Keeps the suite text of an answer that was cut off mid generation.

        Called by the agent loop when a streamed turn ended at the output cap
        (or on a dead stream) with the partial answer: when it ends with a code
        block -- one the model was still writing -- the block text is banked as
        the backup, offered back through ``use_backup``. Prose-only cut-offs
        bank nothing: there is no suite in them.

        Args:
            text: The partial answer text.

        Returns:
            True if a block was banked (the loop then says so in its notice).
        """
        block = _final_block(text or "")
        if not block or not block.strip():
            return False
        self._backup = block
        self._backups_banked += 1
        return True

    def _tool_use_backup(self, arguments: dict) -> str:
        """Runs the ``use_backup`` tool: take the text banked from a cut-off answer.

        Plain string concatenation, no parsing: the banked text may end mid
        statement, and the model fixing that half-written test with ``edit``
        is cheaper than regenerating the whole block.

        Args:
            arguments: The JSON-decoded tool arguments (``mode``: ``append``
                onto the current suite, the default, or ``overwrite``).

        Returns:
            The result message for the model.
        """
        if not self._backup.strip():
            return (
                "use_backup: nothing is banked. The backup holds the suite text"
                " of an answer cut off at the output limit; keep writing instead."
            )
        mode = str(arguments.get("mode") or "append").strip().lower()
        self._backups_taken += 1
        if mode == "overwrite":
            self._suite_source = self._backup
            total = len(_test_function_names(self._suite_source))
            return self._measured_later(
                f"use_backup: your suite source is now the banked text"
                f" ({len(self._backup.splitlines())} lines,"
                f" {total} test functions). Fix its cut-off end with `edit`,"
                " then call submit_suite to run it."
            )
        joiner = (
            ""
            if not self._suite_source or self._suite_source.endswith("\n\n")
            else ("\n" if self._suite_source.endswith("\n") else "\n\n")
        )
        self._suite_source = f"{self._suite_source}{joiner}{self._backup.strip()}\n"
        total = len(_test_function_names(self._suite_source))
        return self._measured_later(
            f"use_backup: the banked text is appended to your suite"
            f" ({total} test functions). Fix its cut-off end with `edit`,"
            " then call submit_suite to run it."
        )

    def _run_suite(self) -> str:
        """Runs, records and reports the current suite source (the submit half).

        ``submit_suite`` calls this directly; ``write_suite`` with ``run`` calls
        it right after storing the source.

        Returns:
            The per-test and coverage report for the model.
        """
        if config.configuration.large_language_model.harness_pytest:
            return self._run_suite_pytest()
        python_code = self._suite_source
        if not python_code.strip():
            return (
                "submit_suite: your suite is empty. Write it with write_suite"
                " first."
            )
        result = deserialize_code_to_testcases(
            _inline_module_preamble(python_code),
            test_cluster=self._test_cluster,
            create_assertions=True,
        )
        if result.status is ParseStatus.UNPARSEABLE:
            return (
                "submit_suite: your suite source does not parse as Python, nothing"
                " was run. Fix the syntax (indentation, unterminated"
                " brackets/strings) with `edit` or replace_test and submit"
                " again."
            )
        if not result.test_cases:
            return (
                "submit_suite: no test functions found in your suite. Define"
                " module-level functions named test_<name> (add one with"
                " replace_test) and submit again."
            )
        track_statement_ratio(result)
        chromosomes = [self._chromosome_for_test_case(test_case) for test_case in result.test_cases]
        self._submissions += 1
        self._unrun_edits = 0
        # Back to work: the model may try to end again and get refused again.
        self._guard_refusals = 0
        self._announce_refusals = 0
        # The goals covered before this submission: a test's own value is the
        # goals IT covers that were not covered yet, which the per-test report
        # of the result below tells the model.
        goals_before = set(self._archive.covered_goals)
        # response=None: a failing submission is not repaired in the background, the
        # model sees the failures in this tool result and fixes them itself.
        self._integrate(LLMGeneration(chromosomes=chromosomes))
        self._refresh_coverage_snapshot()

        failures = {id(chromosome) for chromosome in self._last_failures}
        ran_cleanly = len(chromosomes) - len(failures)
        parts = [
            f"Ran {len(chromosomes)} test functions from your suite"
            f" ({ran_cleanly} ran cleanly; the archive keeps"
            f" {len(self._archive.solutions)})."
        ]
        parts.append(
            self._per_test_report(chromosomes, result.test_names, goals_before, failures)
        )
        note = _empty_tests_note(python_code, len(result.test_cases))
        if note:
            parts.append(note)
        drop_feedback = format_statement_drops(result.statement_drops)
        if drop_feedback:
            parts.append(drop_feedback)
        parts.append(self._coverage_summary())
        if self._last_failures:
            parts.append(
                "Fix each failing test with replace_test(name, code): the"
                " function's source is below with its exact error."
            )
            parts.extend(describe_failing_tests(self._last_failures))
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # pytest mode (``large_language_model.harness_pytest``)
    # ------------------------------------------------------------------

    def _run_suite_pytest(self) -> str:
        """Runs, measures and reports the suite source with real pytest (submit half).

        The suite is written verbatim to ``test_case_output.output_path`` (the
        folder the benchmark scores, so the exported suite is the submitted one)
        and executed in a subprocess under coverage.py, the way the study's
        ``measure_coverage`` scores it: the model optimises the metric it is
        scored on, and every pytest shape (fixtures, ``parametrize``, mocks,
        module-level fakes) works because nothing is deserialised.

        Returns:
            The per-test and coverage report for the model.
        """
        python_code = self._suite_source
        if not python_code.strip():
            return (
                "submit_suite: your suite is empty. Write it with write_suite"
                " first."
            )
        tests_dir = Path(config.configuration.test_case_output.output_path)
        tests_dir.mkdir(parents=True, exist_ok=True)
        module_alias_part = config.configuration.module_name.rsplit(".", 1)[-1]
        suite_file = tests_dir / f"test_{module_alias_part}.py"
        suite_file.write_text(python_code, encoding="utf-8")
        self.raw_export_source = python_code
        self._pytest_dir = tests_dir
        self._pytest_runs += 1
        self._submissions += 1
        self._unrun_edits = 0
        self._guard_refusals = 0
        self._announce_refusals = 0

        run = self._exec_pytest(tests_dir, suite_file)
        self._last_pytest = run
        self._refresh_coverage_snapshot_pytest(run)
        return self._pytest_report(python_code, run)

    def _exec_pytest(self, tests_dir: Path, suite_file: Path) -> dict[str, Any]:
        """Runs the suite file under coverage.py and parses its pytest outcome.

        ``--include`` restricts coverage to the module's source file, exactly as
        the benchmark's scoring does, so the percent the model sees is the
        percent in ``report.json``.  The subprocess gets the pynguin process's
        ``sys.path`` through ``PYTHONPATH``: in the pynguin run the SUT is
        importable through the instrumented loader's path entries, and the
        pytest subprocess must resolve the same module.

        Args:
            tests_dir: The folder to run pytest in (holds the suite file).
            suite_file: The suite file to run.

        Returns:
            A dict with the exit code, coverage percent, per-test outcome
            lines, and the tail of the pytest output.
        """
        module_source = ""
        with contextlib.suppress(Exception):
            source_path = get_module_path()
            if source_path.is_file():
                module_source = str(source_path)
        env = dict(os.environ)
        joined = os.pathsep.join(sys.path)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{existing}{os.pathsep}{joined}" if existing else joined
        command = [sys.executable, "-m", "coverage", "run", "--data-file", ".coverage.harness"]
        if module_source:
            command += ["--include", module_source]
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
        timeout = self._pytest_timeout()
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
        percent = self._coverage_percent(tests_dir)
        outcomes = _pytest_outcomes(output)
        return {
            "exit": exit_code,
            "percent": percent,
            "outcomes": outcomes,
            "output": output,
        }

    def _pytest_timeout(self) -> int:
        """The seconds a single submit's pytest run may take.

        A hanging test would otherwise sit on the session's remaining budget:
        the bound follows the deadline, with enough slack to still finish a run
        the scoring harness itself would let run unbounded.

        Returns:
            The subprocess timeout in seconds.
        """
        if self._deadline is None:
            return 300
        return int(max(30, min(300, self._deadline - time.monotonic() + 30)))

    @staticmethod
    def _coverage_percent(tests_dir: Path) -> float:
        """The module's coverage percent of the last ``coverage run`` in the folder."""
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
                timeout=60,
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
        if summary.get("num_statements"):
            return float(summary["percent_covered_display"])
        return 0.0

    def _refresh_coverage_snapshot_pytest(self, run: dict[str, Any]) -> None:
        """Records the pytest run's coverage.py result as the context tools' snapshot.

        The instrumented executor is not involved in pytest mode (the tests run
        in a subprocess), so the report is rebuilt from the ``coverage json``
        output: one line annotation per statement coverage.py saw.  Branch
        outcomes are not in that file, so the hint prose falls back to the
        never-executed-lines diagnosis.
        """
        try:
            module = importlib.import_module(config.configuration.module_name)
            source = inspect.getsourcelines(module)[0]
            json_file = (self._pytest_dir or Path.cwd()) / "coverage.harness.json"
            data = json.loads(json_file.read_text(errors="replace"))
            files: dict[str, Any] = data.get("files") or {}
            entry: dict[str, Any] = next(iter(files.values()), {})
            executed = set(entry.get("executed_lines") or [])
            missing = set(entry.get("missing_lines") or [])
        except Exception:  # noqa: BLE001
            _logger.debug("Could not build the coverage snapshot from pytest", exc_info=True)
            return
        annotations = []
        for index in range(len(source)):
            line_no = index + 1
            existing = 1 if line_no in executed | missing else 0
            covered = 1 if line_no in executed else 0
            entry_totals = CoverageEntry(covered=covered, existing=existing)
            annotations.append(
                LineAnnotation(
                    line_no, entry_totals, CoverageEntry(), CoverageEntry(), entry_totals
                )
            )
        lines_entry = CoverageEntry(covered=len(executed), existing=len(executed) + len(missing))
        record_coverage_report(
            CoverageReport(
                module=config.configuration.module_name,
                source=source,
                branches=CoverageEntry(),
                branchless_code_objects=CoverageEntry(),
                lines=lines_entry,
                line_annotations=annotations,
                line_coverage=run["percent"] / 100.0,
            )
        )

    def _pytest_report(self, python_code: str, run: dict[str, Any]) -> str:
        """Builds the submit result message of a pytest run.

        Args:
            python_code: The suite source that was run.
            run: The outcome dict of :meth:`_exec_pytest`.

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
            f"pytest ran your suite: {len(tests)} test functions,"
            f" {len(passed)} passed, {len(failed)} failed"
            f" (exit {run['exit']}); module coverage {run['percent']:.0f}%."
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
                " hangs (an infinite loop inside the module is worth a test that"
                " shows it with a bounded input)."
            )
        if not outcomes and "ERROR collecting" in run["output"]:
            parts.append(
                "A collection error means pytest could not even import your file,"
                " so NONE of your tests ran. The two usual causes: a syntax error"
                " (fix the exact line the traceback names), or a module-level"
                " `import` of a package that is not installed here -- an OPTIONAL"
                " dependency (matplotlib, pandas, numba, ...). For the second,"
                " PLACEMENT is everything: delete the module-level import of the"
                " missing package (and `from <module under test> import ...`,"
                " which imports it too), and INSIDE each test that needs it, put"
                " the stub lines BEFORE importing the module under test --"
                " `import sys, unittest.mock`, then"
                " `sys.modules['matplotlib'] = unittest.mock.MagicMock()` (one"
                " line per submodule the module imports), then"
                " `from <module under test> import ...` inside that same test."
                " Keep the module-level header importable: it may import only"
                " packages that are installed."
            )
        if failed or run["exit"] not in {0, 1}:
            tail = run["output"][-5000:]
            parts.append(
                "Failures (fix each with replace_test(name, code)):\n" + tail
            )
        if not tests:
            parts.append(
                "Your file defines no test_ functions: pytest collected nothing."
                " Define module-level functions named test_<name>."
            )
        return "\n".join(parts)

    def _chromosome_for_test_case(self, test_case: tc.TestCase) -> TestCaseChromosome:
        """Wraps a deserialised test case as a chromosome with this search's goals.

        Args:
            test_case: The deserialised test case.

        Returns:
            The chromosome to execute and archive.
        """
        chromosome = TestCaseChromosome(test_case=test_case, test_factory=self._test_factory)
        for fitness_function in self._test_case_fitness_functions:
            chromosome.add_fitness_function(fitness_function)
        for coverage_function in self._test_suite_coverage_functions:
            chromosome.add_coverage_function(coverage_function)
        return chromosome

    def _per_test_report(
        self,
        chromosomes: list[TestCaseChromosome],
        names: list[str],
        goals_before: set[ff.TestCaseFitnessFunction],
        failures: set[int],
    ) -> str:
        """Reports what EACH submitted test function gained, one line per test.

        The aggregate "N tests cover M goals" tells the model nothing it can
        act on: with a mixed submission it cannot tell the tests that gained
        goals from the ones that repeat covered ground or run other code (the
        trace of a 27b session shows it diagnosing "duplicate imports" — a
        guess — because "4 work and are kept" hid which of its 9 tests were
        the four). Naming every test with its own outcome gives the same view
        a `pytest` run gives an agent, and the per-test credit — the goals it
        covered that were still uncovered when the submission started — is the
        gradient an incremental suite grows on.

        Args:
            chromosomes: The chromosomes built from the submitted suite, in
                suite order.
            names: The ``test_...`` names the test cases were deserialised
                from (may be shorter than ``chromosomes``; unnamed tests are
                numbered).
            goals_before: The goals covered before this submission ran.
            failures: The ``id``s of the chromosomes that did not run cleanly.

        Returns:
            One line per test, plus the note of the blind spot when every
            clean test covered nothing (the suite drives a library the module
            re-exports, the likeliest cause measured on the cluster).
        """
        lines: list[str] = []
        dead = 0
        clean = 0
        for index, chromosome in enumerate(chromosomes):
            name = names[index] if index < len(names) else f"test_{index}"
            if id(chromosome) in failures:
                lines.append(f"- {name} did not run cleanly: its source and error are below.")
                continue
            clean += 1
            covered = {
                goal
                for goal in self._test_case_fitness_functions
                if chromosome.get_is_covered(goal)
            }
            if not covered:
                dead += 1
                lines.append(f"- {name} ran cleanly but covered no goal.")
            elif covered - goals_before:
                new = len(covered - goals_before)
                lines.append(f"- {name} covers {new} new goal{'s' if new != 1 else ''}.")
            else:
                lines.append(
                    f"- {name} ran cleanly, but covers only goals another test"
                    " already covers: rewrite it to reach uncovered lines."
                )
        if dead and dead == clean:
            lines.append(
                "Every test that ran cleanly covered no goal of the module under"
                " test. Tests that run some OTHER code do not count: check the"
                " module path with `read_module` and make sure your calls go to"
                " the module under test itself, not to a library it re-exports"
                " or delegates to."
            )
        elif dead:
            lines.append(
                f"{dead} of your tests ran cleanly but covered no goal; they"
                " execute nothing in the module under test -- aim new tests at"
                " the uncovered lines from the coverage tools."
            )
        return "\n".join(lines)

    def _tool_read_suite(self, arguments: dict) -> str:
        """Runs the ``read_suite`` tool: the suite source with line numbers.

        Args:
            arguments: The JSON-decoded tool arguments (``offset``, ``limit``).

        Returns:
            The numbered suite source, or a notice when it is still empty.
        """
        if not self._suite_source.strip():
            return (
                "read_suite: your suite is empty. Write the first test with"
                " replace_test(name, code), then submit_suite to run it."
            )
        lines = self._suite_source.splitlines()
        try:
            offset = max(1, int(arguments.get("offset") or 1))
            limit = min(400, max(1, int(arguments.get("limit") or 400)))
        except (TypeError, ValueError):
            offset, limit = 1, 400
        page = lines[offset - 1 : offset - 1 + limit]
        numbered = "\n".join(f"{offset + i:>4} | {line}" for i, line in enumerate(page))
        rest = len(lines) - (offset - 1 + len(page))
        tail = f"\n[{rest} more lines: read_suite(offset={offset + len(page)})]" if rest > 0 else ""
        names = ", ".join(_test_function_names(self._suite_source)) or "(none yet)"
        return f"Your suite ({len(lines)} lines; tests: {names}):\n{numbered}{tail}"

    def _tool_replace_test(self, arguments: dict) -> str:
        """Runs the ``replace_test`` tool: replace, add, or delete one test function.

        Args:
            arguments: The JSON-decoded tool arguments (``name``, ``code``,
                optional ``delete``).

        Returns:
            The result message for the model.
        """
        name = str(arguments.get("name") or "").strip()
        if not name:
            return "replace_test: pass the `name` of the test function."
        if arguments.get("delete"):
            updated = _delete_function(self._suite_source, name)
            if updated is None:
                return f"replace_test: no function {name} in your suite to delete."
            self._suite_source = updated
            self._unrun_edits += 1
            return f"replace_test: deleted {name}. Call submit_suite to re-measure."
        raw = arguments.get("code")
        code = self.model.extract_python_code_from_llm_output(raw if isinstance(raw, str) else "")
        if not code.strip():
            return (
                f"replace_test: `code` must hold the full function, starting with `def {name}():`."
            )
        updated = _replace_function_body(self._suite_source, name, code)
        if updated is None:
            span_missing = _test_function_span(self._suite_source, name) is None
            if span_missing:
                # New test: append it after validating its shape.
                try:
                    tree = ast.parse(code)
                except SyntaxError as error:
                    return (
                        f"replace_test: the new function does not parse ({error});"
                        " nothing was changed."
                    )
                if not any(
                    isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body
                ):
                    return (
                        f"replace_test: `code` must define {name} itself, starting"
                        f" with `def {name}():`."
                    )
                joiner = (
                    ""
                    if not self._suite_source or self._suite_source.endswith("\n\n")
                    else ("\n" if self._suite_source.endswith("\n") else "\n\n")
                )
                self._suite_source = f"{self._suite_source}{joiner}{code.strip()}\n"
                total = len(_test_function_names(self._suite_source))
                return self._measured_later(
                    f"replace_test: added {name}; your suite has {total} test"
                    " functions. Call submit_suite to run them."
                )
            return (
                f"replace_test: the replacement for {name} must be the full"
                f" function `def {name}():...` and parse as Python; nothing was"
                " changed."
            )
        self._suite_source = updated
        total = len(_test_function_names(self._suite_source))
        return self._measured_later(
            f"replace_test: replaced {name}; your suite has {total} test"
            " functions. Call submit_suite to run them."
        )

    def _measured_later(self, message: str) -> str:
        """Counts one suite edit and pushes the model to run past a bound.

        A model that only edits never gets a measurement back, so it never
        learns what its tests do (measured: 20 edit calls in a row, 0 submits,
        an empty archive at the turn bound).  The plain answer already names
        submit_suite; past the bound that becomes the demanded next step.

        Args:
            message: The edit tool's result message.

        Returns:
            The message, with a stronger run instruction when edits piled up.
        """
        self._unrun_edits += 1
        if self._unrun_edits >= _UNRUN_EDIT_NUDGE:
            return (
                f"{message}\nNext concrete step: call submit_suite now to run"
                f" these {self._unrun_edits} unrun edits; their failures and"
                " coverage are what your next edits should be based on."
            )
        return message

    def _tool_edit(self, arguments: dict) -> str:
        """Runs the ``edit`` tool: exact find/replace steps on the suite source.

        A list of edits is applied in order, the way an agent patches a file:
        one call can fix an import and a test body together. Each step must
        match, or the whole call fails and the source is untouched: a partially
        applied list would leave a suite the model did not write.

        Args:
            arguments: The JSON-decoded tool arguments (``edits``).

        Returns:
            The result message for the model.
        """
        edits = arguments.get("edits")
        if isinstance(edits, dict):
            edits = [edits]
        if not isinstance(edits, list) or not edits:
            return "edit: pass `edits`, a list of {find, replace} steps."
        source = self._suite_source
        applied = 0
        for index, step in enumerate(edits):
            if not isinstance(step, dict):
                return f"edit: step {index + 1} is not a {{find, replace}} object."
            find = str(step.get("find") or "")
            replace = str(step.get("replace") or "")
            if not find:
                return f"edit: step {index + 1} has an empty `find`."
            count = source.count(find)
            if count == 0:
                return (
                    f"edit: step {index + 1}, the `find` text is not in your"
                    " suite (it must match exactly, including indentation)."
                    " read_suite shows the current source. Nothing was changed."
                )
            if count > 1 and not step.get("replace_all"):
                return (
                    f"edit: step {index + 1}, the `find` text occurs {count}"
                    " times; add surrounding lines so it matches exactly one"
                    " place, or set replace_all. Nothing was changed."
                )
            if step.get("replace_all"):
                source = source.replace(find, replace)
            else:
                source = source.replace(find, replace, 1)
            applied += 1
        self._suite_source = source
        return self._measured_later(
            f"edit: applied {applied} edit{'s' if applied != 1 else ''}."
            " Call submit_suite to run the suite again."
        )

    def _tool_run_python(self, arguments: dict) -> str:
        """Runs the ``run_python`` tool: a throwaway snippet in the SUT environment.

        The snippet is executed in a subprocess that imports the same modules the
        tests run against; its stdout and traceback are reported so the model can
        check API behaviour before writing a test. A snippet that defines
        ``test_`` functions is run under pytest instead of as a script: this is
        how the agent arm iterates (edit, run, read the exact traceback), and it
        answers the question a probe of a real test asks -- does THIS test pass,
        with the full pytest traceback when it does not -- without the suite
        having to survive deserialisation first.

        Args:
            arguments: The JSON-decoded tool arguments (``code``).

        Returns:
            The snippet's stdout and error, or the launch failure.
        """
        raw = arguments.get("code")
        code = self.model.extract_python_code_from_llm_output(raw if isinstance(raw, str) else "")
        if not code.strip():
            return "run_python: pass Python code to execute."
        as_pytest = re.search(r"^def test_\w*\(", code, re.MULTILINE) is not None
        scratch: IO[str] | None = None
        try:
            if as_pytest:
                # pytest only collects test_*.py, so the scratch file must be
                # named for it.
                scratch = tempfile.NamedTemporaryFile(  # noqa: SIM115
                    mode="w", prefix="test_probe_", suffix=".py", delete=False, encoding="utf-8"
                )
                scratch.write(code)
                scratch.close()
                argv = [sys.executable, "-m", "pytest", "-q", "--no-header",
                        "-p", "no:cacheprovider", scratch.name]
            else:
                argv = [sys.executable, "-c", code]
            proc = subprocess.run(  # noqa: S603
                argv,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return "run_python: the snippet ran for 30s without finishing (timeout)."
        except OSError as error:
            return f"run_python: could not start the probe process: {error}"
        finally:
            if scratch is not None:
                with contextlib.suppress(OSError):
                    Path(scratch.name).unlink()
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        parts = [f"pytest exit={proc.returncode}" if as_pytest else f"probe exit={proc.returncode}"]
        if out:
            parts.append(f"stdout:\n{out[-4000:]}")
        if err:
            parts.append(f"stderr:\n{err[-4000:]}")
        if not out and not err:
            parts.append("(no output: print() what you want to see)")
        return "\n".join(parts)

    def _build_search(self, algorithm: config.Algorithm) -> AbstractMOSAAlgorithm:
        """Creates the embedded search over the harness's components and archive.

        Args:
            algorithm: Which search to build.

        Returns:
            The bootstrapped search instance.
        """
        strategy = _EMBEDDED_SEARCHES[algorithm]()
        strategy.executor = self._executor
        strategy.test_cluster = self._test_cluster
        strategy.test_factory = self._test_factory
        strategy.archive = self._archive
        strategy.branch_goal_pool = self._branch_goal_pool
        strategy.test_case_fitness_functions = self._test_case_fitness_functions
        strategy.test_suite_fitness_functions = self._test_suite_fitness_functions
        strategy.test_suite_coverage_functions = self._test_suite_coverage_functions
        strategy.chromosome_factory = self._chromosome_factory
        strategy.selection_function = self._selection_function
        strategy.crossover_function = self._crossover_function
        strategy.ranking_function = self._ranking_function
        strategy.stopping_conditions = self._stopping_conditions
        strategy.bootstrap()
        return strategy

    def _tool_run_search(self, arguments: dict) -> str:
        """Runs the ``run_search`` tool: embedded genetic search over the archive.

        Args:
            arguments: The JSON-decoded tool arguments (``generations``,
                ``algorithm``).

        Returns:
            The result message for the model.
        """
        llm_config = config.configuration.large_language_model
        algorithm = self._default_search()
        requested = str(arguments.get("algorithm") or "").upper()
        if requested:
            try:
                algorithm = config.Algorithm(requested)
            except ValueError:
                names = " or ".join(a.value for a in _HARNESS_SEARCHES)
                return f"run_search: unknown algorithm {requested!r}; use {names}."
            if algorithm not in _HARNESS_SEARCHES:
                names = " or ".join(a.value for a in _HARNESS_SEARCHES)
                return f"run_search: {algorithm.value} is not available here; use {names}."
        limit = max(1, llm_config.harness_search_generations)
        try:
            generations = min(int(arguments.get("generations") or limit), limit)
        except (TypeError, ValueError):
            generations = limit

        if not self._archive.solutions:
            return (
                "run_search: your suite has no working test yet, so there is nothing"
                " to evolve. Submit at least one working test first."
            )
        if self._search is None or self._search_kind is not algorithm:
            self._search = self._build_search(algorithm)
            self._search_kind = algorithm

        goals_before = len(self._archive.covered_goals)
        tests_before = len(self._archive.solutions)
        ran = 0
        while ran < generations and self.resources_left() and self._archive.uncovered_goals:
            try:
                self._search.evolve()
            except Exception:  # noqa: BLE001
                self._logger.warning(
                    "The embedded %s search stopped early.", algorithm, exc_info=True
                )
                break
            ran += 1
            self._search_calls += 1
            self._unrun_edits = 0
            self.after_search_iteration(self.create_test_suite(self._archive.solutions))
        self._refresh_coverage_snapshot()

        goals_after = len(self._archive.covered_goals)
        tests_after = len(self._archive.solutions)
        delta = goals_after - goals_before
        # The search's tests exist only in the archive; render them back into the
        # suite source so the model can read and edit them like its own tests.
        self._suite_source = _render_archive_source(self._archive.solutions)
        return (
            f"{algorithm.value} ran {ran} of {generations} generations:"
            f" goals {goals_before}/{self._number_of_goals} -> {goals_after}"
            f"/{self._number_of_goals} ({delta:+d}), suite {tests_before} ->"
            f" {tests_after} tests. "
            + self._coverage_summary()
            + " Your suite source now holds the search's improved tests:"
            " read_suite shows them, replace_test edits them. Look at what is"
            " still uncovered and write tests for it."
        )

    def _finish_guard(self, text: str | None = None) -> str | None:
        """Judges the model's attempt to end the session with a plain answer.

        A plain answer is the agent-loop way of finishing; it is only accepted
        when the goals are covered or nothing can be gained anymore, so a model
        that gives up early is sent back to work instead of ending the run with
        a half-covered module. An answer that reads like an announcement of
        work ("I'll now write...") is not treated as a finish attempt at all
        but sent back to act, a bounded number of times.

        Args:
            text: The plain answer the model gave.

        Returns:
            None to end the session, or the message the model gets back
            instead.
        """
        if not self.resources_left():
            return None
        if config.configuration.large_language_model.harness_pytest:
            return self._finish_guard_pytest(text)
        announcement = bool(_ANNOUNCEMENT_RE.search(text or ""))
        if announcement and self._announce_refusals < _MAX_ANNOUNCEMENT_REFUSALS:
            # "I'll now write the tests..." is not an attempt to end: the model
            # announced work instead of doing it. Send it back without counting
            # this as a finish attempt (measured: a 27b model that ended its
            # session with "I'll start by writing tests..." and never submitted).
            self._announce_refusals += 1
            pending = len(_test_function_names(self._suite_source))
            if pending and not self._submissions:
                return (
                    f"Your suite holds {pending} test functions that were never"
                    " run. Call submit_suite now to run them, then keep"
                    " improving it with replace_test."
                )
            return (
                "Do not announce the next step, take it: write the tests as a"
                " ```python block and commit them with write_suite, or add one"
                " with replace_test(name, code), and run them with submit_suite"
                " directly in this turn."
            )
        self._guard_refusals += 1
        self._announce_refusals = 0
        uncovered = len(self._archive.uncovered_goals)
        if uncovered == 0:
            return None
        empty = not self._submissions and not self._search_calls
        # The bound on insisting endings follows the evidence, not a flat count
        # (like a coding agent's reviewer, which judges what the session
        # measured, not the model's claim): a session that measured work is
        # ended after _MAX_GUARD_REFUSALS refusals, an empty one after
        # _MAX_EMPTY_SESSION_REFUSALS, because zero submissions with budget
        # left is never a completed job (measured: a 27b model ended after 2
        # refusals, 41 turns of budget unspent, nothing submitted).
        if self._guard_refusals > (_MAX_EMPTY_SESSION_REFUSALS if empty else _MAX_GUARD_REFUSALS):
            return None
        if empty:
            banked = (
                " You have a banked half-suite from a cut-off answer: call"
                " use_backup instead of writing it again."
                if self._backup.strip()
                else ""
            )
            return (
                "You have not submitted any test yet, so the suite is empty and"
                " nothing is covered: that answer ends a run with no evidence"
                " it could have gone further. Start small: write one test for"
                " one uncovered callable you already read with replace_test"
                "(name, code), then run it with submit_suite and continue from"
                f" what it reported.{banked}"
            )
        pending = len(_test_function_names(self._suite_source))
        unrun = (
            f" Your suite holds {pending} test functions; if you edited them,"
            " submit_suite has not run the edits yet."
            if pending
            else ""
        )
        return (
            f"Not everything is covered yet: {uncovered} of"
            f" {self._number_of_goals} goals are still uncovered."
            f" {self._coverage_summary()}"
            + unrun
            + " Look at what is still uncovered with get_coverage_overview or"
            " get_function_coverage, write tests for it with replace_test, run"
            " them with submit_suite. If you truly cannot improve the coverage"
            " further, answer without a tool call once more to end the session."
        )

    def _finish_guard_pytest(self, text: str | None) -> str | None:
        """Judges a plain answer in pytest mode (the goals are not tracked there).

        Without the instrumented archive there is no goal set to point at, so
        the guard judges the last pytest run instead: a session that never
        measured a suite, or whose last run left failures, is sent back to work
        the same bounded number of times as the deserialising guard does.

        Args:
            text: The plain answer the model gave.

        Returns:
            None to end the session, or the message the model gets back.
        """
        announcement = bool(_ANNOUNCEMENT_RE.search(text or ""))
        if announcement and self._announce_refusals < _MAX_ANNOUNCEMENT_REFUSALS:
            self._announce_refusals += 1
            pending = len(_test_function_names(self._suite_source))
            if pending and self._pytest_runs == 0:
                return (
                    f"Your suite holds {pending} test functions that were never"
                    " run. Call submit_suite now to run them with pytest, then"
                    " keep improving them with replace_test."
                )
            return (
                "Do not announce the next step, take it: write the tests as a"
                " ```python block and commit them with write_suite, or add one"
                " with replace_test(name, code), and run them with submit_suite"
                " directly in this turn."
            )
        self._guard_refusals += 1
        self._announce_refusals = 0
        empty = self._pytest_runs == 0
        if self._guard_refusals > (_MAX_EMPTY_SESSION_REFUSALS if empty else _MAX_GUARD_REFUSALS):
            return None
        if empty:
            banked = (
                " You have a banked half-suite from a cut-off answer: call"
                " use_backup instead of writing it again."
                if self._backup.strip()
                else ""
            )
            return (
                "You have not submitted any test yet, so nothing was ever run"
                " or measured: that answer ends a run with no evidence it"
                " could have gone further. Write one test with replace_test"
                "(name, code) and run it with submit_suite now." + banked
            )
        run = self._last_pytest or {}
        outcomes: dict[str, str] = run.get("outcomes") or {}
        failed = [name for name, status in outcomes.items() if status in {"FAILED", "ERROR"}]
        if failed:
            return (
                f"{len(failed)} of your tests failed in the last pytest run"
                f" ({', '.join(failed[:5])}). Fix them with replace_test(name,"
                " code) and submit_suite again; if a test asserts behaviour the"
                " module truly does not have, delete it. When everything runs"
                " and you cannot raise the coverage further, answer without a"
                " tool call once more to end the session."
            )
        return (
            f"The last pytest run covered {run.get('percent', 0):.0f}% of the"
            " module. If you are confident nothing more can be covered, answer"
            " without a tool call once more to end the session; otherwise"
            " check get_coverage_overview for the callables still uncovered and"
            " write tests for them."
        )

    def _tool_budget_left(self, arguments: dict) -> str:
        """Runs the ``budget_left`` tool.

        The answer carries the generation speed too: a model that checks its
        budget to pace itself needs the rate to turn seconds into work, and it
        measurably does not ask for the speed on its own.

        Args:
            arguments: The JSON-decoded tool arguments (unused).

        Returns:
            The seconds left and the speed, or that no time limit is configured.
        """
        if self._deadline is None:
            return f"budget_left: this session has no wall-clock limit; {self._speed_text()}."
        left = self._deadline - time.monotonic()
        if left <= 0:
            return "budget_left: the budget is used up; submit anything left."
        return f"budget_left: {left:.0f} of the budget's seconds are left; {self._speed_text()}."

    def _speed_text(self) -> str:
        """The session's output-token rate as prose, for the pace tools.

        Returns:
            The rate with the test-writing hint, or that nothing is measurable
            yet.
        """
        tokens = self.model.llm_output_tokens
        seconds = self.model.llm_calls_timer / 1e9
        if tokens <= 0 or seconds <= 0:
            return "speed unknown (no completed LLM call yet)"
        rate = tokens / seconds
        return (
            f"speed {rate:.0f} output tokens/s so far (~50-100 tokens per test"
            f" function, so about {rate / 75:.2f} test functions/s)"
        )

    def _session_info(self) -> str:
        """The wall-clock situation the model starts from, for the first prompt.

        Returns:
            The start time and budget prose, or an empty string when no search
            time budget is configured.
        """
        if self._deadline is None:
            return ""
        budget = self._deadline - time.monotonic()
        started = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        return (
            f"This session started at {started} with a wall-clock budget of"
            f" {budget:.0f} seconds: the search ends at the deadline whether or not"
            " you are done, and everything you have not submitted by then is lost."
            " Call `budget_left()` to see the seconds remaining, and submit your"
            " tests as you go instead of saving them for the end."
        )

    # ------------------------------------------------------------------
    # Feedback helpers
    # ------------------------------------------------------------------

    def _refresh_coverage_snapshot(self) -> None:
        """Records the archive suite's coverage as the context tools' latest snapshot."""
        try:
            report = get_coverage_report(
                self.create_test_suite(self._archive.solutions),
                self._executor.subject_properties,
                set(config.configuration.search_algorithm.coverage_metrics),
            )
        except Exception:  # noqa: BLE001
            _logger.debug("Could not refresh the coverage snapshot", exc_info=True)
            return
        record_coverage_report(report)
