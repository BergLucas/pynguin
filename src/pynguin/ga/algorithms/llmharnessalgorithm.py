#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the LLM harness: an agentic test-generation loop driven by Pynguin tools."""

from __future__ import annotations

import datetime
import logging
import time
from typing import TYPE_CHECKING, Any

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
    get_visibility_instructions,
)
from pynguin.large_language_model.llmtestcasehandler import (
    LLMGeneration,
    track_statement_ratio,
)
from pynguin.large_language_model.parsing.deserializer import (
    Disposition,
    ParseStatus,
    deserialize_code_to_testcases,
)
from pynguin.large_language_model.prompts.harnessprompt import HarnessPrompt
from pynguin.large_language_model.tools import ModuleContextTools
from pynguin.utils.report import get_coverage_report, record_coverage_report
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pynguin.ga.testsuitechromosome as tsc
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
    module through the context tools, submits test suites that Pynguin deserialises,
    executes and measures (with the failures and the coverage gain reported back into
    the conversation), and -- when ``large_language_model.harness_search`` is set --
    asks for a genetic search over the tests it has contributed so far.  The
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
        # How many finish attempts the guard refused since the model last worked;
        # after _MAX_GUARD_REFUSALS more attempts it accepts the end.
        self._guard_refusals = 0
        # The time.monotonic point the search budget runs out at (None: no cap).
        self._deadline: float | None = None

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
        stat.track_output_variable(RuntimeVariable.LLMOnlyIterations, self._iterations)
        return self._finalize_generation()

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
        )
        candidate = ModuleContextTools.for_module_under_test()
        toolkit: ModuleContextTools | None = candidate if candidate.available else None
        handlers: dict[str, Any] = {
            "submit_tests": self._tool_submit_tests,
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
            ``submit_tests``, plus ``run_search`` when
            ``large_language_model.harness_search`` is set.
        """
        llm_config = config.configuration.large_language_model
        schemas = [
            _harness_tool(
                "submit_tests",
                "Submit a pytest test suite: Pynguin deserialises it, executes every"
                " test, keeps the working ones in your suite and reports how many"
                " goals and how much coverage the suite now reaches, plus the exact"
                " error of every test that failed. Submit often with a few focused"
                " tests instead of rarely with everything.",
                {
                    "code": {
                        "type": "string",
                        "description": (
                            "The test-suite source: imports and test_ functions,"
                            " inside a ```python block or plain code."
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
                    "Let a genetic search mutate and recombine the tests your suite"
                    " contains so far, for a number of generations, and report the"
                    " coverage it gained. Useful when your own submissions stop"
                    " finding new coverage. The improved suite is kept: your next"
                    " submissions and coverage views include the search's tests.",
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
            " their schemas). Rules that govern them:",
            "- Do the work with tool calls, not with prose: describing the tests"
            " you plan to write does nothing, write them directly into the"
            " `submit_tests(code=...)` call.",
            "- Submit tests as you go instead of saving them for the end: the"
            " session ends at a hard deadline and only submitted tests survive."
            " A failing submission costs nothing but that round.",
            "- Before writing a big suite or running a search, check"
            " `budget_left` (it also reports your generation speed) and size the"
            " work to what is still affordable.",
        ]
        if config.configuration.large_language_model.harness_search is not None:
            lines.append(
                "- Call `run_search` when your own submissions stop finding new"
                " coverage, then aim your next tests at what it left uncovered."
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Tool handlers
    # ------------------------------------------------------------------

    def _tool_submit_tests(self, arguments: dict) -> str:
        """Runs the ``submit_tests`` tool: deserialise, execute, measure, report back.

        Args:
            arguments: The JSON-decoded tool arguments (``code``).

        Returns:
            The result message for the model.
        """
        raw = arguments.get("code")
        python_code = self.model.extract_python_code_from_llm_output(
            raw if isinstance(raw, str) else ""
        )
        if not python_code.strip():
            return "submit_tests: `code` contained no Python code."
        result = deserialize_code_to_testcases(
            python_code,
            test_cluster=self._test_cluster,
            create_assertions=True,
        )
        if result.status is ParseStatus.UNPARSEABLE:
            return (
                "submit_tests: the code does not parse as Python, nothing was run."
                " Check syntax (indentation, unterminated brackets/strings), fix it"
                " and submit again."
            )
        if not result.test_cases:
            return (
                "submit_tests: no test functions found. Define module-level"
                " functions named test_<name> and submit again."
            )
        track_statement_ratio(result)
        chromosomes = []
        for test_case in result.test_cases:
            chromosome = TestCaseChromosome(test_case=test_case, test_factory=self._test_factory)
            for fitness_function in self._test_case_fitness_functions:
                chromosome.add_fitness_function(fitness_function)
            for coverage_function in self._test_suite_coverage_functions:
                chromosome.add_coverage_function(coverage_function)
            chromosomes.append(chromosome)
        self._submissions += 1
        # Back to work: the model may try to end again and get refused again.
        self._guard_refusals = 0
        # response=None: a failing submission is not repaired in the background, the
        # model sees the failures in this tool result and fixes them itself.
        self._integrate(LLMGeneration(chromosomes=chromosomes))
        self._refresh_coverage_snapshot()

        dropped = ", ".join(
            f"{disposition.value}={result.counts[disposition]}"
            for disposition in Disposition
            if result.counts[disposition] and disposition is not Disposition.ADMITTED
        )
        parts = [
            f"Submitted {len(chromosomes)} test functions"
            + (f" (statement dispositions: {dropped})." if dropped else ".")
        ]
        parts.append(self._coverage_summary())
        if self._last_failures:
            parts.extend(describe_failing_tests(self._last_failures))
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
            self.after_search_iteration(self.create_test_suite(self._archive.solutions))
        self._refresh_coverage_snapshot()

        goals_after = len(self._archive.covered_goals)
        tests_after = len(self._archive.solutions)
        delta = goals_after - goals_before
        return (
            f"{algorithm.value} ran {ran} of {generations} generations:"
            f" goals {goals_before}/{self._number_of_goals} -> {goals_after}"
            f"/{self._number_of_goals} ({delta:+d}), suite {tests_before} ->"
            f" {tests_after} tests. "
            + self._coverage_summary()
            + " Look at what is still uncovered and write tests for it."
        )

    def _finish_guard(self) -> str | None:
        """Judges the model's attempt to end the session with a plain answer.

        A plain answer is the agent-loop way of finishing; it is only accepted
        when the goals are covered or nothing can be gained anymore, so a model
        that gives up early is sent back to work instead of ending the run with
        a half-covered module.

        Returns:
            None to end the session, or the message the model gets back
            instead.
        """
        if not self.resources_left():
            return None
        if self._guard_refusals >= _MAX_GUARD_REFUSALS:
            # The model insists on ending: refusing again only burns turns
            # (measured with a weak model: 14 refusals in a row, then the
            # search timeout ended the run with the same empty suite anyway).
            return None
        self._guard_refusals += 1
        uncovered = len(self._archive.uncovered_goals)
        if uncovered == 0:
            return None
        if not self._submissions and not self._search_calls:
            return (
                "You have not submitted any test yet, so the suite is empty and"
                " nothing is covered. Start small: write one test for one"
                " uncovered callable you already read and call submit_tests with"
                " it, then continue from what it reported. If you cannot write"
                " any, answer without a tool call once more to end the session."
            )
        return (
            f"Not everything is covered yet: {uncovered} of"
            f" {self._number_of_goals} goals are still uncovered."
            f" {self._coverage_summary()}"
            " Look at what is still uncovered with get_coverage_overview or"
            " get_function_coverage, write tests for it, and submit them. If you"
            " truly cannot improve the coverage further, answer without a tool"
            " call once more to end the session."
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
