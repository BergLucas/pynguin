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
from pynguin.ga.algorithms.llmonlyalgorithm import LLMOnlyAlgorithm
from pynguin.ga.stoppingcondition import MaxSearchTimeStoppingCondition, StoppingCondition
from pynguin.large_language_model.llmagent import (
    get_importable_module_path,
    get_visibility_instructions,
)
from pynguin.large_language_model.prompts.harnessprompt import HarnessPrompt
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pynguin.ga.testsuitechromosome as tsc

_SEARCH_INSTRUCTIONS = (
    "Search instructions:\n"
    "- Do the work with tool calls, not with prose: describing the tests you"
    " plan to write does nothing; write them in this turn.\n"
    "- Run the suite as you go instead of saving tests for the end: the session"
    " ends at a hard deadline and only submitted tests survive it. A failing"
    " test costs nothing but the fix.\n"
    "- Before writing a big suite, check `budget_left` (it also reports your"
    " generation speed) and size the work to what is still affordable."
)


def search_deadline(stopping_conditions: Iterable[StoppingCondition]) -> float | None:
    """Find the search time deadline from the stopping conditions.

    Args:
        stopping_conditions: The stopping conditions of the search.

    Returns:
        The search time deadline, or None if no search time limit is configured.
    """
    for stopping_condition in stopping_conditions:
        if isinstance(stopping_condition, MaxSearchTimeStoppingCondition):
            return (
                time.monotonic() + stopping_condition.limit() - stopping_condition.current_value()
            )

    return None


class LLMHarnessAlgorithm(LLMOnlyAlgorithm):
    """Drives an LLM as an agentic test-generation harness."""

    _logger = logging.getLogger(__name__)

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        self.raw_export_source: str | None = None
        self.last_run: dict[str, Any] = {}

    def generate_tests(self) -> tsc.TestSuiteChromosome:  # noqa: D102
        self.before_search_start()

        deadline = search_deadline(self._stopping_conditions)

        self.model.set_search_deadline(deadline)

        self._reset_llm_statistics()

        self.before_first_search_iteration(self.create_test_suite([]))

        try:
            self._run_conversation(deadline)
        finally:
            self.model.cancel_all()

        stat.track_output_variable(RuntimeVariable.LLMOnlyIterations, self._iterations)

        return self._finalize_generation()

    def _run_conversation(self, deadline: float | None) -> None:
        """Opens the harness conversation and lets the model drive it.

        Args:
            deadline: The search time deadline.
        """
        llm_config = config.configuration.large_language_model
        prompt = HarnessPrompt(
            module_name=config.configuration.module_name,
            module_path=get_importable_module_path(),
            search_instructions=_SEARCH_INSTRUCTIONS,
            session_info=self._session_info(deadline),
            visibility_instructions=get_visibility_instructions(),
        )
        conversation = self.model.generate_tests_with_tools(
            prompt.render_request(),
            prompt,
            self.test_cluster,
            max_turns=llm_config.harness_max_turns,
        )
        self.raw_export_source = conversation.suite_source
        self.last_run = conversation.last_run

    def _session_info(self, deadline: float | None) -> str:
        """The wall-clock situation the model starts from, for the first prompt.

        Args:
            deadline: The search time deadline.

        Returns:
            The start time and budget prose, or an empty string when no search
            time budget is configured.
        """
        if deadline is None:
            return ""

        budget = deadline - time.monotonic()
        started = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        return (
            f"This session started at {started} with a wall-clock budget of"
            f" {budget:.0f} seconds: the search ends at the deadline whether or not"
            " you are done, and everything you have not submitted by then is lost."
            " Call `budget_left()` to see the seconds remaining, and submit your"
            " tests as you go instead of saving them for the end."
        )

    def _finalize_generation(self) -> tsc.TestSuiteChromosome:
        """Wraps the archive's solutions as the final test-suite chromosome.

        Returns:
            The final test-suite chromosome.
        """
        self.after_search_finish()

        return self.create_test_suite([])
