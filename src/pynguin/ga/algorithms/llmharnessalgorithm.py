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
from pynguin.large_language_model.llmagent import (
    get_importable_module_path,
    get_visibility_instructions,
)
from pynguin.large_language_model.prompts.harnessprompt import HarnessPrompt
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    import pynguin.ga.testsuitechromosome as tsc


class LLMHarnessAlgorithm(LLMOnlyAlgorithm):
    """Drives an LLM as an agentic test-generation harness."""

    _logger = logging.getLogger(__name__)

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        self.raw_export_source: str | None = None
        self.last_run: dict[str, Any] = {}

    def generate_tests(self) -> tsc.TestSuiteChromosome:  # noqa: D102
        self.before_search_start()

        deadline = self._find_search_deadline()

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
