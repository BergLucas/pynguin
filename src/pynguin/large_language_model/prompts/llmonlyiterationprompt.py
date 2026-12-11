#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the follow-up prompt of the iterative LLM-only baseline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pynguin.configuration as config
from pynguin.large_language_model.prompts.prompt import Prompt
from pynguin.large_language_model.prompts.uncoveredtargetsprompt import UncoveredTargetsPrompt
from pynguin.utils.naming import get_module_alias

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pynguin.large_language_model.request import RenderedRequest
    from pynguin.large_language_model.targets import TargetDiagnosis
    from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject

#: The answer to a one-callable round is a focused suite of a few tests: cap its
#: generation so a model that ignores the bound pays seconds, not minutes.
ONE_CALLABLE_MAX_TOKENS = 1200


class LLMOnlyIterationPrompt(Prompt):
    """Asks for tests for the uncovered callables, with the feedback of the last rounds.

    Besides the uncovered callables with their uncovered goals and hints, listed as in
    the ``UncoveredTargetsPrompt``, the prompt shows the coverage reached so far, why
    the tests of the last round failed, and a few existing tests that already reach the
    callables.
    """

    _resource_name = "llm_only_iteration"

    def __init__(
        self,
        callables: list[GenericCallableAccessibleObject],
        module_code: str,
        module_path: str,
        *,
        coverage_summary: str,
        failures: str = "",
        existing_tests: Sequence[str] = (),
        diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis] | None = None,
        visibility_instructions: str = "",
        tests_per_query: int = 0,
        one_callable: bool = False,
        tool_mode: bool = False,
    ):
        """Initializes the prompt.

        Args:
            callables: The uncovered callables.
            module_code: Source code of the module, or its compact overview (outline
                and public API plus the coverage per callable) when ``tool_mode`` is
                set and the query runs with the context tools.
            module_path: Importable path of the module.
            coverage_summary: The coverage the tests reached so far.
            failures: Why the tests of the last round failed; empty if none failed.
            existing_tests: Source code of existing tests that reach the callables, as
                Pynguin renders them: they refer to the module under test by its alias.
            diagnostics: Optional per-callable diagnosis of what is uncovered and why.
            visibility_instructions: Optional prose describing which members of the
                module the generated tests may call.
            tests_per_query: How many test functions to ask for; 0 asks for no
                particular number.
            one_callable: Whether to ask for tests for a single callable instead of
                all listed ones (``large_language_model.coverage_context``).
            tool_mode: Whether the query of this prompt runs with the context tools
                attached, so ``module_code`` is the overview and the model reads
                bodies through the tools (``minimal_context_prompt`` and
                ``coverage_context``).
        """
        self._targets = UncoveredTargetsPrompt(
            callables, module_code, module_path, diagnostics=diagnostics
        )
        self.module_code = module_code
        self.module_path = module_path
        self.visibility_instructions = visibility_instructions
        self.tests_per_query = tests_per_query
        self.coverage_summary = coverage_summary
        self.failures = failures
        self.existing_tests = list(existing_tests)
        self.one_callable = one_callable
        self.supports_context_tools = tool_mode
        super().__init__()

    def _template_vars(self) -> list[str]:
        return [
            "uncovered_targets",
            "module_code",
            "module_path",
            "visibility_instructions",
            "tests_per_query",
            "coverage_summary",
            "failures",
            "existing_tests",
            "module_name",
            "module_alias",
            "one_callable",
            "tool_mode",
        ]

    def render_request(self) -> RenderedRequest:
        """Builds the rendered request.

        Returns:
            The rendered request; with ``one_callable``, its output is capped
            (``ONE_CALLABLE_MAX_TOKENS``) so the focused suite stays short.
        """
        request = self.render(
            uncovered_targets=self._targets.build_callables_prompt_section(),
            module_code=self.module_code,
            module_path=self.module_path,
            visibility_instructions=self.visibility_instructions,
            tests_per_query=self.tests_per_query,
            coverage_summary=self.coverage_summary,
            failures=self.failures,
            existing_tests=self.existing_tests,
            module_name=config.configuration.module_name,
            module_alias=get_module_alias(config.configuration.module_name),
            one_callable=self.one_callable,
            tool_mode=self.supports_context_tools,
        )
        if self.one_callable:
            import dataclasses  # noqa: PLC0415

            return dataclasses.replace(request, max_tokens=ONE_CALLABLE_MAX_TOKENS)
        return request
