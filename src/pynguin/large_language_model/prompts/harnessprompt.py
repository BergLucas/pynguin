#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the harness prompt: the first message of the LLM harness conversation."""

from pynguin.large_language_model.prompts.prompt import Prompt
from pynguin.large_language_model.request import RenderedRequest


class HarnessPrompt(Prompt):
    """Prompt that opens the ``LLM_HARNESS`` conversation.

    It describes the harness tools the model drives the session with: the context
    tools plus ``submit_suite``, ``write_suite``, ``read_suite``,
    ``replace_test``, ``edit``, ``run_python`` and ``budget_left``, and, when
    ``large_language_model.harness_search`` is set, ``run_search``.  The
    model starts with no view on the module under test and fetches one with the
    tools.  Unlike the other prompts, this one is not a single query:
    the agent keeps the conversation alive and appends the tool results to it (see
    :meth:`LLMAgent.run_harness`).
    """

    _resource_name = "harness"

    def __init__(
        self,
        module_name: str,
        module_path: str,
        tool_instructions: str,
        search_instructions: str,
        *,
        session_info: str = "",
        visibility_instructions: str = "",
        harness_pytest: bool = False,
    ):
        """Creates a new prompt.

        Args:
            module_name: The name of the module under test.
            module_path: The importable module path (see
                ``llmagent.get_importable_module_path``).
            tool_instructions: Prose describing the context tools (see
                ``llmagent.get_context_tool_instructions``).
            search_instructions: Prose describing the harness tools (``submit_suite``,
                the edit tools, ``run_python``, ...).
            session_info: Prose stating when the session started and how long its
                budget is (the wall-clock context the model plans against).
            visibility_instructions: Optional prose describing which members of
                the module the generated tests may call.
            harness_pytest: Whether ``submit_suite`` runs the suite with real
                pytest (``large_language_model.harness_pytest``): the template
                then describes the pytest execution instead of the
                deserialisation shape rules.
        """
        self.module_name = module_name
        self.module_path = module_path
        self.tool_instructions = tool_instructions
        self.search_instructions = search_instructions
        self.session_info = session_info
        self.visibility_instructions = visibility_instructions
        self.harness_pytest = harness_pytest
        super().__init__()

    def _template_vars(self) -> list[str]:
        return [
            "module_name",
            "module_path",
            "tool_instructions",
            "search_instructions",
            "session_info",
            "visibility_instructions",
            "harness_pytest",
        ]

    def render_request(self) -> RenderedRequest:
        """Builds the rendered request.

        Returns:
            The rendered request.
        """
        return self.render(
            module_name=self.module_name,
            module_path=self.module_path,
            tool_instructions=self.tool_instructions,
            search_instructions=self.search_instructions,
            session_info=self.session_info,
            visibility_instructions=self.visibility_instructions,
            harness_pytest=self.harness_pytest,
        )
