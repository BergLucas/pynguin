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
    """Prompt that opens the harness conversation."""

    _resource_name = "harness"

    def __init__(
        self,
        module_name: str,
        module_path: str,
        search_instructions: str,
        *,
        session_info: str = "",
        visibility_instructions: str = "",
    ):
        """Creates a new prompt.

        Args:
            module_name: The name of the module under test.
            module_path: The importable module path.
            search_instructions: Prose describing the harness tools' discipline.
            session_info: Prose stating when the session started and how long its budget is.
            visibility_instructions: Optional prose describing which members of
                the module the generated tests may call.
        """
        self.module_name = module_name
        self.module_path = module_path
        self.search_instructions = search_instructions
        self.session_info = session_info
        self.visibility_instructions = visibility_instructions
        super().__init__()

    def _template_vars(self) -> list[str]:
        return [
            "module_name",
            "module_path",
            "search_instructions",
            "session_info",
            "visibility_instructions",
        ]

    def render_request(self) -> RenderedRequest:
        """Builds the rendered request.

        Returns:
            The rendered request.
        """
        return self.render(
            module_name=self.module_name,
            module_path=self.module_path,
            search_instructions=self.search_instructions,
            session_info=self.session_info,
            visibility_instructions=self.visibility_instructions,
        )
