# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT

"""Provides the minimal-context prompt: the module is not sent, tools retrieve it."""

from pynguin.large_language_model.prompts.prompt import Prompt
from pynguin.large_language_model.request import RenderedRequest


class MinimalTestGenerationPrompt(Prompt):
    """Prompt for generating tests without sending the module's code.

    The prompt names the module and the context tools only; the model pulls the
    context it needs (outline, API, docstrings, source ranges) through tool calls
    before writing the tests.  Requires the context tools of
    ``large_language_model.context_tools`` to be attached to the request, which the
    LLM agent does for prompts with ``uses_context_tools`` set.
    """

    _resource_name = "minimal_test_generation"

    supports_context_tools = True

    def __init__(
        self,
        module_name: str,
        module_path: str,
        tool_instructions: str,
        *,
        visibility_instructions: str = "",
    ):
        """Creates a new prompt.

        Args:
            module_name: The name of the module under test.
            module_path: The importable module path (see
                ``llmagent.get_importable_module_path``).
            tool_instructions: Prose describing the context tools the model may
                call (see ``llmagent.get_context_tool_instructions``).
            visibility_instructions: Optional prose describing which members of
                the module the generated tests may call (see
                ``llmagent.get_visibility_instructions``).
        """
        self.module_name = module_name
        self.module_path = module_path
        self.tool_instructions = tool_instructions
        self.visibility_instructions = visibility_instructions
        super().__init__()

    def _template_vars(self) -> list[str]:
        return [
            "module_name",
            "module_path",
            "tool_instructions",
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
            tool_instructions=self.tool_instructions,
            visibility_instructions=self.visibility_instructions,
        )
