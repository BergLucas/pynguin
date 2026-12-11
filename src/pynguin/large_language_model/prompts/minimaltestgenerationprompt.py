# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT

"""Provides the minimal-context prompt: the module is not sent, tools retrieve it."""

from pynguin.large_language_model.prompts.prompt import Prompt
from pynguin.large_language_model.request import RenderedRequest


class MinimalTestGenerationPrompt(Prompt):
    """Prompt for generating tests from a seeded module overview plus tools.

    The prompt already contains the outline (definitions with signatures and line
    numbers) and the public API of the module under test, so the model can start
    writing tests without spending tool calls on rediscovering what the module
    defines.  It pulls what is still missing -- source bodies, docstrings, other
    project modules -- through tool calls.  Requires the context tools of
    ``large_language_model.context_tools`` to be attached to the request, which the
    LLM agent does for prompts with ``supports_context_tools`` set.
    """

    _resource_name = "minimal_test_generation"

    supports_context_tools = True

    def __init__(
        self,
        module_name: str,
        module_path: str,
        tool_instructions: str,
        module_context: str,
        *,
        visibility_instructions: str = "",
        one_callable: bool = False,
    ):
        """Creates a new prompt.

        Args:
            module_name: The name of the module under test.
            module_path: The importable module path (see
                ``llmagent.get_importable_module_path``).
            tool_instructions: Prose describing the context tools the model may
                call (see ``llmagent.get_context_tool_instructions``).
            module_context: The seeded context of the module under test: its
                outline and public API (see ``llmagent.seed_module_context``),
                plus the current coverage per callable when ``coverage_context``
                is set.
            visibility_instructions: Optional prose describing which members of
                the module the generated tests may call (see
                ``llmagent.get_visibility_instructions``).
            one_callable: Whether to ask for tests for a single callable instead
                of the whole module (``large_language_model.coverage_context``,
                see ``seed_module_context``).
        """
        self.module_name = module_name
        self.module_path = module_path
        self.tool_instructions = tool_instructions
        self.module_context = module_context
        self.visibility_instructions = visibility_instructions
        self.one_callable = one_callable
        super().__init__()

    def _template_vars(self) -> list[str]:
        return [
            "module_name",
            "module_path",
            "tool_instructions",
            "module_context",
            "visibility_instructions",
            "one_callable",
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
            module_context=self.module_context,
            visibility_instructions=self.visibility_instructions,
            one_callable=self.one_callable,
        )
