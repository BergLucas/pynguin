#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the follow-up prompt of the iterative LLM-only baseline."""

from __future__ import annotations

from unittest.mock import MagicMock

import pynguin.configuration as config
from pynguin.large_language_model.prompts.llmonlyiterationprompt import LLMOnlyIterationPrompt
from pynguin.large_language_model.targets import TargetDiagnosis
from pynguin.utils.generic.genericaccessibleobject import GenericFunction


def _function() -> GenericFunction:
    function = MagicMock(spec=GenericFunction)
    function.is_method.return_value = False
    function.is_function.return_value = True
    function.function_name = "triangle"
    function.inferred_signature = "(x: int) -> str"
    return function


def _render(**kwargs) -> str:
    config.configuration.module_name = "pkg.shapes"
    function = _function()
    prompt = LLMOnlyIterationPrompt(
        [function],
        "def triangle(x): ...",
        "pkg/shapes.py",
        coverage_summary="After 1 round, 1 tests cover 2 of 5 goals (40%).",
        diagnostics={function: TargetDiagnosis(uncovered_lines=(3,))},
        **kwargs,
    )
    return prompt.render_request().messages[-1]["content"]


def test_prompt_lists_targets_and_coverage():
    text = _render(tests_per_query=2)

    assert "After 1 round, 1 tests cover 2 of 5 goals (40%)." in text
    assert "- The function triangle(x: int) -> str" in text
    assert "Write exactly 2 test functions." in text
    assert "Module path: `pkg/shapes.py`" in text
    assert "Uncovered lines: 3" in text
    assert "### Failures of the last tests" not in text
    assert "### Existing tests" not in text


def test_one_callable_prompt_targets_one_callable_and_caps_the_answer():
    config.configuration.module_name = "pkg.shapes"
    function = _function()
    prompt = LLMOnlyIterationPrompt(
        [function],
        "# coverage of pkg.shapes: lines 1/2",
        "pkg/shapes.py",
        coverage_summary="After 1 round, 1 tests cover 2 of 5 goals (40%).",
        one_callable=True,
        tool_mode=True,
    )
    request = prompt.render_request()
    text = request.messages[-1]["content"]
    assert "100% statement and branch coverage OF THAT ONE CALLABLE" in text
    assert "AT MOST 5 test functions" in text
    assert "get_function_coverage" in text
    # The answer of a one-callable round is short, by request budget too.
    from pynguin.large_language_model.prompts.llmonlyiterationprompt import (  # noqa: PLC0415
        ONE_CALLABLE_MAX_TOKENS,
    )

    assert request.max_tokens == ONE_CALLABLE_MAX_TOKENS
    # The module section is the coverage page, not the fenced source.
    assert "# coverage of pkg.shapes: lines 1/2" in text
    assert "Module source code" not in text


def test_prompt_shows_failures_and_existing_tests():
    text = _render(
        failures="1 of your tests did not run cleanly:", existing_tests=["def test_0(): ..."]
    )

    assert "### Failures of the last tests" in text
    assert "1 of your tests did not run cleanly:" in text
    assert "### Existing tests that reach these callables" in text
    assert "```python\ndef test_0(): ...\n```" in text
    assert "`import pkg.shapes as shapes_`" in text
