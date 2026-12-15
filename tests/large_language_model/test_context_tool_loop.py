# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import pynguin.configuration as config
from pynguin.large_language_model.llmagent import (
    LLMAgent,
    context_tools_enabled,
    get_context_tool_instructions,
    serialize_tool_calls,
)
from pynguin.large_language_model.prompts.minimaltestgenerationprompt import (
    MinimalTestGenerationPrompt,
)
from pynguin.large_language_model.prompts.testcasegenerationprompt import (
    TestCaseGenerationPrompt,
)
from pynguin.large_language_model.request import RenderedRequest
from pynguin.large_language_model.tracing import CallUsage


def _assistant(content=None, tool_calls=None):
    calls = [
        SimpleNamespace(
            id=f"call_{i}",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for i, (name, args) in enumerate(tool_calls or [])
    ]
    return SimpleNamespace(content=content, tool_calls=calls)


def _request(tools=None):
    return RenderedRequest(
        messages=[{"role": "user", "content": "write tests"}],
        model="fake-model",
        temperature=0.0,
        tools=tools,
    )


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setenv("PYNGUIN_OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(config.configuration.large_language_model, "api_key", "sk-test")
    instance = LLMAgent.__new__(LLMAgent)
    instance._model_name = "fake-model"
    instance._llm_calls_counter = 0
    instance._llm_calls_timer = 0
    instance._llm_calls_with_no_python_code = 0
    instance._llm_input_tokens = 0
    instance._llm_output_tokens = 0
    instance._reported_stats = {}
    instance._llm_logical_queries = 0
    instance._llm_endpoint_requests = 0
    instance._llm_cache_hits = 0
    instance._client = MagicMock()
    instance._llm_test_case_handler = MagicMock()
    instance.cache = MagicMock()
    instance.cache.get.return_value = None
    return instance


@pytest.fixture
def toolkit():
    toolkit = MagicMock()
    toolkit.schemas.return_value = [{"type": "function", "function": {"name": "read_module"}}]
    toolkit.call.return_value = "1 | def f(x): ..."
    return toolkit


def test_tool_loop_serves_calls_and_returns_final_answer(agent, toolkit):
    agent._client.send_turn.side_effect = [
        _assistant(tool_calls=[("read_module", {"start_line": 1})]),
        _assistant(content="```python\ndef test_f(): pass\n```"),
    ]
    usage = CallUsage()
    content, log = agent._run_tool_loop(_request(), toolkit, usage)
    assert "test_f" in content
    result = toolkit.call.return_value
    assert log == [
        {"name": "read_module", "arguments": '{"start_line": 1}', "result_chars": len(result)}
    ]
    toolkit.call.assert_called_once_with("read_module", {"start_line": 1})
    # The second turn carried the tool result back to the model.
    second_turn_messages = agent._client.send_turn.call_args_list[1].args[1]
    assert second_turn_messages[-1]["role"] == "tool"
    assert second_turn_messages[-2]["role"] == "assistant"
    assert second_turn_messages[-2]["tool_calls"][0]["function"]["name"] == "read_module"
    # The turn request carries the tool schemas.
    assert agent._client.send_turn.call_args_list[0].args[0].tools == toolkit.schemas()


def test_tool_budget_withdraws_tools(agent, toolkit, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "context_tools_max_calls", 1)
    monkeypatch.setattr(config.configuration.large_language_model, "context_tools_max_turns", 5)
    agent._client.send_turn.side_effect = [
        _assistant(tool_calls=[("read_module", {"start_line": 1})]),
        _assistant(tool_calls=[("read_module", {"start_line": 50})]),
        _assistant(content="```python\ndef test_f(): pass\n```"),
    ]
    content, log = agent._run_tool_loop(_request(), toolkit, CallUsage())
    assert "test_f" in content
    # Only the first call was served; the second hit the budget.
    toolkit.call.assert_called_once()
    assert len(log) == 2
    # After the budget, the tools are withdrawn from the request.
    third_turn_request = agent._client.send_turn.call_args_list[2].args[0]
    assert third_turn_request.tools is None
    refusal = agent._client.send_turn.call_args_list[1].args[1][-1]
    assert "budget" in refusal["content"].lower() or "exhausted" in refusal["content"].lower()


def test_repeated_calls_are_served(agent, toolkit):
    # The model may call the same tool with the same arguments twice: both calls
    # are served and paid out of its call budget.
    agent._client.send_turn.side_effect = [
        _assistant(tool_calls=[("read_module", {"start_line": 1})]),
        _assistant(tool_calls=[("read_module", {"start_line": 1})]),
        _assistant(content="```python\n# done\n```"),
    ]
    _, log = agent._run_tool_loop(_request(), toolkit, CallUsage())
    assert toolkit.call.call_count == 2
    assert len(log) == 2


def test_invalid_tool_arguments_reported(agent, toolkit):
    call = SimpleNamespace(id="c0", function=SimpleNamespace(name="read_module", arguments="{oops"))
    agent._client.send_turn.side_effect = [
        SimpleNamespace(content=None, tool_calls=[call]),
        _assistant(content="```python\n# done\n```"),
    ]
    _, log = agent._run_tool_loop(_request(), toolkit, CallUsage())
    toolkit.call.assert_called_once_with("read_module", None)
    assert len(log) == 1


def test_failed_turn_ends_the_exchange(agent, toolkit):
    agent._client.send_turn.side_effect = [_assistant(tool_calls=[("read_module", {})]), None]
    content, log = agent._run_tool_loop(_request(), toolkit, CallUsage())
    assert content is None
    assert len(log) == 1


def test_turn_bound_stops_loop(agent, toolkit, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "context_tools_max_calls", 0)
    monkeypatch.setattr(config.configuration.large_language_model, "context_tools_max_turns", 2)
    agent._client.send_turn.return_value = _assistant(
        content="partial", tool_calls=[("read_module", {})]
    )
    content, log = agent._run_tool_loop(_request(), toolkit, CallUsage())
    # max_calls <= 0 means the model decides: calls are served, but turns are bounded.
    assert agent._client.send_turn.call_count == 2
    assert content == "partial"
    assert len(log) == 2


def test_serialize_tool_calls():
    message = _assistant(content=None, tool_calls=[("read_module", {"module": "m"})])
    serialized = serialize_tool_calls(message)
    assert serialized[0]["type"] == "function"
    assert json.loads(serialized[0]["function"]["arguments"]) == {"module": "m"}


def test_announced_answer_without_code_is_nudged(agent, toolkit):
    agent._client.send_turn.side_effect = [
        _assistant(tool_calls=[("read_module", {})]),
        _assistant(content="Now I have all the information needed. Let me create the test suite:"),
        _assistant(content="```python\ndef test_f(): pass\n```"),
    ]
    content, log = agent._run_tool_loop(_request(), toolkit, CallUsage())
    assert "test_f" in content
    assert len(log) == 1
    # The nudge went without tools.
    nudge_turn = agent._client.send_turn.call_args_list[-1]
    assert nudge_turn.args[0].tools is None
    assert "code block" in nudge_turn.args[1][-1]["content"]


def test_announced_answer_nudge_is_bounded(agent, toolkit, monkeypatch):
    monkeypatch.setattr("pynguin.large_language_model.llmagent._MAX_EMPTY_ANSWER_NUDGES", 1)
    agent._client.send_turn.side_effect = [
        _assistant(tool_calls=[("read_module", {})]),
        _assistant(content="Let me write it..."),
        _assistant(content="Still writing..."),
        _assistant(content="Again..."),
    ]
    content, _log = agent._run_tool_loop(_request(), toolkit, CallUsage())
    # One nudge is granted; the answer after it is returned as is.
    assert agent._client.send_turn.call_count == 3
    assert content == "Still writing..."


def test_serialize_tool_calls_missing_attribute():
    assert serialize_tool_calls(SimpleNamespace()) == []


def test_minimal_prompt_declares_tool_support():
    prompt = MinimalTestGenerationPrompt("mod", "mod.py", "tools: ...", "def f(x): ...")
    assert prompt.supports_context_tools
    request = prompt.render_request()
    text = request.messages[-1]["content"]
    assert "mod" in text
    # The overview is in the user message, the tool instructions in the system one.
    assert "def f(x): ..." in text
    assert "tools: ..." in request.messages[0]["content"]


def test_context_tools_for_requires_support(agent, toolkit, monkeypatch):
    monkeypatch.setattr(
        config.configuration.large_language_model,
        "context_tools",
        [config.ContextTool.SOURCE],
    )
    prompt = MagicMock()
    prompt.supports_context_tools = False
    assert agent._context_tools_for(prompt) is None
    prompt.supports_context_tools = True
    with pytest.MonkeyPatch.context() as monkey:
        monkey.setattr(
            "pynguin.large_language_model.llmagent.ModuleContextTools.for_module_under_test",
            classmethod(lambda *_: toolkit),
        )
        assert agent._context_tools_for(prompt) is toolkit
    toolkit.available = False
    with pytest.MonkeyPatch.context() as monkey:
        monkey.setattr(
            "pynguin.large_language_model.llmagent.ModuleContextTools.for_module_under_test",
            classmethod(lambda *_: toolkit),
        )
        assert agent._context_tools_for(prompt) is None


@pytest.fixture
def sample_module(tmp_path, monkeypatch):
    """A module in ``sys.modules`` standing in for the module under test."""
    file = tmp_path / "samplemod.py"
    file.write_text('"""Sample."""\n\n\ndef f(x):\n    return x\n', encoding="utf-8")
    module = types.ModuleType("samplemod")
    module.__file__ = str(file)
    namespace: dict = {}
    exec(compile(file.read_text(encoding="utf-8"), str(file), "exec"), namespace)  # noqa: S102
    for key, value in namespace.items():
        setattr(module, key, value)
    monkeypatch.setattr(config.configuration, "project_path", str(tmp_path))
    monkeypatch.setattr(config.configuration, "module_name", "samplemod")
    sys.modules["samplemod"] = module
    yield module
    sys.modules.pop("samplemod", None)


def _configure_tools(monkeypatch, tools):
    monkeypatch.setattr(config.configuration.large_language_model, "context_tools", tools)
    monkeypatch.setattr(config.configuration.large_language_model, "minimal_context_prompt", True)


def test_build_prompt_minimal_when_tools_enabled(sample_module, monkeypatch):
    _configure_tools(monkeypatch, list(config.ContextTool))
    assert sample_module.__name__ == "samplemod"
    prompt = LLMAgent.build_test_generation_prompt()
    assert isinstance(prompt, MinimalTestGenerationPrompt)
    text = prompt.build_prompt()
    assert "samplemod" in text
    # The prompt is seeded with the outline and API, but not the bodies.
    assert "def f(x)" in text
    assert "return x" not in text
    system = prompt.render_request().messages[0]["content"]
    assert "read_module" in system


def test_build_prompt_full_without_tools(sample_module, monkeypatch):
    _configure_tools(monkeypatch, [])
    assert sample_module.__name__ == "samplemod"
    prompt = LLMAgent.build_test_generation_prompt()
    assert isinstance(prompt, TestCaseGenerationPrompt)
    assert "def f" in prompt.build_prompt()


def test_build_prompt_full_without_minimal_flag(sample_module, monkeypatch):
    _configure_tools(monkeypatch, list(config.ContextTool))
    assert sample_module.__name__ == "samplemod"
    monkeypatch.setattr(config.configuration.large_language_model, "minimal_context_prompt", False)
    assert isinstance(LLMAgent.build_test_generation_prompt(), TestCaseGenerationPrompt)


def test_tools_unavailable_when_module_not_imported(monkeypatch):
    monkeypatch.setattr(config.configuration, "module_name", "never_imported_mod")
    monkeypatch.setattr(
        config.configuration.large_language_model, "context_tools", list(config.ContextTool)
    )
    # Without an imported module the tools have nothing to serve, and the minimal
    # prompt would leave the model without any context: tools count as disabled.
    assert not context_tools_enabled()


def _shapes_callable():
    from unittest.mock import MagicMock  # noqa: PLC0415

    from pynguin.utils.generic.genericaccessibleobject import (  # noqa: PLC0415
        GenericFunction,
    )

    gao = MagicMock(spec=GenericFunction)
    gao.is_method.return_value = False
    gao.is_function.return_value = True
    gao.is_constructor.return_value = False
    gao.function_name = "f"
    gao.inferred_signature = "(x)"
    gao.callable = SimpleNamespace(__qualname__="f")
    return gao


def test_uncovered_targets_prompt_tool_mode_with_coverage(sample_module, monkeypatch):
    assert sample_module.__name__ == "samplemod"
    from pynguin.large_language_model.llmagent import (  # noqa: PLC0415
        LLMAgent,
    )

    _configure_tools(monkeypatch, list(config.ContextTool))
    monkeypatch.setattr(
        "pynguin.large_language_model.llmagent.seed_coverage_context",
        lambda: "f: 0.0% (lines 5-6 NOT covered)",
    )
    prompt = LLMAgent.build_uncovered_targets_prompt({_shapes_callable(): 0.0})
    # The query attaches the tools and shows the overview instead of the source.
    assert prompt.supports_context_tools is True
    assert "NOT covered" in prompt.module_code
    assert "get_function_coverage" in prompt.tool_instructions
    assert "return x" not in prompt.build_prompt()


def test_uncovered_targets_prompt_falls_back_without_coverage(sample_module, monkeypatch):
    assert sample_module.__name__ == "samplemod"
    from pynguin.large_language_model.llmagent import (  # noqa: PLC0415
        LLMAgent,
    )

    _configure_tools(monkeypatch, list(config.ContextTool))
    # The stall query may fire before any coverage report was recorded: the
    # overview is empty, so the prompt keeps the module source and no tools.
    # Emulate that directly (the snapshot store is a module global a preceding
    # test of the suite may already have filled).
    monkeypatch.setattr("pynguin.large_language_model.llmagent.seed_coverage_context", lambda: "")
    prompt = LLMAgent.build_uncovered_targets_prompt({_shapes_callable(): 0.0})
    assert prompt.supports_context_tools is False
    assert "def f(x)" in prompt.module_code


def test_uncovered_targets_prompt_full_without_minimal_flag(sample_module, monkeypatch):
    assert sample_module.__name__ == "samplemod"
    from pynguin.large_language_model.llmagent import (  # noqa: PLC0415
        LLMAgent,
    )

    _configure_tools(monkeypatch, list(config.ContextTool))
    monkeypatch.setattr(config.configuration.large_language_model, "minimal_context_prompt", False)
    prompt = LLMAgent.build_uncovered_targets_prompt({_shapes_callable(): 0.0})
    assert prompt.supports_context_tools is False
    assert "def f(x)" in prompt.module_code


def test_tool_instructions_list_enabled_tools(sample_module, monkeypatch):
    _configure_tools(monkeypatch, [config.ContextTool.OUTLINE, config.ContextTool.DOCSTRING])
    assert callable(sample_module.f)
    assert context_tools_enabled()
    text = get_context_tool_instructions()
    assert "get_module_outline" in text
    assert "get_docstrings" in text
    assert "read_module" not in text
    assert "get_api_signatures" not in text
