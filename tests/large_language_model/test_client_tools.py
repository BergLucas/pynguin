#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for sending tools with an LLM request and keeping them out of the cache."""

import dataclasses
from unittest.mock import MagicMock

import pynguin.configuration as config
from pynguin.large_language_model.client import OpenAIClient
from pynguin.large_language_model.request import RenderedRequest


class _FakeSecret:
    """Minimal stand-in for a pydantic SecretStr."""

    def get_secret_value(self) -> str:
        return "test-key"


def _make_response(content: str) -> MagicMock:
    response = MagicMock()
    response.choices[0].message.content = content
    response.choices[0].message.tool_calls = None
    response.usage.prompt_tokens = 1
    response.usage.completion_tokens = 1
    return response


def _make_client(monkeypatch, tmp_path, *, caching: bool = False) -> OpenAIClient:
    monkeypatch.setattr("pynguin.large_language_model.client.get_llm_url", lambda: None)
    monkeypatch.setattr("pynguin.large_language_model.client.openai.OpenAI", MagicMock)
    monkeypatch.setattr(
        config.configuration.large_language_model, "enable_response_caching", caching
    )
    monkeypatch.setattr(
        config.configuration.large_language_model, "cache_dir", str(tmp_path / "llm-cache")
    )
    monkeypatch.setattr(config.configuration.large_language_model, "request_timeout", 30.0)
    client = OpenAIClient(api_key=_FakeSecret(), model="test-model")
    client._client.chat.completions.create = MagicMock(
        return_value=_make_response("```python\nx = 1\n```")
    )
    return client


_TOOLS = [{"type": "function", "function": {"name": "read_module"}}]


def _request(tools: list[dict] | None = None) -> RenderedRequest:
    return RenderedRequest(
        messages=[{"role": "user", "content": "hi"}],
        model="test-model",
        temperature=0.0,
        tools=tools,
    )


def test_a_request_without_tools_sends_no_tools_field(monkeypatch, tmp_path):
    client = _make_client(monkeypatch, tmp_path)
    assert client.send(_request()) is not None
    kwargs = client._client.chat.completions.create.call_args.kwargs
    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs


def test_a_request_with_tools_sends_them_with_tool_choice_auto(monkeypatch, tmp_path):
    client = _make_client(monkeypatch, tmp_path)
    assert client.send(_request(tools=_TOOLS)) is not None
    kwargs = client._client.chat.completions.create.call_args.kwargs
    assert kwargs["tools"] == _TOOLS
    assert kwargs["tool_choice"] == "auto"


def test_a_request_with_tools_ignores_a_response_cache_hit(monkeypatch, tmp_path):
    client = _make_client(monkeypatch, tmp_path, caching=True)
    req = _request(tools=_TOOLS)
    client.cache.set(req, "a cached text answer")
    assert client.send(req) is not None
    # The cache was not consulted: the request went to the endpoint.
    client._client.chat.completions.create.assert_called_once()
    assert client.get_usage()["cache_hits"] == 0


def test_a_request_with_tools_is_not_written_to_the_cache(monkeypatch, tmp_path):
    client = _make_client(monkeypatch, tmp_path, caching=True)
    req = _request(tools=_TOOLS)
    assert client.send(req) is not None
    assert client.cache.get(req) is None


def test_a_request_without_tools_still_reads_the_cache(monkeypatch, tmp_path):
    client = _make_client(monkeypatch, tmp_path, caching=True)
    req = _request()
    client.cache.set(req, "cached answer")
    assert client.send(req) == "cached answer"
    client._client.chat.completions.create.assert_not_called()
    assert client.get_usage()["cache_hits"] == 1


def test_the_tools_are_part_of_the_cache_key():
    base = _request()
    with_tools = dataclasses.replace(base, tools=_TOOLS)
    assert base.cache_key() != with_tools.cache_key()
