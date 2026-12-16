#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for clamping LLM requests to the search time budget."""

import time
from unittest.mock import MagicMock

import pytest

import openai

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
    response.usage.prompt_tokens = 1
    response.usage.completion_tokens = 1
    return response


def _make_client(monkeypatch) -> OpenAIClient:
    monkeypatch.setattr("pynguin.large_language_model.client.get_llm_url", lambda: None)
    monkeypatch.setattr("pynguin.large_language_model.client.openai.OpenAI", MagicMock)
    monkeypatch.setattr(config.configuration.large_language_model, "enable_response_caching", False)
    monkeypatch.setattr(config.configuration.large_language_model, "request_timeout", 30.0)
    client = OpenAIClient(api_key=_FakeSecret(), model="test-model")
    client._client.chat.completions.create = MagicMock(
        return_value=_make_response("```python\nx = 1\n```")
    )
    return client


def _request() -> RenderedRequest:
    return RenderedRequest(
        messages=[{"role": "user", "content": "hi"}], model="test-model", temperature=0.8
    )


def test_without_deadline_the_configured_timeout_is_sent(monkeypatch):
    client = _make_client(monkeypatch)
    assert client.send(_request()) is not None
    assert client._client.chat.completions.create.call_args.kwargs["timeout"] == pytest.approx(
        30.0
    )


def test_the_attempt_timeout_is_clamped_to_the_time_left(monkeypatch):
    client = _make_client(monkeypatch)
    client.set_search_deadline(time.monotonic() + 5.0)
    assert client.send(_request()) is not None
    sent = client._client.chat.completions.create.call_args.kwargs["timeout"]
    assert 0 < sent <= 5.0


def test_a_deadline_in_the_past_sends_nothing(monkeypatch):
    client = _make_client(monkeypatch)
    client.set_search_deadline(time.monotonic() - 1.0)
    assert client.send(_request()) is None
    client._client.chat.completions.create.assert_not_called()


def test_no_retry_starts_once_the_deadline_passed(monkeypatch):
    client = _make_client(monkeypatch)
    client._client.chat.completions.create = MagicMock(
        side_effect=openai.APITimeoutError(request=MagicMock())
    )
    monkeypatch.setattr(config.configuration.large_language_model, "max_retries", 8)
    monkeypatch.setattr(config.configuration.large_language_model, "max_request_time", 3000.0)
    # The deadline passes during the first attempt: the retry after the first
    # timeout must not be sent.
    client.set_search_deadline(time.monotonic() + 0.05)
    assert client.send(_request()) is None
    assert client._client.chat.completions.create.call_count == 1


def test_the_deadline_can_be_removed(monkeypatch):
    client = _make_client(monkeypatch)
    client.set_search_deadline(time.monotonic() - 1.0)
    client.set_search_deadline(None)
    assert client.send(_request()) is not None
