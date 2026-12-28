#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the streamed harness turns of the OpenAI client."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pynguin.configuration as config
from pynguin.large_language_model.client import (
    OpenAIClient,
    _StreamAccumulator,  # noqa: PLC2701
)
from pynguin.large_language_model.request import RenderedRequest
from pynguin.large_language_model.tracing import CallUsage


class _FakeSecret:
    def get_secret_value(self) -> str:
        return "test-key"


def _delta(**fields):
    return SimpleNamespace(**fields)


def _chunk(
    content=None,
    reasoning=None,
    tool_calls=None,
    finish_reason=None,
    usage=None,
):
    choice = SimpleNamespace(
        delta=_delta(content=content, reasoning=reasoning, tool_calls=tool_calls),
        finish_reason=finish_reason,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def _usage(prompt=10, completion=5, cached=4):
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


def _make_client(monkeypatch) -> OpenAIClient:
    monkeypatch.setattr("pynguin.large_language_model.client.get_llm_url", lambda: None)
    monkeypatch.setattr("pynguin.large_language_model.client.openai.OpenAI", MagicMock)
    monkeypatch.setattr(config.configuration.large_language_model, "enable_response_caching", False)
    return OpenAIClient(api_key=_FakeSecret(), model="test-model")


def _request() -> RenderedRequest:
    return RenderedRequest(
        messages=[{"role": "user", "content": "hi"}],
        model="test-model",
        temperature=0.0,
        tools=[{"type": "function", "function": {"name": "t"}}],
    )


def _stream_of(*chunks, error: Exception | None = None):
    """A stream context manager yielding the chunks, then optionally raising."""

    def _iterate():
        yield from chunks
        if error is not None:
            raise error

    stream = MagicMock()
    stream.__iter__.side_effect = _iterate
    stream.__enter__.return_value = stream
    create = MagicMock(return_value=stream)
    return create, stream


def _openai_timeout(client: OpenAIClient) -> Exception:
    return client._timeout_errors[0]("stream died")


def test_accumulator_folds_content_reasoning_and_usage():
    acc = _StreamAccumulator()
    for chunk in (
        _chunk(content="def test"),
        _chunk(content="_a():\n    pass"),
        _chunk(reasoning="thin"),
        _chunk(reasoning="king", finish_reason="stop"),
        _chunk(usage=_usage()),
    ):
        acc.feed(chunk)
    response = acc.response()
    message = response.choices[0].message
    assert message.content == "def test_a():\n    pass"
    assert message.reasoning == "thinking"
    assert message.tool_calls is None
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 10
    assert acc.has_output


def test_accumulator_stitches_sharded_tool_calls():
    acc = _StreamAccumulator()
    acc.feed(
        _chunk(
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id="c0",
                    function=SimpleNamespace(name="write_", arguments='{"code": "def '),
                )
            ]
        )
    )
    acc.feed(
        _chunk(
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id=None,
                    function=SimpleNamespace(name="suite", arguments='test_a(): pass"}'),
                )
            ]
        )
    )
    acc.feed(
        _chunk(
            tool_calls=[
                SimpleNamespace(
                    index=1, id="c1", function=SimpleNamespace(name="budget_left", arguments="{}")
                )
            ]
        ),
    )
    acc.feed(_chunk(finish_reason="tool_calls"))
    message = acc.response().choices[0].message
    assert [c.function.name for c in message.tool_calls] == ["write_suite", "budget_left"]
    assert message.tool_calls[0].function.arguments == '{"code": "def test_a(): pass"}'
    assert message.tool_calls[0].id == "c0"


def test_send_streams_and_records_usage(monkeypatch):
    client = _make_client(monkeypatch)
    create, _ = _stream_of(
        _chunk(content="```python\ndef test_a(): pass\n```"),
        _chunk(tool_calls=None, finish_reason="stop"),
        _chunk(usage=_usage()),
    )
    client._client.chat.completions.create = create
    usage = CallUsage()
    message = client.send_message(
        _request(),
        usage=usage,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    assert create.call_args.kwargs["stream"] is True
    assert create.call_args.kwargs["stream_options"] == {"include_usage": True}
    assert message.content == "```python\ndef test_a(): pass\n```"
    assert usage.input_tokens == 10
    assert usage.output_tokens == 5
    assert usage.cache_read_tokens == 4
    assert usage.finish_reason == "stop"
    assert usage.request_seconds > 0


def test_a_stream_broken_after_output_keeps_the_partial_answer(monkeypatch):
    client = _make_client(monkeypatch)
    create, _ = _stream_of(
        _chunk(content="def test_a"),
        _chunk(content="():\n    pass"),
        error=_openai_timeout(client),
    )
    client._client.chat.completions.create = create
    usage = CallUsage()
    message = client.send_message(_request(), usage=usage, messages=[], stream=True)
    assert create.call_count == 1  # the partial answer is kept, not retried
    assert message.content == "def test_a():\n    pass"
    assert usage.timed_out
    assert usage.error is not None


def test_a_stream_broken_before_output_is_retried(monkeypatch):
    client = _make_client(monkeypatch)
    monkeypatch.setattr(config.configuration.large_language_model, "max_retries", 2)
    monkeypatch.setattr(OpenAIClient, "_wait_before_retry", lambda *_: False)
    broken_create, _ = _stream_of(error=_openai_timeout(client))
    good_create, _ = _stream_of(_chunk(content="ok", finish_reason="stop"), _chunk(usage=_usage()))
    client._client.chat.completions.create = MagicMock(
        side_effect=[broken_create.return_value, good_create.return_value]
    )
    usage = CallUsage()
    message = client.send_message(_request(), usage=usage, messages=[], stream=True)
    assert client._client.chat.completions.create.call_count == 2
    assert message.content == "ok"
