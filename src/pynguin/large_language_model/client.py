# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#

"""Provides the LLM client abstraction and implementations."""

from __future__ import annotations

import abc
import ast
import asyncio
import concurrent.futures
import hashlib
import logging
import random
import re
import socket
import threading
import time
from itertools import starmap
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypeVar

import pynguin.configuration as config
from pynguin.large_language_model.cache import LLMCache
from pynguin.utils.openai_key_resolver import get_llm_url, get_model_name, require_api_key

if TYPE_CHECKING:
    from collections.abc import Coroutine

    from pydantic import SecretStr

    from pynguin.large_language_model.request import RenderedRequest
    from pynguin.large_language_model.tracing import CallUsage

_T = TypeVar("_T")

try:
    import openai

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


_logger = logging.getLogger(__name__)

# Some models/endpoints reject an explicit temperature of 0. When that happens we
# retry once with this small positive temperature instead of failing the request.
_TEMPERATURE_FALLBACK = 0.1


def _is_temperature_unsupported_error(exc: Exception) -> bool:
    """Heuristically detect an API error caused by an unsupported temperature value.

    Providers phrase this differently (and some run behind OpenAI-compatible proxies),
    so we match on the error message mentioning ``temperature`` rather than a specific
    exception type.

    Args:
        exc: The exception raised by the API call.

    Returns:
        True if the error appears to be about the ``temperature`` parameter.
    """
    return "temperature" in str(exc).lower()


def _retry_fits_in_budget(
    *,
    budget: float,
    elapsed: float,
    wait: float,
    timeout: float | None,
) -> bool:
    """Whether another retry attempt still fits within the request's time budget.

    Args:
        budget: Total wall-clock budget for the logical request; <= 0 disables it.
        elapsed: Seconds already spent on this logical request.
        wait: The backoff wait that would precede the next attempt.
        timeout: The per-attempt timeout, or *None* when attempts are unbounded.

    Returns:
        True if the backoff plus another full attempt would stay within the budget.
    """
    if budget <= 0:
        return True
    if timeout is None:
        # An unbounded attempt can never be guaranteed to fit; allow it only while
        # the budget has not been spent yet.
        return elapsed + wait < budget
    return elapsed + wait + timeout <= budget


def _interrupt_open_requests(client: openai.OpenAI) -> None:
    """Shuts down the sockets of a client's open connections.

    Closing the client alone does not wake a thread that waits for an answer: it keeps
    waiting until the server answers or the request times out. Shutting its socket down
    makes the request fail at once. httpx has no public access to the socket, so that a
    changed internal structure only means that the request is not interrupted.

    Args:
        client: The client whose requests are interrupted.
    """
    try:
        connections = list(client._client._transport._pool.connections)  # type: ignore[attr-defined]  # noqa: SLF001
    except Exception:  # noqa: BLE001
        _logger.debug("Could not access the client's connections.", exc_info=True)
        return
    for connection in connections:
        try:
            stream = connection._connection._network_stream  # noqa: SLF001
            stream.get_extra_info("socket").shutdown(socket.SHUT_RDWR)
        except Exception:  # noqa: BLE001, PERF203
            _logger.debug("Could not interrupt an open request.", exc_info=True)


def extract_python_code(text: str | None) -> str:
    """Extracts Python code blocks from LLM markdown output.

    If no markdown python blocks are found, falls back to stripping the raw text.

    Args:
        text: The LLM output.

    Returns:
        The extracted Python code.
    """
    if not text:
        return ""
    pattern = r"^```(?:python)?\s*\n([\s\S]*?)^```"
    code_blocks = re.findall(pattern, text, re.MULTILINE)
    if not code_blocks:
        # Fallback: consume an optional language identifier after the opening fence
        # (e.g. ```py) so that language tokens are not leaked into the extracted code.
        pattern_fallback = r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\n?([\s\S]*?)(?:```|$)"
        code_blocks = re.findall(pattern_fallback, text)
    if not code_blocks:
        # No fenced block at all: only return the raw text if it is valid Python,
        # otherwise return "" so prose is never written into a .py file.
        stripped = text.strip()
        try:
            ast.parse(stripped)
        except (SyntaxError, ValueError):
            return ""
        return stripped

    cleaned_blocks = [block.strip() for block in code_blocks if block.strip()]
    if not cleaned_blocks:
        return text.strip()
    return "\n\n".join(cleaned_blocks) + "\n"


def _run_coroutine_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run a coroutine synchronously, handling both existing and new event loops.

    Args:
        coro: The coroutine to execute.

    Returns:
        The result of the coroutine.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    if not loop.is_running():
        return loop.run_until_complete(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _reasoning_text(message: Any) -> str:
    """The reasoning (thinking) text of a response message, '' when it has none.

    The OpenAI SDK types the chat message without a reasoning field, but keeps
    the extra fields a server like Ollama sends with it, under either name.
    """
    text = getattr(message, "reasoning", None)
    if text is None:
        text = (getattr(message, "model_extra", None) or {}).get("reasoning")
    return text if isinstance(text, str) else ""


def _reasoning_tokens(usage: Any, reasoning: str) -> int:
    """The thinking tokens of a response, from the server's counter or estimated.

    Ollama counts thinking tokens in ``completion_tokens`` but reports no
    counter for them (ollama/ollama#19093), so the only account of the thinking
    a model did is the ``reasoning`` text it returns; the estimate is the 4
    characters per token OpenCode's accounting falls back on too. A server that
    does send ``completion_tokens_details.reasoning_tokens`` wins over the
    estimate; with thinking disabled (the study's ``reasoning_effort=none``)
    both are 0.

    Args:
        usage: The ``response.usage`` object, or None.
        reasoning: The reasoning text of the response message, '' if none.

    Returns:
        The reasoning token count.
    """
    details = getattr(usage, "completion_tokens_details", None) if usage is not None else None
    counted = getattr(details, "reasoning_tokens", None)
    if isinstance(counted, int):
        return counted
    return (len(reasoning) + 3) // 4 if reasoning else 0


def _chunk_text(value: Any) -> str:
    """The text of a streamed delta field, '' when the chunk carries none."""
    return value if isinstance(value, str) else ""


class _StreamAccumulator:
    """Folds the chunks of a streamed completion back into one response.

    The OpenAI-compatible stream carries an answer in pieces: content and
    reasoning text as deltas, tool calls as per-index fragments whose arguments
    arrive in shards, and — with ``stream_options.include_usage`` — a final
    chunk holding only the usage.  Feeding every chunk to ``feed`` lets
    ``response`` build, at any point, an object shaped like a non-streamed
    ``response`` (choices[0].message/finish_reason, usage): complete after the
    stream ran to its end, and still useful after an interruption, when it
    carries the part the model did manage to generate.
    """

    def __init__(self) -> None:
        """Starts an empty accumulation."""
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, dict[str, str]] = {}
        self.finish_reason: str | None = None
        self.usage: Any = None
        self.saw_output = False

    def feed(self, chunk: Any) -> None:
        """Adds one stream chunk to the accumulation.

        Args:
            chunk: A ``ChatCompletionChunk``.
        """
        if getattr(chunk, "usage", None) is not None:
            self.usage = chunk.usage
        for choice in chunk.choices or []:
            if choice.finish_reason:
                self.finish_reason = choice.finish_reason
            delta = choice.delta
            if delta is None:
                continue
            text = _chunk_text(getattr(delta, "content", None))
            thought = _chunk_text(getattr(delta, "reasoning", None))
            if text or thought:
                self.saw_output = True
            self.content.append(text)
            self.reasoning.append(thought)
            for call in getattr(delta, "tool_calls", None) or []:
                self.saw_output = True
                index = getattr(call, "index", None) or 0
                slot = self.calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                if call.id:
                    slot["id"] = call.id
                function = getattr(call, "function", None)
                if function is not None:
                    slot["name"] += _chunk_text(getattr(function, "name", None))
                    slot["arguments"] += _chunk_text(getattr(function, "arguments", None))

    def response(self) -> Any:
        """The accumulated answer, shaped like a non-streamed completion response.

        Returns:
            An object with ``choices[0].message`` (content, reasoning,
            tool_calls), ``choices[0].finish_reason`` and ``usage``.
        """
        calls = [
            SimpleNamespace(
                id=slot["id"] or f"call_{index}",
                type="function",
                function=SimpleNamespace(name=slot["name"], arguments=slot["arguments"]),
            )
            for index, slot in sorted(self.calls.items())
        ]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="".join(self.content) or None,
                        reasoning="".join(self.reasoning) or None,
                        tool_calls=calls or None,
                    ),
                    finish_reason=self.finish_reason,
                )
            ],
            usage=self.usage,
        )


def _cached_tokens(usage: Any) -> int:
    """The prompt tokens a response's usage reports as served from the cache.

    Args:
        usage: The ``response.usage`` object, or None if the server sent none.

    Returns:
        ``usage.prompt_tokens_details.cached_tokens``, 0 when absent (a server
        or model without prefix-cache reporting).
    """
    details = getattr(usage, "prompt_tokens_details", None) if usage is not None else None
    cached = getattr(details, "cached_tokens", None)
    return cached if isinstance(cached, int) else 0


class LLMClient(abc.ABC):
    """Abstract base class for LLM clients."""

    @abc.abstractmethod
    def send(
        self,
        request: RenderedRequest,
        timeout: float | None = None,
        usage: CallUsage | None = None,
    ) -> str | None:
        """Sends a rendered request to the LLM.

        Args:
            request: The request payload.
            timeout: Per-attempt timeout in seconds overriding the configured
                ``request_timeout``; *None* uses the configured value.
            usage: Optional per-call usage that the client fills in.

        Returns:
            The LLM response content or None on failure.
        """

    def send_turn(
        self,
        request: RenderedRequest,
        messages: list[dict],
        usage: CallUsage | None = None,
        *,
        timeout: float | None = None,
        stream: bool = False,
    ) -> Any | None:
        """Sends one turn of a tool-calling conversation.

        Args:
            request: The request whose model and sampling settings to use.
            messages: The conversation so far, in chat-completions format.
            usage: Optional per-call usage that the client fills in.
            timeout: Per-attempt timeout in seconds overriding the configured
                ``request_timeout``; *None* uses the configured value.
            stream: Whether to stream the answer; ``timeout`` then bounds the
                silence between chunks rather than the whole generation.

        Returns:
            The assistant message (content and/or tool calls), or None on failure.

        Raises:
            NotImplementedError: If the client cannot do tool calling.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support tool calling.")

    async def send_async(
        self,
        request: RenderedRequest,
        timeout: float | None = None,
        usage: CallUsage | None = None,
    ) -> str | None:
        """Sends a rendered request asynchronously to the LLM.

        Args:
            request: The request payload.
            timeout: Per-attempt timeout in seconds overriding the configured
                ``request_timeout``; *None* uses the configured value.
            usage: Optional per-call usage that the client fills in.

        Returns:
            The LLM response content or None on failure.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.send, request)

    async def send_batch_async(
        self,
        requests: list[RenderedRequest],
        timeout: float | None = None,
        max_concurrency: int | None = None,
        usages: list[CallUsage] | None = None,
    ) -> list[str | None]:
        """Sends a batch of requests concurrently with bounded concurrency.

        Args:
            requests: The list of RenderedRequests to send.
            timeout: Per-attempt timeout in seconds overriding the configured
                ``request_timeout``; *None* uses the configured value.
            max_concurrency: Maximum number of concurrent requests. Defaults to
                the configured ``max_concurrency``.
            usages: Optional per-request usages, parallel to ``requests``, that the
                client fills in.

        Returns:
            List of LLM response strings in the same order as the requests. A request
            that fails only loses its own response, which is *None*.
        """
        if not requests:
            return []
        if max_concurrency is None:
            max_concurrency = getattr(
                config.configuration.large_language_model, "max_concurrency", 5
            )
        if max_concurrency <= 0:
            max_concurrency = 1

        semaphore = asyncio.Semaphore(max_concurrency)

        async def _send_one(req: RenderedRequest, usage: CallUsage | None) -> str | None:
            async with semaphore:
                if usage is None:
                    return await self.send_async(req, timeout=timeout)
                return await self.send_async(req, timeout=timeout, usage=usage)

        request_usages: list[CallUsage | None] = (
            list(usages) if usages is not None else [None] * len(requests)
        )
        results = await asyncio.gather(
            *list(starmap(_send_one, zip(requests, request_usages, strict=True))),
            return_exceptions=True,
        )
        responses: list[str | None] = []
        for index, result in enumerate(results):
            if isinstance(result, Exception):
                _logger.error(
                    "LLM request %d of %d in batch failed: %s", index + 1, len(requests), result
                )
                usage = request_usages[index]
                if usage is not None:
                    usage.error = usage.error or repr(result)
                    usage.timed_out = usage.timed_out or isinstance(result, TimeoutError)
                responses.append(None)
            elif isinstance(result, BaseException):
                # Cancellation and interpreter shutdown must still abort the batch.
                raise result
            else:
                responses.append(result)
        return responses

    def send_batch(
        self,
        requests: list[RenderedRequest],
        timeout: float | None = None,
        max_concurrency: int | None = None,
    ) -> list[str | None]:
        """Sends a batch of requests concurrently from synchronous code.

        Args:
            requests: The list of RenderedRequests to send.
            timeout: Per-attempt timeout in seconds overriding the configured
                ``request_timeout``; *None* uses the configured value.
            max_concurrency: Maximum number of concurrent requests. Defaults to
                the configured ``max_concurrency``.

        Returns:
            List of LLM response strings in the same order as the requests.
        """
        return _run_coroutine_sync(
            self.send_batch_async(requests, timeout=timeout, max_concurrency=max_concurrency)
        )

    @abc.abstractmethod
    def get_usage(self) -> dict[str, Any]:
        """Returns cumulative usage statistics of the client.

        Returns:
            A dictionary containing calls, input_tokens, output_tokens, time_seconds,
            and calls_with_no_python_code.
        """

    @abc.abstractmethod
    def reset_usage(self) -> None:
        """Resets all usage counters to zero."""

    @abc.abstractmethod
    def cancel_all(self) -> None:
        """Forcefully cancel all in-flight requests and close client connections."""


class OpenAIClient(LLMClient):
    """A thread-safe instance-based OpenAI client."""

    def __init__(self, api_key: SecretStr | None = None, model: str | None = None) -> None:
        """Initializes the OpenAI Client.

        Args:
            api_key: The resolved API key.
            model: The target model name.

        Raises:
            ValueError: If OpenAI is not available.
        """
        if not OPENAI_AVAILABLE:
            raise ValueError(
                "OpenAI API library is not available. Install it with poetry install --with openai."
            )

        self._api_key = api_key or require_api_key()
        self._model = model or get_model_name()

        # Metrics/usage tracking
        self._lock = threading.RLock()
        self._calls = 0
        self._retries = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._reasoning_tokens = 0
        self._cache_read_tokens = 0
        self._time_seconds = 0.0
        self._calls_with_no_python_code = 0
        self._is_cancelled = False
        self._cancel_event = threading.Event()
        # Wall-clock (``time.monotonic``) deadline of the search, set by the search
        # algorithm; requests clamp their timeout to it and give up past it.
        self._search_deadline: float | None = None
        self._logical_queries = 0
        self._endpoint_requests = 0
        self._cache_hits = 0

        # Once a model rejects an explicit temperature of 0, remember it so all future
        # requests from this client skip the doomed attempt and use the fallback directly.
        self._temperature_zero_rejected = False

        # Requests sent per content key, for deriving distinct sampling seeds for
        # repeated requests with the same content.
        self._requests_per_key: dict[str, int] = {}

        # Dynamic exception lists for retrying
        self._rate_limit_errors: tuple[type[Exception], ...] = (openai.RateLimitError,)
        self._timeout_errors: tuple[type[Exception], ...] = (openai.APITimeoutError,)
        self._api_errors: tuple[type[Exception], ...] = (openai.OpenAIError,)

        # Create cache instance
        self._cache = LLMCache()

        # Create client instance
        llm_url = get_llm_url()
        kwargs: dict[str, Any] = {"api_key": self._api_key.get_secret_value()}
        if llm_url:
            kwargs["base_url"] = llm_url
        # The SDK retries internally by default (2 retries = 3 attempts), which would
        # multiply with the retry loop in ``send`` and make a single logical request
        # cost ``max_retries * 3 * request_timeout``.  Retrying is this class's job.
        kwargs["max_retries"] = 0
        self._client_kwargs = kwargs
        self._client = openai.OpenAI(**kwargs)
        self._async_client: openai.AsyncOpenAI | None = None

    @property
    def async_client(self) -> openai.AsyncOpenAI:
        """Returns the AsyncOpenAI client instance (lazily initialized).

        Returns:
            The AsyncOpenAI instance.
        """
        with self._lock:
            if self._async_client is None:
                self._async_client = openai.AsyncOpenAI(**self._client_kwargs)
            return self._async_client

    @property
    def model(self) -> str:
        """Returns the configured model name.

        Returns:
            The model name.
        """
        return self._model

    @property
    def cache(self) -> LLMCache:
        """Returns the LLM cache.

        Returns:
            The cache instance.
        """
        return self._cache

    def get_usage(self) -> dict[str, Any]:
        """Returns LLM usage statistics.

        Returns:
            A dict of metrics.
        """
        with self._lock:
            return {
                "calls": self._calls,
                "retries": self._retries,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "reasoning_tokens": self._reasoning_tokens,
                "cache_read_tokens": self._cache_read_tokens,
                "time_seconds": self._time_seconds,
                "calls_with_no_python_code": self._calls_with_no_python_code,
                "logical_queries": self._logical_queries,
                "endpoint_requests": self._endpoint_requests,
                "cache_hits": self._cache_hits,
            }

    def reset_usage(self) -> None:
        """Resets all usage counters."""
        with self._lock:
            self._calls = 0
            self._retries = 0
            self._logical_queries = 0
            self._endpoint_requests = 0
            self._cache_hits = 0
            self._input_tokens = 0
            self._output_tokens = 0
            self._reasoning_tokens = 0
            self._cache_read_tokens = 0
            self._time_seconds = 0.0
            self._calls_with_no_python_code = 0

    def _sampling_seed(self, request: RenderedRequest) -> int | None:
        """Derives the sampling seed of a request, see ``LLMConfiguration.sampling_seed``.

        Args:
            request: The request to send.

        Returns:
            The seed, or None if sampling seeds are disabled.
        """
        if not config.configuration.large_language_model.sampling_seed:
            return None
        key = request.cache_key()
        with self._lock:
            previous = self._requests_per_key.get(key, 0)
            self._requests_per_key[key] = previous + 1
        material = f"{config.configuration.seeding.seed}:{key}:{previous}"
        digest = hashlib.sha256(material.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF

    def _build_request_kwargs(
        self,
        request: RenderedRequest,
        temperature: float,
        timeout: float | None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "temperature": temperature,
            "max_tokens": request.max_tokens,
            "stop": request.stop,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if timeout is not None:
            kwargs["timeout"] = timeout
        if request.reasoning_effort:
            kwargs["reasoning_effort"] = request.reasoning_effort
        if request.enable_thinking is not None:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": request.enable_thinking}
            }
        return kwargs

    def set_search_deadline(self, deadline: float | None) -> None:
        """Set the wall-clock deadline (``time.monotonic``) of the running search.

        Until then, requests clamp their per-attempt timeout to the time left and
        start no further attempt once it has passed, so an LLM call can no longer
        keep running after the search budget is used up.

        Args:
            deadline: The ``time.monotonic`` point the search ends at, or *None*
                to remove a previously set deadline.
        """
        self._search_deadline = deadline

    def _time_to_deadline(self) -> float | None:
        """Seconds until the search deadline, or *None* when none is set."""
        deadline = self._search_deadline
        if deadline is None:
            return None
        return deadline - time.monotonic()

    def _clamp_to_deadline(self, timeout: float | None) -> float | None:
        """Shrink a per-attempt timeout so an attempt never ends past the deadline.

        Returns:
            The clamped timeout, *None* when no deadline applies or the deadline
            has passed (the caller checks the deadline itself first), or a
            negative number when the deadline has passed.
        """
        left = self._time_to_deadline()
        if left is None:
            return timeout
        if left <= 0:
            return -1.0
        return left if timeout is None else min(timeout, left)

    def _retry_ends_past_deadline(self, wait: float) -> bool:
        """Whether waiting ``wait`` seconds for a retry would pass the deadline."""
        left = self._time_to_deadline()
        return left is not None and wait >= left

    def is_timeout_error(self, exc: BaseException) -> bool:
        """Whether an exception raised while sending a request is a timeout.

        Args:
            exc: The exception.

        Returns:
            True if the exception signals a request timeout.
        """
        return isinstance(exc, (*self._timeout_errors, TimeoutError))

    def _record_response(
        self,
        request: RenderedRequest,
        response: Any,
        elapsed: float,
        call_usage: CallUsage | None = None,
        *,
        cache: bool = True,
        return_message: bool = False,
    ) -> Any:
        usage = getattr(response, "usage", None)
        prompt_tokens = (getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        completion_tokens = (
            (getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        )
        cache_read_tokens = _cached_tokens(usage)

        message = response.choices[0].message
        content = message.content
        reasoning_tokens = _reasoning_tokens(usage, _reasoning_text(message))
        finish_reason = getattr(response.choices[0], "finish_reason", None)

        has_no_code = False
        if content:
            python_markdown = r"```python([\s\S]+?)(?:```|$)"
            if not re.search(python_markdown, content):
                has_no_code = True

        with self._lock:
            self._input_tokens += prompt_tokens
            self._output_tokens += completion_tokens
            self._reasoning_tokens += reasoning_tokens
            self._cache_read_tokens += cache_read_tokens
            self._time_seconds += elapsed
            if has_no_code:
                self._calls_with_no_python_code += 1
        if call_usage is not None:
            call_usage.input_tokens += prompt_tokens
            call_usage.output_tokens += completion_tokens
            call_usage.reasoning_tokens += reasoning_tokens
            call_usage.cache_read_tokens += cache_read_tokens
            call_usage.request_seconds += elapsed
            if finish_reason is not None:
                call_usage.finish_reason = finish_reason

        cache_enabled = getattr(
            config.configuration.large_language_model, "enable_response_caching", False
        )
        if cache and cache_enabled and content is not None:
            self._cache.set(request, content)

        return message if return_message else content

    def _send_streamed_attempt(
        self,
        request: RenderedRequest,
        kwargs: dict[str, Any],
        start_time: float,
        usage: CallUsage | None,
        *,
        return_message: bool,
    ) -> Any:
        """Runs one streamed attempt and folds its chunks into one answer.

        A stream that dies BEFORE it produced anything re-raises: nothing was
        learned, so the caller's retry policy decides.  A stream that dies
        AFTER partial output is not worth retrying: the endpoint was alive and
        answering, and the conversation rather needs the part generated (a
        cut-off turn continues from its own text), so the partial answer is
        recorded and returned.  The reading also stops at the search deadline,
        keeping the same promise the non-streamed clamped timeouts make.

        Args:
            request: The RenderedRequest payload.
            kwargs: The built chat-completions arguments (sans stream flags).
            start_time: ``time.perf_counter()`` of the attempt's start.
            usage: The per-call usage to fill in, or None.
            return_message: Whether to return the message, not just its content.

        Returns:
            The assistant message with ``return_message``, its content
            otherwise.

        Raises:
            Exception: Whatever the stream raised before any output.
        """
        accumulator = _StreamAccumulator()
        interrupted: Exception | None = None
        try:
            with self._client.chat.completions.create(
                **kwargs, stream=True, stream_options={"include_usage": True}
            ) as stream:
                for chunk in stream:
                    accumulator.feed(chunk)
                    if (left := self._time_to_deadline()) is not None and left <= 0:
                        interrupted = TimeoutError("The search budget ended mid-stream.")
                        break
        except Exception as error:
            if not accumulator.saw_output:
                raise
            interrupted = error
        elapsed = time.perf_counter() - start_time
        if interrupted is not None and not accumulator.saw_output:
            raise interrupted
        if interrupted is not None and usage is not None:
            usage.error = repr(interrupted)
            usage.timed_out = self.is_timeout_error(interrupted)
        return self._record_response(
            request,
            accumulator.response(),
            elapsed,
            usage,
            cache=False,
            return_message=return_message,
        )

    def _handle_retry_error(
        self,
        *,
        exc: Exception,
        attempt: int,
        max_attempts: int,
        base_backoff: float,
        request_budget: float,
        request_started: float,
        timeout: float | None,
        usage: CallUsage | None = None,
    ) -> float:
        if usage is not None:
            usage.error = repr(exc)
            usage.timed_out = self.is_timeout_error(exc)
        is_rate_limit = self._rate_limit_errors and isinstance(exc, self._rate_limit_errors)
        is_timeout = self._timeout_errors and isinstance(exc, self._timeout_errors)
        is_api_err = self._api_errors and isinstance(exc, self._api_errors)

        if not (is_rate_limit or is_timeout or is_api_err):
            raise exc

        if is_rate_limit:
            label = "RateLimit"
            jitter = 3.0
        elif is_timeout:
            label = "Timeout"
            jitter = 2.0
        else:
            label = "APIError"
            jitter = 2.0

        wait = base_backoff * (2 ** min(attempt - 1, 6)) + random.uniform(0, jitter)  # noqa: S311
        _logger.warning(
            "LLM %s on attempt %d/%d, retrying in %.1fs: %s",
            label,
            attempt,
            max_attempts,
            wait,
            exc,
        )
        if attempt >= max_attempts:
            _logger.error("LLM retries exhausted.")
            raise exc
        if not _retry_fits_in_budget(
            budget=request_budget,
            elapsed=time.perf_counter() - request_started,
            wait=wait,
            timeout=timeout,
        ):
            _logger.error(
                "LLM request budget of %.0fs exhausted after %d attempt(s); "
                "giving up instead of retrying.",
                request_budget,
                attempt,
            )
            raise exc
        with self._lock:
            self._retries += 1
        if usage is not None:
            usage.retries += 1
        return wait

    def _wait_before_retry(self, seconds: float) -> bool:
        """Waits the back-off before the next attempt of a synchronous request.

        Args:
            seconds: The back-off to wait.

        Returns:
            True if ``cancel_all`` ended the wait early.
        """
        return self._cancel_event.wait(seconds)

    async def _wait_before_retry_async(self, seconds: float) -> None:
        """Waits the back-off before the next attempt of an asynchronous request.

        Args:
            seconds: The back-off to wait.
        """
        await asyncio.sleep(seconds)

    def send(
        self,
        request: RenderedRequest,
        timeout: float | None = None,
        usage: CallUsage | None = None,
    ) -> str | None:
        """Sends a query to OpenAI with retry policy, timeout, and usage tracking.

        Args:
            request: The RenderedRequest payload.
            timeout: Per-attempt timeout in seconds overriding the configured
                ``request_timeout``; *None* uses the configured value.
            usage: Optional per-call usage that the client fills in.

        Returns:
            The response string, or None if failed.
        """
        return self._send_impl(request, timeout=timeout, usage=usage)

    def send_turn(
        self,
        request: RenderedRequest,
        messages: list[dict],
        usage: CallUsage | None = None,
        *,
        timeout: float | None = None,
        stream: bool = False,
    ) -> Any | None:
        """Sends one turn of a tool-calling conversation.

        Args:
            request: The request whose model and sampling settings to use; its
                ``tools`` are sent with the turn.
            messages: The conversation so far, in chat-completions format.
            usage: Optional per-call usage that the client fills in.
            timeout: Per-attempt timeout in seconds overriding the configured
                ``request_timeout``; *None* uses the configured value.
            stream: Whether to stream the answer (SSE chunks folded back into
                one message). Then ``timeout`` bounds the silence between
                chunks, not the length of the generation.

        Returns:
            The assistant message (content and/or tool calls), or None on failure.
        """
        return self._send_impl(
            request,
            timeout=timeout,
            usage=usage,
            messages=messages,
            return_message=True,
            stream=stream,
        )

    def _send_impl(  # noqa: C901, PLR0914, PLR0915
        self,
        request: RenderedRequest,
        *,
        timeout: float | None = None,
        usage: CallUsage | None = None,
        messages: list[dict] | None = None,
        return_message: bool = False,
        stream: bool = False,
    ) -> Any:
        """Sends a request, optionally as one turn of a tool-calling conversation.

        Args:
            request: The RenderedRequest payload (model and sampling settings).
            timeout: Per-attempt timeout override.
            usage: Optional per-call usage that the client fills in.
            messages: The conversation of a tool-calling turn; None sends the
                request's own messages, which may then be response-cached.
            return_message: Whether to return the assistant message (with its tool
                calls) instead of only its text content.
            stream: Whether to stream the answer; the chunks are folded back
                into one response, ``timeout`` then bounds the silence between
                chunks, and a stream interrupted after it started producing
                answers with the part generated so far.

        Returns:
            The response content, or the assistant message with ``return_message``,
            or None if failed.
        """
        cached_only = messages is None
        with self._lock:
            self._logical_queries += 1

        if self._is_cancelled:
            return None
        left = self._time_to_deadline()
        if left is not None and left <= 0:
            _logger.info("Search budget used up; not sending the LLM request.")
            return None

        if (
            cached_only
            and request.tools is None
            and getattr(config.configuration.large_language_model, "enable_response_caching", False)
        ):
            cached = self._cache.get(request)
            if cached is not None:
                with self._lock:
                    self._cache_hits += 1
                return cached

        max_attempts = config.configuration.large_language_model.max_retries
        base_backoff = 2.0
        if timeout is None:
            timeout = config.configuration.large_language_model.request_timeout
        request_budget = config.configuration.large_language_model.max_request_time
        request_started = time.perf_counter()

        with self._lock:
            self._calls += 1
        seed = self._sampling_seed(request)

        temperature = request.temperature
        with self._lock:
            if temperature == 0 and self._temperature_zero_rejected:
                temperature = _TEMPERATURE_FALLBACK
        temperature_fallback_applied = False

        for attempt in range(1, max_attempts + 1):
            start_time = time.perf_counter()
            attempt_timeout = self._clamp_to_deadline(timeout)
            if attempt_timeout is not None and attempt_timeout < 0:
                _logger.info("Search budget used up; giving up the LLM request.")
                return None
            try:
                kwargs = self._build_request_kwargs(request, temperature, attempt_timeout, seed)
                if messages is not None:
                    kwargs["messages"] = messages
                if request.tools:
                    kwargs["tools"] = request.tools
                    kwargs["tool_choice"] = "auto"
                with self._lock:
                    self._endpoint_requests += 1
                if stream:
                    return self._send_streamed_attempt(
                        request,
                        kwargs,
                        start_time,
                        usage,
                        return_message=return_message,
                    )
                response = self._client.chat.completions.create(**kwargs)
                elapsed = time.perf_counter() - start_time
                return self._record_response(
                    request,
                    response,
                    elapsed,
                    usage,
                    cache=cached_only,
                    return_message=return_message,
                )
            except Exception as exc:  # noqa: BLE001
                if self._is_cancelled:
                    return None
                elapsed = time.perf_counter() - start_time
                with self._lock:
                    self._time_seconds += elapsed

                if (
                    temperature == 0
                    and not temperature_fallback_applied
                    and _is_temperature_unsupported_error(exc)
                ):
                    temperature_fallback_applied = True
                    temperature = _TEMPERATURE_FALLBACK
                    with self._lock:
                        self._temperature_zero_rejected = True
                    _logger.warning(
                        "Model %r rejected temperature=0; using temperature=%s for this "
                        "and all future requests from this client.",
                        request.model,
                        _TEMPERATURE_FALLBACK,
                    )
                    continue

                wait = self._handle_retry_error(
                    exc=exc,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    base_backoff=base_backoff,
                    request_budget=request_budget,
                    request_started=request_started,
                    timeout=timeout,
                    usage=usage,
                )
                if self._retry_ends_past_deadline(wait):
                    _logger.info(
                        "Search budget used up; not retrying the LLM request.",
                    )
                    return None
                if self._wait_before_retry(wait):
                    return None

        return None

    async def send_async(  # noqa: C901, PLR0914, PLR0915
        self,
        request: RenderedRequest,
        timeout: float | None = None,
        usage: CallUsage | None = None,
    ) -> str | None:
        """Sends a query asynchronously to OpenAI with retry policy, timeout, and usage tracking.

        Args:
            request: The RenderedRequest payload.
            timeout: Per-attempt timeout in seconds overriding the configured
                ``request_timeout``; *None* uses the configured value.
            usage: Optional per-call usage that the client fills in.

        Returns:
            The response string, or None if failed.
        """
        with self._lock:
            self._logical_queries += 1

        if self._is_cancelled:
            return None
        left = self._time_to_deadline()
        if left is not None and left <= 0:
            _logger.info("Search budget used up; not sending the LLM request.")
            return None

        if getattr(config.configuration.large_language_model, "enable_response_caching", False):
            cached = self._cache.get(request)
            if cached is not None:
                with self._lock:
                    self._cache_hits += 1
                return cached

        max_attempts = config.configuration.large_language_model.max_retries
        base_backoff = 2.0
        if timeout is None:
            timeout = config.configuration.large_language_model.request_timeout
        request_budget = config.configuration.large_language_model.max_request_time
        request_started = time.perf_counter()

        with self._lock:
            self._calls += 1
        seed = self._sampling_seed(request)

        temperature = request.temperature
        with self._lock:
            if temperature == 0 and self._temperature_zero_rejected:
                temperature = _TEMPERATURE_FALLBACK
        temperature_fallback_applied = False

        for attempt in range(1, max_attempts + 1):
            start_time = time.perf_counter()
            attempt_timeout = self._clamp_to_deadline(timeout)
            if attempt_timeout is not None and attempt_timeout < 0:
                _logger.info("Search budget used up; giving up the LLM request.")
                return None
            try:
                kwargs = self._build_request_kwargs(request, temperature, attempt_timeout, seed)
                with self._lock:
                    self._endpoint_requests += 1
                response = await self.async_client.chat.completions.create(**kwargs)
                elapsed = time.perf_counter() - start_time
                return self._record_response(request, response, elapsed, usage)
            except Exception as exc:  # noqa: BLE001
                if self._is_cancelled:
                    return None
                elapsed = time.perf_counter() - start_time
                with self._lock:
                    self._time_seconds += elapsed

                if (
                    temperature == 0
                    and not temperature_fallback_applied
                    and _is_temperature_unsupported_error(exc)
                ):
                    temperature_fallback_applied = True
                    temperature = _TEMPERATURE_FALLBACK
                    with self._lock:
                        self._temperature_zero_rejected = True
                    _logger.warning(
                        "Model %r rejected temperature=0; using temperature=%s for this "
                        "and all future requests from this client.",
                        request.model,
                        _TEMPERATURE_FALLBACK,
                    )
                    continue

                wait = self._handle_retry_error(
                    exc=exc,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    base_backoff=base_backoff,
                    request_budget=request_budget,
                    request_started=request_started,
                    timeout=timeout,
                    usage=usage,
                )
                if self._retry_ends_past_deadline(wait):
                    _logger.info(
                        "Search budget used up; not retrying the LLM request.",
                    )
                    return None
                await self._wait_before_retry_async(wait)

        return None

    def cancel_all(self) -> None:
        """Forcefully cancel all in-flight requests and close client connections."""
        with self._lock:
            self._is_cancelled = True
        self._cancel_event.set()
        if hasattr(self, "_client") and self._client is not None:
            _interrupt_open_requests(self._client)
            try:
                self._client.close()
            except Exception:
                _logger.exception("Error closing OpenAI sync client.")
        with self._lock:
            if hasattr(self, "_async_client") and self._async_client is not None:
                try:
                    _run_coroutine_sync(self._async_client.close())
                except Exception:
                    _logger.exception("Error closing OpenAI async client.")
