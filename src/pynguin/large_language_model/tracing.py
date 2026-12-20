# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Structured traces and outcome statistics for individual LLM calls.

Every logical LLM call made through ``LLMAgent`` (one prompt, including the
retries the client performs for it) is described by an :class:`LLMCallRecord`.
Calls that use an LLM client directly are not traced and not counted in the
outcome runtime variables: LLM type inference and the refinement calls
(``refinement.llm_client``).  When
``large_language_model.trace_dir`` is set, each record is appended as one JSON
line to ``llm_calls.jsonl`` in that directory.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import json
import logging
import threading
import uuid
from pathlib import Path
from typing import Any

import pynguin.configuration as config
import pynguin.utils.statistics.stats as stat
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

_logger = logging.getLogger(__name__)

TRACE_FILE_NAME = "llm_calls.jsonl"

# Serialises trace writes and the read-modify-write of the outcome counters, which
# several threads (search thread, background LLM worker) may update concurrently.
_LOCK = threading.Lock()


class CallPurpose(str, enum.Enum):
    """Why an LLM call was made."""

    INITIAL = "initial"
    """Pre-search generation of tests for the whole module."""

    UNCOVERED_TARGETS = "uncovered-targets"
    """Pre-search query for the targets the initial population leaves uncovered."""

    STALL = "stall"
    """Query for uncovered targets after the search stalled."""

    PRODUCER = "producer"
    """Query for uncovered targets by the continuous producer during the search."""

    HARNESS = "harness"
    """One assistant turn of the LLM_HARNESS conversation (a tool call or the answer)."""

    REPAIR = "repair"
    """Follow-up asking the LLM to fix its previous response."""

    OTHER = "other"
    """Any call outside the search (assertions, local search, ...)."""


class CallOutcome(str, enum.Enum):
    """How a logical LLM call ended."""

    OK = "ok"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CACHE_HIT = "cache_hit"


_OUTCOME_STATISTICS: dict[CallOutcome, RuntimeVariable] = {
    CallOutcome.OK: RuntimeVariable.LLMCallsSucceeded,
    CallOutcome.FAILED: RuntimeVariable.LLMCallsFailed,
    CallOutcome.TIMEOUT: RuntimeVariable.LLMCallsTimedOut,
}


@dataclasses.dataclass
class CallUsage:
    """Usage of a single logical call, filled in by the client while it sends it."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    """Tokens the model spent thinking, estimated from the reasoning text the
    server returned (``completion_tokens`` includes them, but Ollama reports no
    counter for them, so they cannot be read from the usage)."""
    cache_read_tokens: int = 0
    """Prompt tokens the server answered from its prefix cache
    (``usage.prompt_tokens_details.cached_tokens``)."""
    request_seconds: float = 0.0
    """Wall-clock seconds the endpoint spent answering (all retries): what
    tokens-per-second divides by; the trace's ``latency_seconds`` additionally
    covers the local work done for the call."""
    finish_reason: str | None = None
    """The finish reason of the last attempt's answer (``stop``, ``length``,
    ``tool_calls``, ...), None when the client does not report one. A streamed
    turn that hit the request's output-token cap ends with ``length``."""
    retries: int = 0
    error: str | None = None
    """The last error raised while sending the request, if any."""
    timed_out: bool = False
    """Whether that last error was a timeout."""


@dataclasses.dataclass
class LLMCallRecord:
    """Everything that is known about one logical LLM call."""

    purpose: str
    prompt: list[dict[str, str]]
    targets: list[str] = dataclasses.field(default_factory=list)
    population_tests: list[str] = dataclasses.field(default_factory=list)
    """The ids of the population tests the prompt shows (see ``population_tests``)."""
    call_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = dataclasses.field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    response: str | None = None
    latency_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    """Estimated thinking tokens, see :attr:`CallUsage.reasoning_tokens`."""
    cache_read_tokens: int = 0
    """Prompt tokens served from the server's prefix cache, see
    :attr:`CallUsage.cache_read_tokens`."""
    request_seconds: float = 0.0
    """Seconds the endpoint spent answering this call, see
    :attr:`CallUsage.request_seconds`."""
    finish_reason: str | None = None
    """Why the answer ended (``stop``, ``length``, ``tool_calls``, ...); None
    when the client sent no reason. ``length`` marks a turn cut off by the
    output-token cap, which the harness conversation continues from."""
    retries: int = 0
    outcome: CallOutcome = CallOutcome.FAILED
    error: str | None = None
    deserialization: dict[str, Any] | None = None
    """Parse status and statement disposition counts, if the response was parsed."""
    repair_attempt: int = 0
    """0 for an original call, ``n`` for the ``n``-th repair of it."""
    parent_call_id: str | None = None
    """The call whose response a repair call asks the LLM to fix."""
    context_chars: int | None = None
    """The size, in characters, of the module context in the prompt; None if the
    prompt includes no module context (e.g. a repair call)."""
    tool_calls: list[dict[str, Any]] | None = None
    """The context-tool calls of this logical call (name, arguments, result size);
    None when the exchange used no tools."""

    def to_json(self) -> str:
        """Serialises the record as a single JSON line.

        Returns:
            The JSON representation of the record.
        """
        data = dataclasses.asdict(self)
        data["outcome"] = self.outcome.value
        return json.dumps(data, ensure_ascii=False, default=str)


def track_outcome(outcome: CallOutcome) -> None:
    """Counts a finished call in the outcome runtime variables.

    Cache hits are counted by ``TotalLLMCacheHits`` instead, so succeeded, failed,
    timed-out calls and cache hits add up to the logical queries.

    Args:
        outcome: The outcome of the call.
    """
    variable = _OUTCOME_STATISTICS.get(outcome)
    if variable is not None:
        count(variable)


_context_totals = {"chars": 0, "calls": 0}


def track_context_chars(chars: int) -> None:
    """Adds a call's module context size to the run-wide mean ``LLMContextChars``.

    Args:
        chars: The size of the call's module context, in characters.
    """
    with _LOCK:
        _context_totals["chars"] += chars
        _context_totals["calls"] += 1
        stat.set_output_variable_for_runtime_variable(
            RuntimeVariable.LLMContextChars,
            _context_totals["chars"] / _context_totals["calls"],
        )


def reset_context_chars() -> None:
    """Resets the run-wide totals behind ``LLMContextChars``."""
    with _LOCK:
        _context_totals["chars"] = 0
        _context_totals["calls"] = 0


def count(variable: RuntimeVariable, value: float = 1) -> None:
    """Adds to a numeric runtime variable from any thread.

    Args:
        variable: The runtime variable.
        value: The value to add.
    """
    with _LOCK:
        stat.add_to_runtime_variable(variable, value)


def write_record(record: LLMCallRecord) -> None:
    """Appends a record to the trace file if tracing is enabled.

    Args:
        record: The record to write.
    """
    trace_dir = config.configuration.large_language_model.trace_dir
    if not trace_dir:
        return
    try:
        path = Path(trace_dir).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        line = record.to_json() + "\n"
        with _LOCK, (path / TRACE_FILE_NAME).open(mode="a", encoding="utf-8") as file:
            file.write(line)
    except OSError:
        _logger.exception("Could not write LLM call trace to %s", trace_dir)
