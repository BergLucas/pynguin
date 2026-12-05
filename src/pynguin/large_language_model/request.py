# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#

"""Provides the request representation for LLM interactions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class RenderedRequest:
    """A fully rendered request ready to be sent to an LLM."""

    messages: list[dict[str, str]]
    """The messages representing the chat history/context."""

    model: str
    """The name of the model to use."""

    temperature: float
    """The temperature for the request."""

    max_tokens: int | None = None
    """The maximum number of tokens to generate."""

    stop: list[str] | None = None
    """Up to 4 sequences where the API will stop generating further tokens."""

    enable_thinking: bool | None = False
    """Whether to request reasoning ("thinking") output from the model via
    ``chat_template_kwargs``. Defaults to ``False``, suppressing reasoning output.
    ``None`` omits the field from the request entirely, leaving the provider's
    default behaviour unchanged."""

    tools: list[dict] | None = None
    """The tools the model may call, in OpenAI function-calling format; None for a
    request without tools. Requests with tools are not response-cached: their
    exchange depends on the tool results the endpoint's model reacts to."""

    reasoning_effort: str = ""
    """The OpenAI-compatible ``reasoning_effort`` parameter to send with the request
    (see ``LLMConfiguration.reasoning_effort``); empty omits it. This is the way to
    disable reasoning on Ollama, which ignores ``enable_thinking``."""

    def cache_key(self) -> str:
        """Computes a stable SHA-256 hash key of the request for caching.

        Returns:
            The SHA-256 hash key.
        """
        data = {
            "messages": self.messages,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stop": self.stop,
            "enable_thinking": self.enable_thinking,
            "tools": self.tools,
            "reasoning_effort": self.reasoning_effort,
        }
        serialized = json.dumps(data, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
