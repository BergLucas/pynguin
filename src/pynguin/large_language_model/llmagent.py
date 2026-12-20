# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""This module generates unit tests for a given module using OpenAI's language model."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import inspect
import json
import logging
import threading
import time
from itertools import starmap
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

with contextlib.suppress(ImportError):
    import openai  # noqa: F401

import pynguin.configuration as config
import pynguin.utils.statistics.stats as stat
from pynguin.analyses.module import import_module
from pynguin.large_language_model.client import (
    OpenAIClient,
    _run_coroutine_sync,
    extract_python_code,
)
from pynguin.large_language_model.context import (
    TRUNCATION_MARKER,
    build_module_context,
    read_module_source,
)
from pynguin.large_language_model.llmtestcasehandler import LLMTestCaseHandler
from pynguin.large_language_model.prompts.assertiongenerationprompt import (
    AssertionGenerationPrompt,
)
from pynguin.large_language_model.prompts.constantpoolprompt import ConstantPoolPrompt
from pynguin.large_language_model.prompts.localsearchprompt import LocalSearchPrompt
from pynguin.large_language_model.prompts.objectpoolprompt import ObjectPoolPrompt
from pynguin.large_language_model.prompts.testcasegenerationprompt import (
    TestCaseGenerationPrompt,
)
from pynguin.large_language_model.prompts.uncoveredtargetsprompt import (
    UncoveredTargetsPrompt,
)
from pynguin.large_language_model.tools import (
    API_LIMIT,
    COVERAGE_LIMIT,
    MAX_LINES,
    OUTLINE_LIMIT,
    ModuleContextTools,
)
from pynguin.large_language_model.tracing import (
    CallOutcome,
    CallPurpose,
    CallUsage,
    LLMCallRecord,
    count,
    track_context_chars,
    track_outcome,
    write_record,
)
from pynguin.refinement.api_signatures import describe_module_api
from pynguin.refinement.sut_inspector import SUTInspector
from pynguin.utils.naming import canonical_module_name, get_module_alias
from pynguin.utils.openai_key_resolver import get_model_name, require_api_key  # noqa: F401
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from types import ModuleType

    from pynguin.large_language_model.prompts.prompt import Prompt
    from pynguin.large_language_model.request import RenderedRequest
    from pynguin.large_language_model.targets import TargetDiagnosis
    from pynguin.utils.generic.genericaccessibleobject import (
        GenericCallableAccessibleObject,
    )
    from pynguin.utils.report import LineAnnotation

_logger = logging.getLogger(__name__)

# Several LLMAgent instances exist in one run (search, seeding, assertion generation, ...)
# and may report concurrently, so their contributions to the shared totals are serialised.
_STATS_LOCK = threading.Lock()

# Consecutive refused repeat calls after which the context tools are withdrawn:
# a model that keeps repeating a refused read (measured with small models: 50
# identical calls in a row) has nothing more to learn from them.
_MAX_REPEAT_REFUSALS = 3

# Consecutive tool calls in a row that either answered exactly alike, or were the
# previous call resent, after which the conversation is ended: even the
# withdrawals do not break such a loop (measured: a model that called a withdrawn
# tool 52 times, and one that re-submitted the same code 50 times).
_MAX_IDENTICAL_RESULTS = 5

# When the conversation grows past this many characters, the oldest tool results
# are retired to one-line placeholders (their content only, so the assistant/
# tool message pairing stays valid): a weak model drowns in old coverage dumps
# and re-reads what it already read (measured).  Like the context compaction of
# coding agents, the model can always fetch a retired result again with a tool.
# Measured on the cluster: sessions peaked at 60-100k characters, just under the
# old 150k bound, so compaction never fired and turns grew to 400+ s of prefill;
# 40k characters (~10k tokens) keeps every turn small.
_COMPACT_AFTER_CHARS = 40_000
# The newest messages compaction never touches.
_COMPACT_KEEP_RECENT = 12
# How many messages past the keep window must accumulate before compaction
# advances: it retires them in one WAVE and then stays put. Rewriting one
# message per turn instead (the pre-wave behaviour) moves the prefix-cache
# break point forward every turn, so ollama re-prefilled the whole suffix
# (measured r10: cache hit fell to 12-25% of the prefill once a long answer
# pushed the conversation past the threshold; the append-only agent arm keeps
# ~90%). A stable prefix between waves costs the few extra messages of one
# wave and buys back the rest of the session.
_COMPACT_WAVE_MESSAGES = 12

# Context-tool reads AND probes a model may spend on an empty suite before
# further reads and probes are refused until it writes a test. The agent arm
# writes its first file within two turns; harness models that spent the session
# exploring (measured: 58 probes for one module, 0 submits) bank nothing, while
# an early submission keeps its coverage whatever happens later. The refusal
# lifts the moment the suite is non-empty.
_WRITE_FIRST_AFTER_CALLS = 4

# How often a stuck conversation is restarted from a fresh context before the
# session ends.  A stuck model (identical calls or answers in a row) is stuck on
# its own history: it re-reads the last answer and copies it.  Starting over
# takes away the thing it is copying while everything it learned durably (the
# suite, the archive, the search) stays; a model that loops again in a clean
# context was out of ideas, not distracted, and the session ends.
_MAX_STUCK_RESTARTS = 1

# The message that opens a restarted conversation (the original prompt messages
# followed by this): the model must know its previous attempt exists, or it
# re-reads the whole module from scratch instead of building on the suite.
_FRESH_CONTEXT_NOTICE = (
    "Your previous session on this module ended in a loop of repeated tool"
    " calls, so this is a fresh conversation. Everything from it is still"
    " there: your suite (see read_suite), the tests Pynguin kept, and your"
    " remaining budget (budget_left). Do NOT re-read the module from the"
    " start: read_suite and get_coverage_overview tell you where you stand."
    " Repeat calls answer identically and a second loop ends the session:"
    " vary what you do -- fix a failing test with replace_test, probe"
    " something you have not probed, or call run_search."
)

# The message sent after a streamed turn cut off at the output-token cap
# (``finish_reason=length``). The partial answer stays in the conversation as
# the assistant message it is continuing from -- the endpoint re-prefills it,
# so the model sees its own unfinished sentence/test and picks it up mid-word.
# The notice keeps it from wasting the continuation on recap or apology (the
# wording opencode's continuation uses), and drops a half-emitted tool call:
# its arguments are truncated JSON that cannot be served, so the model must
# re-emit it, smaller.
_OUTPUT_LIMIT_NOTICE = (
    "Your last response hit the output token limit and was cut off. Continue"
    " from where it stopped: do not apologize, recap, or repeat what you"
    " already wrote. If you were writing tests, one test per call from now"
    " on (replace_test); if you were calling a tool, re-send that call in"
    " full but smaller."
)

# Appended to the notice when the algorithm kept the cut-off text: the model
# can bank it as-is through its use_backup tool instead of regenerating it.
_BACKUP_SAVED_NOTICE = (
    " What you had written is kept: call use_backup(mode='append' or"
    " 'overwrite') to take it, or ignore it and continue writing."
)


@dataclasses.dataclass
class _HarnessToolState:
    """The tool side of the harness conversation: the offered schemas and their budgets.

    The harness always offers all context tools. They share one call budget
    (``context_tools_max_calls``, unlimited by default): once a set budget is spent
    they are withdrawn from the conversation and further calls are refused with a
    notice, while the harness tools stay available so the model can still work
    with what it has.
    """

    schemas: list[dict]
    """The tool schemas currently offered with every turn."""

    context_names: set[str]
    """The names of the context tools (served from the toolkit)."""

    handlers: dict[str, Any]
    """The harness tool handlers, by name."""

    toolkit: ModuleContextTools | None
    """Serves the context tools, or None when they are not available."""

    context_calls: int = 0
    """How many context-tool calls have been served."""

    context_withdrawn: bool = False
    """Whether the context tools hit their budget and were withdrawn."""

    seen_context_calls: set[str] = dataclasses.field(default_factory=set)
    """The (name, arguments) context calls already served since the last
    submission.  Serving one twice answers identically and only burns budget, so
    repeats are refused; ``submit_suite`` and ``run_search`` clear the set
    because they change what the coverage tools answer."""

    repeat_refusals: int = 0
    """How many context calls in a row were refused as repeats; once
    ``_MAX_REPEAT_REFUSALS`` is reached the context tools are withdrawn."""

    withdraw_notice: str = ""
    """The message a withdrawn context call answers with, set when withdrawn."""

    last_result: str | None = None
    """The previous call's result, to spot a model stuck on identical answers."""

    identical_results: int = 0
    """How many calls in a row answered exactly like the one before them."""

    last_call: str | None = None
    """The previous call's (name, arguments), to spot a model stuck on re-sending
    the same call (e.g. re-submitting the same code, whose answers differ only in
    the round counter)."""

    identical_calls: int = 0
    """How many calls in a row were exactly the previous call resent."""

    suite_is_empty: Callable[[], bool] | None = None
    """Tells whether the model's suite still holds no test. When it does, and
    the model has spent ``_WRITE_FIRST_AFTER_CALLS`` reads or probes, further
    reads and probes are refused until it writes one (see that constant)."""

    def _write_first_refusal(self) -> str:
        """Answers a context read or probe from a model that read but never wrote.

        `run_python` counts toward the read budget: a probe answers in a few
        hundred characters, but a session that probes its way past the budget
        without writing one test banks nothing either (measured: a 2b session
        with 58 probes and 0 tests, a 27b session with 19, both ending with an
        empty suite). Once the guard fires, reads AND probes are refused: the
        only unblocked calls left are the ones that write.

        Returns:
            The refusal message once the exploration budget for an empty suite
            is spent, or '' when the call may be served.
        """
        if self.context_calls < _WRITE_FIRST_AFTER_CALLS or self.suite_is_empty is None:
            return ""
        try:
            empty = self.suite_is_empty()
        except Exception:  # noqa: BLE001 - a broken probe must not kill the session
            return ""
        if not empty:
            return ""
        return (
            f"You spent {self.context_calls} reads and probes and your suite"
            " still has no test. Write one now: end your next message with a"
            " ```python block holding the suite and call write_suite (or add"
            " one test with replace_test(name, code)) from what you have"
            " already seen, then submit it with submit_suite. Tests bank their"
            " coverage the moment they run, so an early imperfect test is worth"
            " more than another read; after submitting, reads and probes are"
            " yours again (and a failing test is exactly what a probe is for)."
        )

    def _refuse_context_call(self, name: str, key: str, max_calls: int | None) -> str:
        """Whether a context call must be refused, and with what.

        The three refusals a context read can meet, in order: the tools are
        withdrawn (budget spent or repeat-looped), the model read its way to a
        full context without ever writing a test (write-first guard), or this
        exact call was already served (repeat guard).

        Args:
            name: The context tool being called.
            key: The call's (name, arguments) identity.
            max_calls: The configured context-call budget, for the notice.

        Returns:
            The refusal message, or '' when the call may be served.
        """
        if self.context_withdrawn:
            return self.withdraw_notice or (
                f"Context-tool budget of {max_calls} calls exhausted: work on "
                "from what you already read, or run and submit tests."
            )
        if refusal := self._write_first_refusal():
            return refusal
        if key in self.seen_context_calls:
            return self._refuse_repeat(name)
        return ""

    def _refusal_for(self, name: str, key: str, max_calls: int | None) -> str:
        """The refusal a call meets before it is served, or '' when served.

        A context read goes through the three context refusals; `run_python`
        only meets the write-first guard, which counts it (probing an empty
        suite explores without banking, see _write_first_refusal).

        Args:
            name: The tool being called.
            key: The call's (name, arguments) identity.
            max_calls: The configured context-call budget, for the notice.

        Returns:
            The refusal message, or '' when the call may be served.
        """
        if name in self.context_names:
            return self._refuse_context_call(name, key, max_calls)
        if name == "run_python":
            return self._write_first_refusal()
        return ""

    def serve(
        self,
        calls: list[dict],
        messages: list[dict],
        *,
        answer: str = "",
    ) -> list[dict]:
        """Serves one assistant turn's tool calls, appending the results to the messages.

        Args:
            calls: The serialised tool calls of the assistant message.
            messages: The conversation; the tool results are appended to it.
            answer: The text part of the assistant message the calls come with;
                handler tools that read the model's prose (``write_suite``) get
                it under the reserved ``__answer__`` argument key.

        Returns:
            The tool-call log for the trace (name, arguments, and the full result
            with its size).
        """
        max_calls = config.configuration.large_language_model.context_tools_max_calls
        budget = max_calls if max_calls is not None and max_calls > 0 else None
        log: list[dict] = []
        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            key = f"{name}|{arguments or ''}"
            if refusal := self._refusal_for(name, key, max_calls):
                result = refusal
            else:
                self.repeat_refusals = 0
                try:
                    parsed = json.loads(arguments or "{}")
                except json.JSONDecodeError:
                    parsed = None
                if name in self.handlers:
                    parsed = self._with_answer(name, parsed, answer)
                    try:
                        result = str(
                            self.handlers[name](parsed if isinstance(parsed, dict) else {})
                        )
                    except Exception as e:
                        _logger.exception("Harness tool %s failed", name)
                        result = f"{name} failed: {e!r}. Try again with corrected arguments."
                    if name == "run_python":
                        # A probe explores the module: it spends the write-first
                        # budget like a context read (see _write_first_refusal).
                        self.context_calls += 1
                    if name in {"submit_suite", "run_search"}:
                        # The suite changed: coverage views are worth re-reading.
                        self.seen_context_calls.clear()
                elif name in self.context_names and self.toolkit is not None:
                    self.context_calls += 1
                    self.seen_context_calls.add(key)
                    result = self.toolkit.call(name, parsed)
                    if budget is not None and self.context_calls >= budget:
                        self.context_withdrawn = True
                        self.schemas = [
                            schema
                            for schema in self.schemas
                            if schema["function"]["name"] not in self.context_names
                        ]
                else:
                    result = f"Unknown tool {name!r}; use one of {sorted(self.handlers)}."
            self._log_call(log, name, arguments, result)
            messages.append(_tool_message(call["id"], result))
        return log

    @staticmethod
    def _with_answer(name: str, parsed: Any, answer: str) -> Any:
        """The arguments of a call that reads the answer's prose for its payload.

        The commit flavour of ``write_suite`` (no ``code`` argument) takes its
        suite from the message's last ```python block, so the answer text is
        handed to the handler under the reserved ``__answer__`` key.

        Args:
            name: The tool being served.
            parsed: The JSON-decoded arguments (a dict, or None).
            answer: The text part of the assistant message.

        Returns:
            The arguments to pass to the handler.
        """
        if (
            name == "write_suite"
            and isinstance(parsed, dict)
            and answer
            and not str(parsed.get("code") or "").strip()
        ):
            return {**parsed, "__answer__": answer}
        return parsed

    def _log_call(self, log: list[dict], name: str, arguments: str, result: str) -> None:
        """Records one served call and tracks the identical-call streaks.

        Args:
            log: The trace log to append to.
            name: The tool's name.
            arguments: The raw JSON arguments.
            result: The result string the model got.
        """
        if result == self.last_result:
            self.identical_results += 1
        else:
            self.last_result = result
            self.identical_results = 1
        key = f"{name}|{arguments or ''}"
        if key == self.last_call:
            self.identical_calls += 1
        else:
            self.last_call = key
            self.identical_calls = 1
        log.append({
            "name": name,
            "arguments": arguments[:500],
            "result_chars": len(result),
            # The result text itself is not repeated here: it is in the next
            # turn's record, as the prompt message the model got.
        })

    @property
    def stuck(self) -> bool:
        """Whether the model loops on the same tool calls.

        Returns:
            True once ``_MAX_IDENTICAL_RESULTS`` calls in a row got the very
            same result, or ``_MAX_IDENTICAL_RESULTS`` calls in a row were the
            previous call resent (e.g. re-running ``submit_suite`` without an
            edit, whose answers differ only in the round counter). Such loops
            repeat
            forever; only an external stop breaks them.
        """
        return max(self.identical_results, self.identical_calls) >= _MAX_IDENTICAL_RESULTS

    def _refuse_repeat(self, name: str) -> str:
        """Answers a context call that repeats an already-served one.

        Counts the consecutive refusals; after ``_MAX_REPEAT_REFUSALS`` of them
        the context tools are withdrawn: the model is looping on reads and has
        nothing more to learn from them.

        Args:
            name: The repeated tool's name.

        Returns:
            The refusal, or the withdrawal, message.
        """
        self.repeat_refusals += 1
        if self.repeat_refusals < _MAX_REPEAT_REFUSALS:
            return (
                f"{name}: you already called this with these arguments and the "
                "answer is in this conversation; nothing changed since. Write "
                "and submit tests instead of re-reading."
            )
        self.context_withdrawn = True
        self.withdraw_notice = (
            "You repeated refused reads: the context tools are gone from this "
            "session. Write tests from what is already in this conversation and "
            "submit them, or answer without a tool call to stop."
        )
        self.schemas = [
            schema
            for schema in self.schemas
            if schema["function"]["name"] not in self.context_names
        ]
        return self.withdraw_notice


def save_prompt_info_to_file(prompt_message: str, full_response: str):
    """Append a prompt and its response, with a timestamp, to a log file.

    Parameters:
    - prompt_message: The prompt text.
    - full_response: The response text.

    Logs an error if writing to the file fails.
    """
    try:
        output_dir = Path(config.configuration.statistics_output.report_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "prompt_info.txt"

        with output_file.open(mode="a", encoding="utf-8") as file:
            timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            file.write(f"==============\nDate and Time: {timestamp}\n==============\n")
            file.write(f"Prompt:\n{prompt_message}\n")
            file.write("==============\nFull Response\n==============\n")
            file.write(full_response + "\n")
            file.write("==============\n\n")
    except OSError as error:
        _logger.exception("Error while writing prompt information to file: %s", error)


def get_module_path() -> Path:
    """Constructs the file path to the module to be tested.

    Returns:
        The file path to the module.
    """
    with contextlib.suppress(Exception):
        module = import_module(config.configuration.module_name)
        source_file = inspect.getsourcefile(module) or getattr(module, "__file__", None)
        if source_file and Path(source_file).exists():
            return Path(source_file)

    return Path(config.configuration.project_path) / (config.configuration.module_name + ".py")


def get_importable_module_path(module_path: Path | None = None) -> str:
    """Returns the importable module path to display in prompts.

    Ensures the path does not include an absolute import-root directory (e.g. /input)
    so LLM prompts derive correct Python imports (e.g. 'from slugify.slugify import ...'
    rather than 'from input.slugify.slugify import ...').

    Args:
        module_path: Optional filesystem path of the module. If omitted, uses ``get_module_path()``.

    Returns:
        The relative or canonical importable module path (e.g. 'slugify/slugify.py').
    """
    if module_path is None:
        module_path = get_module_path()

    if config.configuration.project_path:
        project_root = Path(config.configuration.project_path).resolve()
        with contextlib.suppress(ValueError):
            rel = module_path.resolve().relative_to(project_root)
            if rel.name == "__init__.py":
                return f"{rel.parent}.py"
            return str(rel)

    canonical = canonical_module_name(config.configuration.module_name)
    return f"{canonical.replace('.', '/')}.py"


def _truncate_to_context_budget(source: str) -> str:
    """Truncate module source to the configured LLM context-character budget.

    Coverage gains saturate beyond a moderate context size while token consumption
    keeps growing, so oversized sources are truncated to
    ``large_language_model.max_context_chars`` (a value of <= 0 disables truncation).

    Args:
        source: The full module source code.

    Returns:
        The source, truncated with a marker comment if it exceeds the budget.
    """
    max_chars = config.configuration.large_language_model.max_context_chars
    if max_chars > 0 and len(source) > max_chars:
        _logger.warning(
            "Module source (%d chars) exceeds max_context_chars (%d); truncating.",
            len(source),
            max_chars,
        )
        return source[:max_chars] + TRUNCATION_MARKER
    return source


def get_visibility_instructions() -> str:
    """Describes, in prose, which members of the module under test the LLM may call.

    The LLM is always prompted with the module's full, unfiltered context (see
    ``get_module_source_code`` and ``get_module_context``) -- it needs the whole
    picture to write correct tests. But the search-based side of Pynguin only ever targets elements
    ``element_visibility`` (default ``PUBLIC``) allows, so a call the LLM
    invents to an excluded element can never be resolved against the test
    cluster and is wasted budget. This instruction, included in the relevant
    prompts, tells the LLM which elements are actually in scope so it targets
    them instead; :func:`pynguin.large_language_model.parsing.deserializer.
    CstStatementDeserializer._compute_ambient_names` still drops any call to
    an excluded element the LLM generates regardless.

    Returns:
        A prose instruction for the prompt, or an empty string when every
        element is in scope (``element_visibility`` is ``ALL``) and no
        instruction is needed.
    """
    match config.configuration.element_visibility:
        case config.ElementVisibility.PUBLIC:
            return (
                "Only call public functions, classes and methods of the module under "
                "test (names that do not start with an underscore); do not call "
                "protected (`_name`) or private (`__name`) members."
            )
        case config.ElementVisibility.PROTECTED:
            return (
                "Only call public and protected functions, classes and methods of the "
                "module under test (names with at most one leading underscore); do "
                "not call private (`__name`) members."
            )
        case _:
            return ""


def get_module_source_code() -> str:
    """Reads and returns the source code of the module.

    The source is truncated to the configured LLM context-character budget
    (``large_language_model.max_context_chars``).  The search-time prompts use
    :func:`get_module_context` instead.

    Returns:
        The source code of the module.

    Raises:
        FileNotFoundError: If the module file is not found.
    """
    module = import_module(config.configuration.module_name)
    return _truncate_to_context_budget(read_module_source(module))


def get_module_context(targets: Collection[str] = ()) -> str:
    """Builds the context describing the module under test for a search-time prompt.

    The module is represented as configured by
    ``large_language_model.context_representation`` and reduced in stages to fit
    ``large_language_model.max_context_chars`` (see
    :mod:`pynguin.large_language_model.context`).

    Args:
        targets: The qualified names of the callables the query targets; their
            bodies are kept longest when the context has to be reduced.

    Returns:
        The context.
    """
    llm_config = config.configuration.large_language_model
    return build_module_context(
        import_module(config.configuration.module_name),
        llm_config.context_representation,
        llm_config.max_context_chars,
        targets,
    )


def get_part_of_source_code(name: str) -> str:
    """Gets the source code of a specific part of the module.

    The extraction can be for a function, method or a constructor.
    Additionally, line numbers are added.

    Args:
        name (str): The name of the part to extract.

    Returns:
        The source code of the specified part with line numbers.
    """
    result = _find_lines(name)
    if result is None:
        return ""
    source_lines, start_line = result

    return "\n".join(f"{start_line + i:4d}: {line.rstrip()}" for i, line in enumerate(source_lines))


def shorten_line_annotations(
    line_annotations: list[LineAnnotation], name: str
) -> list[LineAnnotation]:
    """Shortens the line annotations to only include those relevant to the specified part.

    Args:
        line_annotations (list): The list of line annotations to shorten.
        name (str): The name of the part to filter by.

    Returns:
        The shortened list of line annotations.
    """
    result = _find_lines(name)
    if result is None:
        return []
    source_lines, start_line = result
    end_line = start_line + len(source_lines)
    return [
        line_annotation
        for line_annotation in line_annotations
        if start_line <= line_annotation.line_no < end_line and line_annotation.branches.covered > 0
    ]


def _find_lines(name: str) -> tuple[list[str], int] | None:
    """Find the source lines for a given object name.

    Args:
        name: The name of the object to find (can be nested like "Class.method").

    Returns:
        A tuple of (source_lines, start_line) if found, None otherwise.
    """
    module = import_module(config.configuration.module_name)
    parts = name.split(".")
    obj = module
    for part in parts:
        try:
            obj = cast("ModuleType", getattr(obj, part, None))
        except Exception:  # noqa: BLE001
            _logger.debug("Error accessing %s in %s", part, ".".join(parts), exc_info=True)
            return None
        if obj is None:
            _logger.debug("%s not found in %s", part, ".".join(parts))
            return None

    try:
        return inspect.getsourcelines(obj)
    except (OSError, TypeError, AttributeError, Exception) as e:
        _logger.debug("Could not get source for %s: %s", name, e)
        return None


def _uncovered_targets_prompt(
    gao_coverage_map: dict[GenericCallableAccessibleObject, float],
    diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis] | None,
) -> UncoveredTargetsPrompt:
    """Builds the prompt asking the LLM for tests that cover the given targets.

    Shared by the synchronous and asynchronous queries, so both send the same prompt.

    Args:
        gao_coverage_map: Maps callable objects to coverage percentages.
        diagnostics: Optional per-callable diagnosis: uncovered goals and hints on why
            a target is uncovered.

    Returns:
        The prompt for the uncovered targets.
    """
    return UncoveredTargetsPrompt(
        list(gao_coverage_map.keys()),
        get_module_context(_target_names(gao_coverage_map)),
        get_importable_module_path(),
        diagnostics=diagnostics,
        visibility_instructions=get_visibility_instructions(),
        tests_per_query=config.configuration.large_language_model.tests_per_query,
        module_alias=get_module_alias(config.configuration.module_name),
    )


def target_name(gao: GenericCallableAccessibleObject) -> str:
    """Names a targeted callable in the LLM call trace.

    Args:
        gao: The targeted callable.

    Returns:
        Its qualified name, or its string representation if it has none.
    """
    return getattr(gao.callable, "__qualname__", None) or str(gao)


def _target_names(gao_coverage_map: dict[GenericCallableAccessibleObject, float]) -> list[str]:
    return [target_name(gao) for gao in gao_coverage_map]


def _new_record(
    request: RenderedRequest,
    prompt: Prompt,
    *,
    purpose: str | None = None,
    targets: Sequence[str] = (),
    parent_call_id: str | None = None,
    repair_attempt: int = 0,
) -> LLMCallRecord:
    """Creates the trace record for a call that is about to be made.

    Args:
        request: The request that will be sent.
        prompt: The prompt the request was rendered from.
        purpose: Why the call is made; defaults to the prompt's resource name.
        targets: The names of the callables the call targets.
        parent_call_id: The call whose response a repair call asks to fix.
        repair_attempt: The repair attempt index (0 for an original call).

    Returns:
        The new record.
    """
    if purpose is None:
        resource_name = getattr(type(prompt), "_resource_name", None)
        purpose = resource_name if isinstance(resource_name, str) else CallPurpose.OTHER.value
    context_chars = _context_chars(prompt)
    if context_chars is not None:
        track_context_chars(context_chars)
    return LLMCallRecord(
        purpose=purpose,
        prompt=[dict(message) for message in request.messages],
        targets=list(targets),
        population_tests=(
            prompt.population_test_ids if isinstance(prompt, UncoveredTargetsPrompt) else []
        ),
        parent_call_id=parent_call_id,
        repair_attempt=repair_attempt,
        context_chars=context_chars,
    )


def _context_chars(prompt: Prompt) -> int | None:
    """Measures the module context a prompt includes.

    Args:
        prompt: The prompt.

    Returns:
        The size of the prompt's module context in characters, or None if the
        prompt includes none.
    """
    for attribute in ("module_code", "_module_source_code"):
        context = getattr(prompt, attribute, None)
        if isinstance(context, str):
            return len(context)
    return None


def _note_error(usage: CallUsage, error: BaseException) -> None:
    """Remembers an error the client raised instead of returning a response.

    Args:
        usage: The usage of the failed call.
        error: The raised error.
    """
    usage.error = repr(error)
    usage.timed_out = usage.timed_out or isinstance(error, TimeoutError)


def _finish_record(
    record: LLMCallRecord,
    response: str | None,
    usage: CallUsage | None,
    started: float,
) -> None:
    """Completes a record once its call has returned and counts its outcome.

    Args:
        record: The record to complete.
        response: The response, or None if the call failed.
        usage: The per-call usage the client filled in, or None for a cache hit.
        started: The ``time.perf_counter()`` value when the call started.
    """
    record.response = response
    record.latency_seconds = time.perf_counter() - started
    if usage is None:
        record.outcome = CallOutcome.CACHE_HIT
    else:
        record.input_tokens = usage.input_tokens
        record.output_tokens = usage.output_tokens
        record.reasoning_tokens = usage.reasoning_tokens
        record.cache_read_tokens = usage.cache_read_tokens
        record.request_seconds = usage.request_seconds
        record.finish_reason = usage.finish_reason
        record.retries = usage.retries
        if response is not None:
            record.outcome = CallOutcome.OK
        else:
            record.outcome = CallOutcome.TIMEOUT if usage.timed_out else CallOutcome.FAILED
            record.error = usage.error or "no response"
    track_outcome(record.outcome)


def context_tools_enabled() -> bool:
    """Whether the context tools can serve the module under test.

    Returns:
        True if Pynguin imported the module under test (the tools never import
        anything); the harness always offers all of them.
    """
    return ModuleContextTools.for_module_under_test().available


def get_context_tool_instructions() -> str:
    """Describes the context tools in prose for the harness prompt.

    The model starts with no view on the module under test, so the instructions
    present the tools as the way to get one (outline, API, coverage) and to go
    deeper (bodies, docstrings) or wider (other project modules).

    Returns:
        The instructions, or an empty string when the tools cannot serve the
        module under test.
    """
    if not context_tools_enabled():
        return ""
    lines = [
        "- `get_coverage_overview()` shows what the tests so far cover: the "
        f"module totals and the {COVERAGE_LIMIT} LEAST covered callables with "
        "their line ranges; page with `offset` when you run out of work.",
        "- `get_function_coverage(symbol='name')` shows that callable's lines "
        "marked NOT covered, with branch outcomes; read nothing else of it "
        "and write for exactly those lines.",
        "- `find_symbol(name='name')` resolves a (short) callable name to its "
        "full dotted name, module and line range, across the project "
        "modules; use it when a name is ambiguous, then pass the answer's "
        "module to the other tools.",
        "- `read_module(offset=N, limit=M)` reads numbered source lines of the "
        f"module under test, at most {MAX_LINES} at a time; target the offset "
        "with the outline's line numbers and prefer one read at the limit over "
        "several small ones. Use it for bodies you cannot infer.",
        "- `get_docstrings(symbols=[...])` returns the docstrings of named "
        "symbols (each one capped; page the rest with `offset`); use it to "
        "learn intended behaviour and exceptions.",
        "- `get_module_outline(module=...)` outlines an already imported project "
        f"module (at most {OUTLINE_LIMIT} definitions per call, `offset` pages): "
        "call it without the module argument for the module under test, "
        "or pass the dotted name of one of its dependencies.",
        "- `get_api_signatures(module=...)` shows how to call another project "
        f"module's public classes and functions ({API_LIMIT} entries per call).",
    ]
    return (
        "Context tools (they read the module under test; those noted also take "
        "the dotted name of another already imported project module):\n" + "\n".join(lines)
    )


def _tool_message(call_id: str, content: str) -> dict:
    """Builds the chat message that returns a tool result to the model."""
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _compact_older_tool_results(messages: list[dict], seen: set[str] | None = None) -> None:
    """Retires the old tool results of a conversation that grew too large.

    Past ``_COMPACT_AFTER_CHARS``, the content of every tool result older than
    the retirement boundary becomes a one-line placeholder. The boundary
    follows the conversation's growth in ``_COMPACT_WAVE_MESSAGES`` steps, not
    message by message: between two advances NO message changes, so the
    provider's prefix cache keeps the whole conversation; a boundary that
    advanced every turn would break the cached prefix at a new point each turn
    and re-prefill the whole suffix (see ``_COMPACT_WAVE_MESSAGES``). Only the
    content changes: the messages, their order, and the assistant/tool pairing
    the API requires stay intact.  The model can fetch a retired result again
    (re-read a range, re-run the suite): *seen* loses the keys of the retired
    calls, if given, so re-fetching is not refused as a repeat.

    Args:
        messages: The conversation, modified in place.
        seen: The conversation's seen-context-call keys, pruned in place.
    """
    if sum(len(message.get("content") or "") for message in messages) < _COMPACT_AFTER_CHARS:
        return
    keep_from = max(2, len(messages) - _COMPACT_KEEP_RECENT)
    boundary = 2 + ((keep_from - 2) // _COMPACT_WAVE_MESSAGES) * _COMPACT_WAVE_MESSAGES
    retired_ids: set[str] = set()
    retired = 0
    for message in messages[:boundary]:
        content = message.get("content") or ""
        stale = message["role"] == "tool" and len(content) > 120
        if stale and not content.startswith("[result of"):
            message["content"] = (
                f"[result of {len(content)} characters retired to keep the"
                " conversation small: it is gone from your context, call the"
                " tool again if you need it]"
            )
            retired += 1
            if seen is not None:
                retired_ids.add(message.get("tool_call_id") or "")
    if seen is not None and retired_ids:
        for message in messages:
            for call in message.get("tool_calls") or []:
                if call.get("id") in retired_ids:
                    fn = call["function"]
                    seen.discard(f"{fn['name']}|{fn['arguments'] or ''}")
    if retired:
        _logger.info(
            "Harness conversation past %d characters: retired %d old tool results.",
            _COMPACT_AFTER_CHARS,
            retired,
        )


def _auto_write_call(content: str) -> list[dict]:
    """The tool call that takes a plain answer's suite text at its word.

    A model that writes its suite into an answer instead of calling a tool gets
    it written and run as if it had called ``write_suite(code=..., run=True)``.

    Args:
        content: The plain answer holding the suite.

    Returns:
        The one-call tool list to serve.
    """
    return [
        {
            "id": "auto",
            "type": "function",
            "function": {
                "name": "write_suite",
                "arguments": json.dumps({"code": content, "run": True}),
            },
        }
    ]


def serialize_tool_calls(message: object) -> list[dict]:
    """Converts the tool calls of an assistant message into chat-format dicts."""
    calls = getattr(message, "tool_calls", None) or []
    return [
        {
            "id": call.id,
            "type": "function",
            "function": {
                "name": call.function.name,
                "arguments": call.function.arguments,
            },
        }
        for call in calls
    ]


class LLMAgent:  # noqa: PLR0904
    """A class to interact with OpenAI's language model for generating unit tests."""

    def __init__(self):
        """Initializes the LLMAgent with configuration settings and cache."""
        self._model_name = get_model_name()
        self._llm_calls_counter = 0
        self._llm_calls_timer = 0
        self._llm_calls_with_no_python_code = 0
        self._llm_input_tokens = 0
        self._llm_output_tokens = 0
        # The values this agent has already added to the run-wide statistics.
        self._reported_stats: dict[RuntimeVariable, float] = {}
        self._llm_logical_queries = 0
        self._llm_endpoint_requests = 0
        self._llm_cache_hits = 0
        self._llm_test_case_handler = LLMTestCaseHandler(self)

        self._client = OpenAIClient()
        self.cache = self._client.cache

    @property
    def llm_calls_counter(self) -> int:
        """Returns the number of LLM API calls made.

        Returns:
            The number of LLM API calls made.
        """
        return self._llm_calls_counter

    @property
    def llm_calls_timer(self) -> float:
        """Returns the total time spent on LLM API calls.

        Returns:
            The total time spent on LLM API calls.
        """
        return self._llm_calls_timer

    @property
    def llm_input_tokens(self) -> int:
        """Returns the number of LLM input tokens.

        Returns:
            The number of LLM input tokens.
        """
        return self._llm_input_tokens

    @property
    def llm_output_tokens(self) -> int:
        """Returns the number of LLM input tokens.

        Returns:
            The number of LLM output tokens.
        """
        return self._llm_output_tokens

    @property
    def llm_test_case_handler(self):
        """Returns the number of LLM test case handler."""
        return self._llm_test_case_handler

    @property
    def llm_calls_with_no_python_code(self) -> int:
        """Returns the number of LLM API calls that has no Python code.

        Returns:
            The number of LLM API calls that has no Python code.
        """
        return self._llm_calls_with_no_python_code

    @property
    def llm_logical_queries(self) -> int:
        """Returns the number of logical LLM queries issued (cache hits included).

        Returns:
            The number of logical LLM queries issued.
        """
        return self._llm_logical_queries

    @property
    def llm_endpoint_requests(self) -> int:
        """Returns the number of actual LLM endpoint requests made.

        Larger than llm_logical_queries when retries occurred.

        Returns:
            The number of actual LLM endpoint requests made.
        """
        return self._llm_endpoint_requests

    @property
    def llm_cache_hits(self) -> int:
        """Returns the number of logical LLM queries served from the response cache.

        Returns:
            The number of logical LLM queries served from the response cache.
        """
        return self._llm_cache_hits

    @property
    def client(self) -> OpenAIClient:
        """Returns the underlying LLM client.

        Returns:
            The OpenAIClient instance.
        """
        return self._client

    def cancel_all(self) -> None:
        """Cancel all in-flight requests and close client connections."""
        if hasattr(self, "_client") and hasattr(self._client, "cancel_all"):
            self._client.cancel_all()

    def set_search_deadline(self, deadline: float | None) -> None:
        """Set the wall-clock deadline (``time.monotonic``) of the running search.

        The client then clamps every LLM request's timeout to the time left and
        starts nothing new once the deadline has passed.

        Args:
            deadline: The ``time.monotonic`` point the search ends at, or *None*
                to remove a previously set deadline.
        """
        if hasattr(self, "_client") and hasattr(self._client, "set_search_deadline"):
            self._client.set_search_deadline(deadline)

    def _sync_usage(self) -> None:
        """Copies the client's cumulative usage into the agent's counters."""
        usage = self._client.get_usage()
        self._llm_input_tokens = usage["input_tokens"]
        self._llm_output_tokens = usage["output_tokens"]
        self._llm_calls_with_no_python_code = usage["calls_with_no_python_code"]
        self._llm_endpoint_requests = usage["endpoint_requests"]

    def query(
        self,
        prompt: Prompt,
        *,
        purpose: str | None = None,
        targets: Sequence[str] = (),
    ) -> str | None:
        """Sends a query to the OpenAI API and returns the response.

        The call is written to the LLM call trace (if enabled).

        Args:
            prompt: The prompt object to build the query.
            purpose: Why the call is made, for the trace; defaults to the prompt's name.
            targets: The names of the callables the call targets, for the trace.

        Returns:
            The response from the OpenAI API, or None if the response is empty.
        """
        response, record = self.query_traced(prompt, purpose=purpose, targets=targets)
        write_record(record)
        return response

    def run_harness(  # noqa: C901, PLR0914, PLR0915 - the agent loop: send, cut-off
        # continuation, finish guard, tool serving and the stuck restart are the
        # four fates of a turn, and their interleaving is the loop's semantics.
        self,
        request: RenderedRequest,
        prompt: Prompt,
        toolkit: ModuleContextTools | None,
        harness_schemas: list[dict],
        handlers: dict[str, Any],
        *,
        finish_guard: Callable[[str | None], str | None] | None = None,
        max_turns: int,
        suite_is_empty: Callable[[], bool] | None = None,
        on_truncated_output: Callable[[str], bool] | None = None,
    ) -> tuple[str | None, bool]:
        """Runs the persistent tool-calling conversation of the LLM harness.

        The model drives the whole session through tool calls (``submit_suite``,
        the edit tools, ``run_search``, see ``llmharnessalgorithm``) beside the
        context tools, and ends it by answering without a tool call, like an
        agent that simply stops calling tools.  Such a plain answer goes through
        ``finish_guard`` first: it returns None to let the session end, or the
        message the model gets back instead (e.g. that coverage is incomplete,
        so it should keep working).  The conversation grows by one assistant
        turn and its tool results per round, so the endpoint can reuse its KV
        cache across turns; it also ends after ``max_turns``.

        Each assistant turn is written to the LLM call trace as one record with
        purpose ``harness`` and the log of the tool calls it led to.  A loop of
        identical tool calls restarts the conversation from a fresh context
        (the opening prompt plus a notice; the suite and archive survive in the
        algorithm); a second loop ends the session.

        Args:
            request: The rendered first request (its model and sampling settings are
                reused for every turn).
            prompt: The prompt the conversation started from, for the trace.
            toolkit: Serves the context tools, or None to offer only the harness
                tools.
            harness_schemas: The OpenAI schemas of the harness tools.
            handlers: Maps a harness tool name to a callable that takes the
                JSON-decoded arguments and returns the result string for the model.
            finish_guard: Consulted when the model answers without a tool call,
                with that answer's text.  None accepts the end of the session, a
                string is sent back to the model instead and the conversation
                continues.
            max_turns: The maximum number of assistant turns.
            suite_is_empty: Tells whether the model's suite still holds no test;
                consulted to refuse further context reads once the model has
                read enough to write one (see ``_WRITE_FIRST_AFTER_CALLS``).
            on_truncated_output: Consulted when a streamed turn ends at the
                output cap with the partial text: the algorithm may keep it
                (e.g. an unfinished suite block, offered back through its
                ``use_backup`` tool). True when it did, and the continuation
                notice says so.

        Returns:
            The last text content of the conversation (None if no turn returned any),
            and whether the session ended.
        """
        context_schemas = toolkit.schemas() if toolkit is not None else []
        context_names = {schema["function"]["name"] for schema in context_schemas}
        state = _HarnessToolState(
            schemas=context_schemas + list(harness_schemas),
            context_names=context_names,
            handlers=handlers,
            toolkit=toolkit,
            suite_is_empty=suite_is_empty,
        )
        messages: list[dict[str, Any]] = [dict(message) for message in request.messages]
        content: str | None = None
        # How many times a stuck conversation was restarted from a fresh context.
        restarts = 0
        # How many messages were in the conversation when the last turn was sent:
        # the messages after that (the model's own answer excluded) are the input
        # the next record shows.
        sent_at = 0
        llm_config = config.configuration.large_language_model
        stream_turns = bool(llm_config.harness_stream_turns)
        # How many turns in a row ended at the output-token cap; the continuations
        # they get are bounded (see _OUTPUT_LIMIT_NOTICE).
        cut_offs = 0
        # The call a cut-off turn's continuation continues from (its trace
        # record's id), None when the next turn is a fresh answer.
        continuation_of: str | None = None

        for _turn in range(max(2, max_turns)):
            turn_request = dataclasses.replace(
                request,
                tools=state.schemas or None,
                max_tokens=(llm_config.harness_max_output_tokens or None)
                if stream_turns
                else request.max_tokens,
            )
            record = _new_record(
                turn_request,
                prompt,
                purpose=CallPurpose.HARNESS.value,
                parent_call_id=continuation_of,
            )
            if sent_at:
                # A persistent conversation would repeat the whole history, and the
                # opening system/user prompt with it, in every record: a turn after
                # the first only records what the model received since its previous
                # answer, i.e. the tool results or the harness's own message (e.g.
                # the guard refusing an early end because coverage is incomplete).
                # messages[sent_at] is the previous answer, already the record's
                # response.
                record.prompt = [dict(message) for message in messages[sent_at + 1 :]]
            usage = CallUsage()
            started = time.perf_counter()
            sent_at = len(messages)
            _compact_older_tool_results(messages, state.seen_context_calls)
            message = self._send_harness_turn(turn_request, messages, usage, stream=stream_turns)
            if message is None:
                self._finish_harness_turn(record, None, usage, started)
                return content, False
            calls = serialize_tool_calls(message)
            content = message.content or content
            record.response = message.content or ""

            if stream_turns and (
                usage.finish_reason == "length"
                or (usage.error is not None and (message.content or ""))
            ):
                # The turn ended mid answer: at the output cap, or on a stream
                # that died after it started producing. Keep the partial text
                # as the conversation's assistant message (the next call
                # re-prefills it: the model continues its own sentence or test
                # mid-word) but never a half-emitted tool call, whose argument
                # JSON cannot be served; ask for the rest in smaller pieces.
                cut_offs += 1
                saved = (
                    on_truncated_output is not None
                    and on_truncated_output(message.content or "")
                )
                messages.append({"role": "assistant", "content": message.content or ""})
                self._finish_harness_turn(record, record.response, usage, started)
                if cut_offs > llm_config.harness_output_limit_continuations:
                    _logger.warning(
                        "The harness answer stayed truncated after %d output-limit"
                        " continuations; treating it as the model's answer.",
                        llm_config.harness_output_limit_continuations,
                    )
                    verdict = finish_guard(message.content) if finish_guard is not None else None
                    if verdict is None:
                        return content, True
                    messages.append({"role": "user", "content": verdict})
                    cut_offs = 0
                    continuation_of = None
                    continue
                continuation_of = record.call_id
                notice = _OUTPUT_LIMIT_NOTICE + (
                    _BACKUP_SAVED_NOTICE if saved else ""
                )
                messages.append({"role": "user", "content": notice})
                continue
            cut_offs = 0
            continuation_of = None

            if not calls:
                if "```" in (message.content or "") and "write_suite" in handlers:
                    # A model that writes its suite into a plain answer instead of
                    # calling a tool is taken at its word.
                    calls = _auto_write_call(message.content)
                else:
                    # A plain answer is the model trying to end the session; the
                    # guard either accepts that or sends it back to work.
                    verdict = finish_guard(message.content) if finish_guard is not None else None
                    messages.append({"role": "assistant", "content": message.content or ""})
                    self._finish_harness_turn(record, record.response, usage, started)
                    if verdict is None:
                        return content, True
                    messages.append({"role": "user", "content": verdict})
                    continue

            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": calls,
            })
            tool_log = state.serve(calls, messages, answer=message.content or "")
            if tool_log:
                count(RuntimeVariable.LLMContextToolCalls, len(tool_log))
            record.tool_calls = tool_log
            self._finish_harness_turn(record, record.response, usage, started)
            if state.stuck:
                # The model loops on calls that all answer exactly alike: it is
                # stuck on its own history, re-sending what it just saw. The
                # history is what to throw away, not the session: everything
                # durable (the suite source, the archive, the budget) lives in
                # the algorithm. A model that loops again in a clean context
                # was out of ideas rather than distracted, and the session ends.
                restarts += 1
                if restarts > _MAX_STUCK_RESTARTS:
                    _logger.warning(
                        "The harness conversation is stuck again after a fresh context; ending it."
                    )
                    return content, False
                _logger.warning(
                    "The harness conversation is stuck on identical tool calls;"
                    " restarting it from a fresh context."
                )
                messages = [dict(message) for message in request.messages]
                messages.append({"role": "user", "content": _FRESH_CONTEXT_NOTICE})
                restarted_state = _HarnessToolState(
                    schemas=context_schemas + list(harness_schemas),
                    context_names=context_names,
                    handlers=handlers,
                    toolkit=toolkit,
                    suite_is_empty=suite_is_empty,
                )
                # The reads already served stay served: a fresh context re-enabling
                # them only lets the model re-read the module from the start (the
                # answers are identical, the context is not) -- measured: after a
                # restart a 27b session spent its whole remaining budget on 13
                # re-reads of chunks it had already seen and wrote nothing.
                restarted_state.seen_context_calls = state.seen_context_calls
                restarted_state.context_calls = state.context_calls
                state = restarted_state
                # The rebuilt conversation is new: its next record shows the
                # full prompt again, like the very first turn.
                sent_at = 0

        _logger.warning(
            "The harness conversation reached its %d-turn bound.",
            max_turns,
        )
        return content, False

    def _send_harness_turn(
        self,
        turn_request: RenderedRequest,
        messages: list[dict[str, Any]],
        usage: CallUsage,
        *,
        stream: bool = False,
    ) -> Any | None:
        """Sends one assistant turn of the harness conversation.

        Args:
            turn_request: The request for this turn (with the tools attached).
            messages: The conversation so far.
            usage: The per-call usage the client fills in.
            stream: Whether to stream the turn (see ``harness_stream_turns``).

        Returns:
            The assistant message, or None if the call failed.
        """
        self._llm_calls_counter += 1
        self._llm_logical_queries += 1
        start_time = time.time_ns()
        try:
            message = self._client.send_turn(turn_request, messages, usage=usage, stream=stream)
        except Exception as e:  # noqa: BLE001
            _note_error(usage, e)
            _logger.error(
                "An error occurred in the harness conversation. Model: %s, Error: %s",
                self._model_name,
                e,
            )
            message = None
        self._llm_calls_timer += time.time_ns() - start_time
        return message

    def _finish_harness_turn(
        self,
        record: LLMCallRecord,
        response: str | None,
        usage: CallUsage,
        started: float,
    ) -> None:
        """Counts and writes the trace record of one finished harness turn.

        Args:
            record: The record of the turn.
            response: The turn's text response, or None if it failed.
            usage: The per-turn usage the client filled in.
            started: The ``time.perf_counter()`` value when the turn started.
        """
        self._sync_usage()
        self._log_and_track_llm_stats()
        _finish_record(record, response, usage, started)
        write_record(record)

    def query_traced(
        self,
        prompt: Prompt,
        *,
        purpose: str | None = None,
        targets: Sequence[str] = (),
        parent_call_id: str | None = None,
        repair_attempt: int = 0,
    ) -> tuple[str | None, LLMCallRecord]:
        """Sends a query and returns the response with the record describing the call.

        The record is not written to the trace, so the caller can add the
        deserialisation result first and then pass it to ``tracing.write_record``.

        Args:
            prompt: The prompt object to build the query.
            purpose: Why the call is made, for the trace; defaults to the prompt's name.
            targets: The names of the callables the call targets, for the trace.
            parent_call_id: The call whose response a repair call asks to fix.
            repair_attempt: The repair attempt index (0 for an original call).

        Returns:
            The response (None if the call failed) and the record of the call.
        """
        request = prompt.render_request()
        record = _new_record(
            request,
            prompt,
            purpose=purpose,
            targets=targets,
            parent_call_id=parent_call_id,
            repair_attempt=repair_attempt,
        )
        prompt_text = request.messages[-1]["content"]
        self._llm_logical_queries += 1

        if config.configuration.large_language_model.enable_response_caching:
            cached_response = self.cache.get(request)
            if cached_response is not None:
                self._llm_cache_hits += 1
                self._log_and_track_llm_stats()
                _finish_record(record, cached_response, None, time.perf_counter())
                return cached_response, record

        start_time = time.time_ns()
        started = time.perf_counter()
        self._llm_calls_counter += 1
        usage = CallUsage()
        response_text: str | None = None

        try:
            response_text = self._client.send(request, usage=usage)

            if response_text:
                save_prompt_info_to_file(prompt_text, response_text)
        except Exception as e:  # noqa: BLE001
            _note_error(usage, e)
            _logger.error(
                "An error occurred while querying the OpenAI API. Model: %s, Prompt: %s, Error: %s",
                self._model_name,
                prompt_text,
                e,
            )
        finally:
            self._llm_calls_timer += time.time_ns() - start_time
            self._sync_usage()
            self._log_and_track_llm_stats()
        _finish_record(record, response_text, usage, started)
        return response_text, record

    async def query_async(
        self,
        prompt: Prompt,
        *,
        purpose: str | None = None,
        targets: Sequence[str] = (),
    ) -> str | None:
        """Sends an asynchronous query to the OpenAI API and returns the response.

        The call is written to the LLM call trace (if enabled).

        Args:
            prompt: The prompt object to build the query.
            purpose: Why the call is made, for the trace; defaults to the prompt's name.
            targets: The names of the callables the call targets, for the trace.

        Returns:
            The response from the OpenAI API, or None if the response is empty.
        """
        request = prompt.render_request()
        record = _new_record(request, prompt, purpose=purpose, targets=targets)
        prompt_text = request.messages[-1]["content"]
        self._llm_logical_queries += 1

        if config.configuration.large_language_model.enable_response_caching:
            cached_response = self.cache.get(request)
            if cached_response is not None:
                self._llm_cache_hits += 1
                self._log_and_track_llm_stats()
                _finish_record(record, cached_response, None, time.perf_counter())
                write_record(record)
                return cached_response

        start_time = time.time_ns()
        started = time.perf_counter()
        self._llm_calls_counter += 1
        usage = CallUsage()
        response_text: str | None = None

        try:
            response_text = await self._client.send_async(request, usage=usage)

            if response_text:
                save_prompt_info_to_file(prompt_text, response_text)
        except Exception as e:  # noqa: BLE001
            _note_error(usage, e)
            _logger.error(
                "An error occurred while querying the OpenAI API. Model: %s, Prompt: %s, Error: %s",
                self._model_name,
                prompt_text,
                e,
            )
        finally:
            self._llm_calls_timer += time.time_ns() - start_time
            self._sync_usage()
            self._log_and_track_llm_stats()
        _finish_record(record, response_text, usage, started)
        write_record(record)
        return response_text

    async def query_batch_async(
        self, prompts: Sequence[Prompt], max_concurrency: int | None = None
    ) -> list[str | None]:
        """Sends a batch of queries concurrently to the OpenAI API.

        Args:
            prompts: The prompt objects to build the queries.
            max_concurrency: Maximum concurrent requests. If None, uses configured value.

        Returns:
            List of responses corresponding to the given prompts.
        """
        if not prompts:
            return []

        requests = [p.render_request() for p in prompts]
        records = list(starmap(_new_record, zip(requests, prompts, strict=True)))
        responses, uncached_indices = self._lookup_cached(requests, records)
        uncached_requests = [requests[i] for i in uncached_indices]
        self._llm_logical_queries += len(requests)
        self._llm_cache_hits += len(requests) - len(uncached_requests)

        if not uncached_requests:
            self._log_and_track_llm_stats()
            return responses

        start_time = time.time_ns()
        started = time.perf_counter()
        self._llm_calls_counter += len(uncached_requests)
        usages = [CallUsage() for _ in uncached_requests]

        try:
            results = await self._client.send_batch_async(
                uncached_requests, max_concurrency=max_concurrency, usages=usages
            )
            for idx, res, req in zip(uncached_indices, results, uncached_requests, strict=False):
                responses[idx] = res
                if res:
                    save_prompt_info_to_file(req.messages[-1]["content"], res)
            failed = sum(1 for res in results if res is None)
            if failed:
                _logger.warning(
                    "%d out of %d batched LLM requests returned no response.",
                    failed,
                    len(uncached_requests),
                )
        except Exception as e:  # noqa: BLE001
            for usage in usages:
                _note_error(usage, e)
            _logger.error(
                "An error occurred during batch querying the OpenAI API. Error: %s",
                e,
            )
        finally:
            self._llm_calls_timer += time.time_ns() - start_time
            self._sync_usage()
            self._log_and_track_llm_stats()

        for idx, usage in zip(uncached_indices, usages, strict=True):
            _finish_record(records[idx], responses[idx], usage, started)
            write_record(records[idx])
        return responses

    def _lookup_cached(
        self, requests: list[RenderedRequest], records: list[LLMCallRecord]
    ) -> tuple[list[str | None], list[int]]:
        """Looks the requests of a batch up in the response cache.

        The records of the cache hits are completed and written to the trace.

        Args:
            requests: The requests of the batch.
            records: The trace records, parallel to ``requests``.

        Returns:
            The cached responses (None where there is none) and the indices of the
            requests that still have to be sent.
        """
        responses: list[str | None] = [None] * len(requests)
        if not getattr(config.configuration.large_language_model, "enable_response_caching", False):
            return responses, list(range(len(requests)))
        uncached_indices: list[int] = []
        cached_at = time.perf_counter()
        for i, req in enumerate(requests):
            cached = self.cache.get(req)
            if cached is None:
                uncached_indices.append(i)
                continue
            responses[i] = cached
            _finish_record(records[i], cached, None, cached_at)
            write_record(records[i])
        return responses, uncached_indices

    def query_batch(
        self, prompts: Sequence[Prompt], max_concurrency: int | None = None
    ) -> list[str | None]:
        """Synchronously executes a batch of queries concurrently.

        Args:
            prompts: The prompt objects to build the queries.
            max_concurrency: Maximum concurrent requests. If None, uses configured value.

        Returns:
            List of responses corresponding to the given prompts.
        """
        return _run_coroutine_sync(self.query_batch_async(prompts, max_concurrency=max_concurrency))

    def clear_cache(self):
        """Clears all entries in the cache."""
        self.cache.clear()

    def generate_tests_for_module_under_test(self) -> str | None:
        """Generates test cases for the module under test.

        Returns:
            The generated test cases as a string or
            None if no test cases were generated.
        """
        return self.query(self.build_test_generation_prompt(), purpose=CallPurpose.INITIAL.value)

    @staticmethod
    def build_test_generation_prompt() -> TestCaseGenerationPrompt:
        """Builds the prompt asking for tests for the whole module under test.

        Returns:
            The prompt.
        """
        module_code = get_module_context()
        module_path = get_module_path()

        dependencies = ""
        usage_examples = ""
        ref_config = config.configuration.llm_refinement
        if ref_config.enable_dependency_context or ref_config.enable_usage_examples:
            inspector = SUTInspector(project_root=config.configuration.project_path)
            if ref_config.enable_dependency_context:
                dependencies = inspector.inspect_dependencies(
                    config.configuration.module_name,
                    max_deps=ref_config.max_dependencies,
                )
            if ref_config.enable_usage_examples:
                usage_examples = inspector.inspect_usage_examples(
                    config.configuration.module_name,
                    max_examples=ref_config.max_usage_examples,
                )

        return TestCaseGenerationPrompt(
            module_code,
            get_importable_module_path(module_path),
            dependencies=dependencies,
            usage_examples=usage_examples,
            visibility_instructions=get_visibility_instructions(),
            api_signatures=describe_module_api(import_module(config.configuration.module_name)),
        )

    def generate_constants_for_module_under_test(self) -> str | None:
        """Asks the LLM for literals that are relevant to the module under test.

        Returns:
            The raw LLM response, or None if the query failed.
        """
        prompt = ConstantPoolPrompt(
            get_module_context(),
            get_importable_module_path(get_module_path()),
            config.configuration.large_language_model.llm_constants_per_type,
        )
        return self.query(prompt)

    def generate_object_construction_sequences(self, type_names: Sequence[str]) -> str | None:
        """Asks the LLM for short sequences that construct objects of the given types.

        Args:
            type_names: Fully qualified names of the types to construct.

        Returns:
            The raw LLM response, or None if the query failed.
        """
        prompt = ObjectPoolPrompt(
            get_module_context(),
            get_importable_module_path(get_module_path()),
            type_names,
            config.configuration.large_language_model.llm_object_pool_sequences_per_type,
            visibility_instructions=get_visibility_instructions(),
            api_signatures=describe_module_api(import_module(config.configuration.module_name)),
        )
        return self.query(prompt)

    @staticmethod
    def build_uncovered_targets_prompt(
        gao_coverage_map: dict[GenericCallableAccessibleObject, float],
        diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis] | None = None,
    ) -> UncoveredTargetsPrompt:
        """Builds the prompt asking for tests that cover the given targets.

        Args:
            gao_coverage_map: Maps callable objects to coverage percentages.
            diagnostics: Optional per-callable diagnosis: the uncovered lines and
                branch outcomes, and hints on why a target is uncovered.

        Returns:
            The prompt.
        """
        return _uncovered_targets_prompt(gao_coverage_map, diagnostics)

    async def call_llm_for_uncovered_targets_async(
        self,
        gao_coverage_map: dict[GenericCallableAccessibleObject, float],
        diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis] | None = None,
    ):
        """Asynchronously queries the language model for uncovered targets.

        Args:
            gao_coverage_map (dict): Maps callable objects to coverage percentages.
            diagnostics (dict): Optional per-callable diagnosis: the uncovered lines and
                branch outcomes, and hints on why a target is uncovered.

        Returns:
            Any: Result of the query based on the constructed prompt.
        """
        return await self.query_async(
            self.build_uncovered_targets_prompt(gao_coverage_map, diagnostics),
            purpose=CallPurpose.UNCOVERED_TARGETS.value,
            targets=_target_names(gao_coverage_map),
        )

    def extract_python_code_from_llm_output(self, llm_output: str | None) -> str:
        """Extracts Python code blocks from the LLM output.

        Args:
            llm_output: The output from the LLM containing Python code.

        Returns:
            The extracted Python code.
        """
        return extract_python_code(llm_output)

    def _log_and_track_llm_stats(self) -> None:
        """Logs LLM statistics and updates tracking variables.

        Adds this agent's usage since its last report to the following runtime
        variables, so they are totals across all agents of the run:
        - TotalLLMCalls: Total number of LLM calls made.
        - LLMQueryTime: Total time spent in LLM calls.
        - TotalLLMInputTokens / TotalLLMOutputTokens: Total tokens used.
        - TotalCodelessLLMResponses: Number of LLM calls that returned no Python code.
        - TotalLLMLogicalQueries: Logical queries issued, including cache hits.
        - TotalLLMEndpointRequests: Actual endpoint requests made (retries included).
        - TotalLLMCacheHits: Logical queries served from the response cache.

        Logs the following:
        - Number of responses with Python code.
        - Total time spent in LLM calls.
        """
        number_of_llm_responses_with_python_code = (
            self.llm_calls_counter - self.llm_calls_with_no_python_code
        )

        _logger.info(
            "%d out of %d LLM responses have Python code.",
            number_of_llm_responses_with_python_code,
            self.llm_calls_counter,
        )
        _logger.info("Total LLM call time is %s seconds", self.llm_calls_timer / 1e9)

        current = {
            RuntimeVariable.TotalLLMCalls: self.llm_calls_counter,
            RuntimeVariable.LLMQueryTime: self.llm_calls_timer,
            RuntimeVariable.TotalLLMOutputTokens: self.llm_output_tokens,
            RuntimeVariable.TotalLLMInputTokens: self.llm_input_tokens,
            RuntimeVariable.TotalLLMLogicalQueries: self.llm_logical_queries,
            RuntimeVariable.TotalLLMEndpointRequests: self.llm_endpoint_requests,
            RuntimeVariable.TotalLLMCacheHits: self.llm_cache_hits,
            RuntimeVariable.TotalCodelessLLMResponses: self.llm_calls_with_no_python_code,
        }
        with _STATS_LOCK:
            for variable, value in current.items():
                reported = self._reported_stats.get(variable, 0)
                # A counter below what was reported means the client usage was reset,
                # in which case everything counted since then is new.
                delta = value - reported if value >= reported else value
                stat.add_to_runtime_variable(variable, delta)
                self._reported_stats[variable] = value

    def generate_assertions_for_test_case(self, test_case_source_code: str) -> str | None:
        """Generates assertions for a given test case source code.

        Args:
            test_case_source_code (str): The source code of the test case.

        Returns:
            str: The generated assertions as a string.
        """
        module_source_code = get_module_source_code()
        prompt = AssertionGenerationPrompt(
            test_case_source_code=test_case_source_code,
            module_source_code=module_source_code,
        )
        prompt_result = self.query(prompt)
        return self.extract_python_code_from_llm_output(prompt_result)

    def generate_assertions_for_test_cases(
        self, test_cases_source_code: list[str]
    ) -> list[str | None]:
        """Generates assertions concurrently for a list of test case source codes.

        Args:
            test_cases_source_code: The source codes of the test cases.

        Returns:
            List of generated assertions code strings.
        """
        if not test_cases_source_code:
            return []
        module_source_code = get_module_source_code()
        prompts = [
            AssertionGenerationPrompt(
                test_case_source_code=code,
                module_source_code=module_source_code,
            )
            for code in test_cases_source_code
        ]
        results = self.query_batch(prompts)
        return [self.extract_python_code_from_llm_output(res) for res in results]

    async def generate_assertions_for_test_cases_async(
        self, test_cases_source_code: list[str]
    ) -> list[str | None]:
        """Asynchronously generates assertions concurrently for test cases.

        Args:
            test_cases_source_code: The source codes of the test cases.

        Returns:
            List of generated assertions code strings.
        """
        if not test_cases_source_code:
            return []
        module_source_code = get_module_source_code()
        prompts = [
            AssertionGenerationPrompt(
                test_case_source_code=code,
                module_source_code=module_source_code,
            )
            for code in test_cases_source_code
        ]
        results = await self.query_batch_async(prompts)
        return [self.extract_python_code_from_llm_output(res) for res in results]

    def local_search_call(
        self,
        position,
        test_case_source_code: str,
        branch_coverage: list[LineAnnotation],
        module_source_code: str,
    ) -> str | None:
        """Changes the statement at the given position to increase branch coverage.

        Args:
            position (int): The position of the statement in the testcase.
            test_case_source_code (str): The source code of the test case.
            branch_coverage: The branch coverage of the test case of each branch.
            module_source_code (str): The source code of the module under test.

        Returns:
            Gives back the new line containing the changed statement as string.
        """
        prompt = LocalSearchPrompt(
            test_case_code=test_case_source_code,
            position=position,
            module_code=module_source_code,
            branch_coverage=branch_coverage,
            visibility_instructions=get_visibility_instructions(),
        )
        return self.query(prompt)
