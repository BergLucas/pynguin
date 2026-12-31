# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""This module generates unit tests for a given module using OpenAI's language model."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import datetime
import hashlib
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
    BudgetLeftTool,
    Conversation,
    EditTool,
    GetCoverageOverviewTool,
    GetFunctionCoverageTool,
    GetModuleOutlineTool,
    ListModulesTool,
    ReadModuleTool,
    ReadSuiteTool,
    ReplaceTestTool,
    RunPythonTool,
    SubmitSuiteTool,
    Tool,
    UseBackupTool,
    WriteSuiteTool,
    get_test_function_names,
    run_suite,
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

    from pynguin.analyses.module import TestCluster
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

_MAX_REPEAT_REFUSALS = 3
_MAX_IDENTICAL_RESULTS = 5
_MAX_IDENTICAL_SUITE_LOOPS = 10
_UNRUN_EDIT_NUDGE = 3
_MAX_GUARD_REFUSALS = 2
_MAX_EMPTY_SESSION_REFUSALS = 5
_MAX_EMPTY_COMMIT_REFUSALS = 2
_WRITE_FIRST_AFTER_CALLS = 4
_PROBE_LOOP_AFTER_CALLS = 4
_MAX_STUCK_RESTARTS = 1
_MAX_CONTEXT_RESTARTS = 2
_MAX_FAILED_NAMED = 5

_CONTEXT_TOOL_NAMES = frozenset({
    "list_modules",
    "get_module_outline",
    "read_module",
    "get_coverage_overview",
    "get_function_coverage",
    "run_python",
})

_SUITE_TOOLS = frozenset({"write_suite", "submit_suite", "replace_test", "edit", "use_backup"})

_EMPTY_COMMIT_ESCAPE = (
    "You have now tried this twice with nothing to commit. Do it "
    "differently: call write_suite again with a few tests in its code "
    "argument, then call submit_suite. If you only have one test, add it with "
    "replace_test(name=..., code=...) instead."
)

_FRESH_CONTEXT_NOTICE = (
    "Your previous session on this module ended in a loop of repeated tool "
    "calls, so this is a fresh conversation. Everything from it is still "
    "there: your suite (see read_suite), the tests kept so far, and your "
    "remaining budget (budget_left). Do NOT re-read the module from the "
    "start: read_suite and get_coverage_overview tell you where you stand. "
    "A call repeating one already answered here gets that same answer again, "
    "and a session that keeps repeating calls gets ended, so vary what you "
    "do: fix a failing test with replace_test, probe something you have not "
    "probed, or submit the suite as it stands."
)

_OUTPUT_LIMIT_NOTICE = (
    "Your last response hit the output token limit and was cut off. Continue "
    "from where it stopped: do not apologize, recap, or repeat what you "
    "already wrote. If you were writing tests, one test per call from now "
    "on (replace_test); if you were calling a tool, re-send that call in "
    "full but smaller."
)

_BACKUP_SAVED_NOTICE = (
    " What you had written is kept: call use_backup to take it, or ignore it and continue writing."
)

_PLAIN_BLOCK_NOTICE = (
    "Your answer held a ```python block but no tool call, so nothing was "
    "written or run. What you wrote is kept in the backup: call use_backup "
    "to take it into your suite, or send the block again in the same message "
    "as a write_suite call, then run it with submit_suite."
)

_SEEDED_FRESH_NOTICE = (
    "Your previous session on this module ended in a loop of repeated tool calls "
    "and wrote no suite, so the harness opened a fresh conversation and seeded its "
    "suite with the starter imports (pytest and the module under test): they ran "
    "and cover {percent:.0f}% of the module. Do not repeat the calls that looped: "
    "get_coverage_overview and budget_left tell you where you stand, grow the "
    "seeded imports into tests with replace_test(name, code), and run them with "
    "submit_suite."
)

_CONTEXT_FULL_NOTICE = (
    "Your conversation filled its context window, so it restarted from a fresh "
    "context. Nothing is lost: {state} Do not re-read what you already tested: "
    "resume with read_suite and get_coverage_overview, or submit the suite as it "
    "stands."
)

_CONTEXT_BACKUP_NOTICE = " Your last answer was cut off mid-suite: use_backup takes it in."


def _seed_import_suite(conversation: Conversation) -> str:
    """Seeds the starter imports into an empty suite and measures them.

    Args:
        conversation: The conversation whose empty suite receives the seed.

    Returns:
        The run report of the seeded imports.
    """
    _logger.info(
        "The harness conversation holds no suite; seeding the starter imports for %s.",
        config.configuration.module_name,
    )
    conversation.suite_source = f"""import pytest

import {config.configuration.module_name}
"""

    return run_suite(conversation)


def _build_tools(
    module_name: str,
    analysed_modules: dict[str, ModuleType],
    conversation: Conversation,
) -> dict[str, Tool]:
    """Builds the tools of one harness conversation.

    Args:
        module_name: The name of the module under test.
        analysed_modules: The modules the test cluster analysed, by name.
        conversation: The conversation state the suite tools share.

    Returns:
        The tools by name, in the order they are offered to the model.
    """
    module = analysed_modules.get(module_name)
    tools: list[Tool] = []

    if module is not None:
        tools += [
            ListModulesTool(module_name, analysed_modules),
            GetModuleOutlineTool(module_name, analysed_modules),
            ReadModuleTool(module_name, analysed_modules),
            GetCoverageOverviewTool(module_name, module, conversation),
            GetFunctionCoverageTool(module_name, module, conversation),
        ]

    tools += [
        SubmitSuiteTool(conversation),
        WriteSuiteTool(conversation),
        UseBackupTool(conversation),
        ReadSuiteTool(conversation),
        ReplaceTestTool(conversation),
        EditTool(conversation),
        RunPythonTool(conversation),
        BudgetLeftTool(conversation),
    ]

    return {tool.schema["function"]["name"]: tool for tool in tools}


class _HarnessSession:
    """One harness session: its state, the tools answering on it, and the policy over them."""

    def __init__(
        self,
        request: RenderedRequest,
        prompt: Prompt,
        conversation: Conversation,
        tools: dict[str, Tool],
        *,
        stream_turns: bool,
    ) -> None:
        """Opens one harness session on top of a fresh conversation.

        Args:
            request: The rendered first request of the conversation.
            prompt: The prompt the conversation starts from, for the trace.
            conversation: The shared state the tools and the guards work on.
            tools: The session's tools, by name.
            stream_turns: Whether the turns stream their answer.
        """
        self.request = request
        self.prompt = prompt
        self.conversation = conversation
        self.tools = tools
        self.schemas = [tool.schema for tool in tools.values()]
        self.messages: list[dict[str, Any]] = [dict(message) for message in request.messages]
        self.stream_turns = stream_turns
        self.content: str | None = None
        self.sent_upto = 0
        self.cut_offs = 0
        self.continuation_of: str | None = None
        self.restarts = 0
        self.context_restarts = 0
        self.current_context_size = 0
        self._reset_guards()

    def _reset_guards(self) -> None:
        """Clears the per-conversation guard state."""
        self.guard_refusals = 0
        self.withdraw_notice = ""
        self.repeat_refusals = 0
        self.seen_context_calls: set[str] = set()
        self.reservable: set[str] = set()
        self.last_result: str | None = None
        self.identical_results = 0
        self.last_call: str | None = None
        self.identical_calls = 0
        self.loop_on_suite = False

    def restart(self) -> bool:
        """Throws the conversation history away and starts over from the opening prompt.

        Returns:
            True when the restart bound is reached and the session ends
            instead, False when the fresh conversation goes out.
        """
        self.restarts += 1

        if self.restarts > _MAX_STUCK_RESTARTS:
            _logger.warning(
                "The harness conversation is stuck again after a fresh context; ending it."
            )
            return True

        _logger.warning(
            "The harness conversation is stuck on identical tool calls; "
            "restarting it from a fresh context."
        )
        notice = _FRESH_CONTEXT_NOTICE

        if not self.conversation.suite_source.strip():
            _seed_import_suite(self.conversation)
            notice = _SEEDED_FRESH_NOTICE.format(
                percent=self.conversation.last_run.get("percent", 0.0)
            )

        self.messages = [dict(message) for message in self.request.messages]
        self.messages.append({"role": "user", "content": notice})
        self.sent_upto = 0
        self.current_context_size = 0
        seen = self.seen_context_calls
        self._reset_guards()
        self.seen_context_calls = seen
        self.reservable = set(seen)

        return False

    def _chars_from(self, start: int) -> int:
        """Counts the characters of the messages from the start index.

        Args:
            start: The first message to count.

        Returns:
            The contents', tool-call names' and arguments' total length.
        """
        chars = 0

        for message in self.messages[start:]:
            chars += len(str(message.get("content") or ""))

            for call in message.get("tool_calls") or []:
                function = call.get("function", {})
                chars += len(str(function.get("name", "")))
                chars += len(str(function.get("arguments", "")))

        return chars

    def _context_tokens(self) -> int:
        """The size of the conversation's context so far, in tokens.

        Returns:
            What the last send's reported usage adds up to, plus a chars/4
            estimate of the tool results that arrived after that send and the
            endpoint has not seen yet; with no usage reported at all (an
            endpoint that reports none), a chars/4 estimate of every message.
        """
        if not self.current_context_size:
            return self._chars_from(0) // 4

        return self.current_context_size + self._chars_from(self.sent_upto + 1) // 4

    def _context_state_text(self) -> str:
        """Describes the conversation's live state for the context-full notice.

        Returns:
            The sentence describing the suite and its last run's coverage.
        """
        conversation = self.conversation

        if not conversation.suite_source.strip():
            return "no suite was written yet."

        tests = get_test_function_names(conversation.suite_source)

        if not conversation.last_run:
            return (
                f"your suite of {len(tests)} test functions is intact (read_suite), "
                "but none of them has run yet."
            )

        percent = conversation.last_run.get("percent", 0.0)

        return (
            f"your suite of {len(tests)} test functions is intact (read_suite) and "
            f"your last run covered {percent:.0f}% of the module."
        )

    def check_context(self) -> bool:
        """Judges the conversation's context use before the next send.

        Returns:
            True when the restart bound is reached and the session ends,
            False when the conversation keeps going.
        """
        window = config.configuration.large_language_model.harness_context_window
        buffer = config.configuration.large_language_model.harness_context_buffer
        self.conversation.context_used = self._context_tokens()

        if window <= 0 or not self.sent_upto:
            return False

        if self.conversation.context_used < window - buffer:
            return False

        self.context_restarts += 1

        if self.context_restarts > _MAX_CONTEXT_RESTARTS:
            _logger.warning(
                "The harness conversation filled its %d-token context window %d times; ending it.",
                window,
                self.context_restarts,
            )
            return True

        _logger.info(
            "The harness conversation filled its %d-token context window "
            "(~%d tokens used); restarting it from a fresh context.",
            window,
            self.conversation.context_used,
        )
        notice = _CONTEXT_FULL_NOTICE.format(state=self._context_state_text())

        if self.conversation.bank_backup(self.conversation.last_answer):
            notice += _CONTEXT_BACKUP_NOTICE

        self.messages = [dict(message) for message in self.request.messages]
        self.messages.append({"role": "user", "content": notice})
        self.sent_upto = 0
        self.current_context_size = 0
        refusals = self.guard_refusals
        self._reset_guards()
        self.guard_refusals = refusals

        return False

    def _withdraw(self, notice: str) -> str:
        """Takes the context tools out of the conversation and returns the notice.

        Args:
            notice: The message a withdrawn call answers with.

        Returns:
            The notice.
        """
        self.withdraw_notice = notice

        return notice

    def offered(self) -> list[dict]:
        """The tool schemas to offer this turn (withdrawn tools filtered out).

        Returns:
            The schemas of the tools still offered.
        """
        if not self.withdraw_notice:
            return self.schemas

        return [s for s in self.schemas if s["function"]["name"] not in _CONTEXT_TOOL_NAMES]

    def _refuse_repeat(self, name: str) -> str:
        """Answers a context call that repeats an already-served one.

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

        return self._withdraw(
            "You repeated refused reads: the context tools are gone from this "
            "session. Write tests from what is already in this conversation and "
            "submit them, or answer without a tool call to stop."
        )

    def _last_run_broken(self) -> bool:
        """Whether the suite holds tests but none of them passed its last run.

        Returns:
            True when the suite has test functions and either never ran or
            ran with every test failing.
        """
        conversation = self.conversation

        if not get_test_function_names(conversation.suite_source):
            return False

        if conversation.pytest_runs == 0:
            return True

        outcomes = conversation.last_run.get("outcomes", {})

        return not any(status == "PASSED" for status in outcomes.values())

    def _refusal_for(self, name: str, key: str) -> str:
        """The refusal a call meets before it is served, or "" when served.

        Args:
            name: The tool being called.
            key: The call's (name, arguments) identity.

        Returns:
            The refusal message, or "" when the call may be served.
        """
        if name not in _CONTEXT_TOOL_NAMES:
            return ""

        if self.withdraw_notice:
            return self.withdraw_notice

        seen = len(self.seen_context_calls)

        if seen >= _WRITE_FIRST_AFTER_CALLS and not get_test_function_names(
            self.conversation.suite_source
        ):
            return (
                f"You spent {seen} reads and probes and your suite"
                " still has no test. Write one now: call write_suite with a few"
                " tests from what you have already seen as its code argument"
                " (or put them in a ```python block at the END of this"
                " message), then call submit_suite. Tests bank their coverage"
                " the moment they run, so an early imperfect test is worth more"
                " than another read; after submitting, reads and probes are"
                " yours again."
            )

        if (
            name == "run_python"
            and self._last_run_broken()
            and self.conversation.probe_streak >= _PROBE_LOOP_AFTER_CALLS
        ):
            return (
                "run_python: your last probes banked nothing while "
                "your tests all fail. A probe is not a fix: change the "
                "suite with replace_test(name, code), then call "
                "submit_suite. Once a submission has a test passing, "
                "the probes are yours again."
            )

        if key not in self.seen_context_calls:
            return ""

        if key in self.reservable:
            # The call's answer left the conversation with the history a
            # restart replaced: the model lacks it again, so it gets served
            # one last time.
            self.reservable.discard(key)
            return ""

        return self._refuse_repeat(name)

    def _note_context_call(self, key: str, budget: int | None) -> None:
        """Remembers a served context call and applies the call budget.

        Args:
            key: The call's (name, arguments) identity.
            budget: The context-call budget, or None when unlimited.
        """
        self.seen_context_calls.add(key)
        seen = len(self.seen_context_calls)

        if budget is not None and seen >= budget:
            self._withdraw(
                f"Context-tool budget of {seen} calls exhausted: work on "
                "from what you already read, or run and submit tests."
            )

    def _annotate(
        self,
        name: str,
        result: str,
        source_before: str,
        runs_before: int,
    ) -> str:
        """Pushes the model forward after one served call.

        Args:
            name: The tool that answered.
            result: The tool's result message.
            source_before: The suite source before the call, to tell the calls
                that changed the suite from the ones that refused.
            runs_before: The run count before the call, to spare the calls
                that just ran the suite.

        Returns:
            The result, with the push appended where a streak asks for one.
        """
        conversation = self.conversation
        suite_changed = (
            name in _SUITE_TOOLS
            and conversation.suite_source != source_before
            and conversation.pytest_runs == runs_before
        )

        if name == "write_suite" and conversation.empty_commit_streak >= _MAX_EMPTY_COMMIT_REFUSALS:
            return f"{result} {_EMPTY_COMMIT_ESCAPE}"

        if not suite_changed:
            return result

        conversation.unrun_edits += 1

        if conversation.unrun_edits < _UNRUN_EDIT_NUDGE:
            return result

        return (
            f"{result}\nNext concrete step: call submit_suite now to run "
            f"these {conversation.unrun_edits} unrun edits. Their failures and "
            "coverage are what your next edits should be based on."
        )

    def finish_guard(self) -> str | None:
        """Judges the model's attempt to end the conversation with a plain answer.

        Returns:
            None to end the conversation, or the message the model gets back.
        """
        conversation = self.conversation
        deadline = conversation.deadline
        out_of_time = deadline is not None and deadline - time.monotonic() <= 0
        empty = conversation.pytest_runs == 0
        refusal_limit = _MAX_EMPTY_SESSION_REFUSALS if empty else _MAX_GUARD_REFUSALS
        self.guard_refusals += 1

        if out_of_time or self.guard_refusals > refusal_limit:
            conversation.ended = True
            return None

        if empty:
            if conversation.backup.strip():
                return (
                    "You have not submitted any test yet, so nothing was ever "
                    "run or measured, while you have a banked half-suite from "
                    "a cut-off answer: call use_backup to take it into your "
                    "suite, fix its cut-off end with replace_test and run it "
                    "with submit_suite now."
                )

            if not conversation.suite_source.strip():
                _seed_import_suite(conversation)

                return (
                    "Your answer ended a run that had written and measured nothing, so "
                    "the harness seeded its starter imports (pytest and the module under "
                    "test) and ran them: the module coverage is "
                    f"{conversation.last_run.get('percent', 0):.0f}%. Another plain answer "
                    "ends the run on them: grow them into a suite with replace_test("
                    "name, code) and run it with submit_suite."
                )

            return (
                "You have not submitted any test yet, so nothing was ever run "
                "or measured: that answer ends a run with no evidence it could "
                "have gone further. Write one test with replace_test(name, "
                "code) and run it with submit_suite now."
            )

        run = conversation.last_run
        outcomes: dict[str, str] = run.get("outcomes") or {}
        failed = [name for name, status in outcomes.items() if status in {"FAILED", "ERROR"}]

        if failed:
            return (
                f"{len(failed)} of your tests failed in the last pytest run "
                f"({', '.join(failed[:_MAX_FAILED_NAMED])}). Fix them with "
                "replace_test(name, "
                "code) and submit_suite again. If a test asserts behaviour the "
                "module truly does not have, delete it. When everything runs "
                "and you cannot raise the coverage further, answer without a "
                "tool call once more to end the session."
            )

        return (
            f"The last pytest run covered {run.get('percent', 0):.0f}% of the "
            "module. If you are confident nothing more can be covered, answer "
            "without a tool call once more to end the session. Otherwise check "
            "get_coverage_overview for the callables still uncovered and write "
            "tests for them."
        )

    @staticmethod
    def _call_shape(name: str, handler: Callable[..., str]) -> str:
        """The exact call shape of a tool, for the argument-error answer.

        Args:
            name: The tool name.
            handler: The tool the call failed on.

        Returns:
            A Python stub line naming the tool, its parameters with their
            annotations and defaults, and a str return type.
        """
        try:
            signature = inspect.signature(handler, eval_str=True)
        except Exception:  # noqa: BLE001
            signature = inspect.signature(handler)

        parts: list[str] = []

        for parameter in signature.parameters.values():
            piece = parameter.name
            if parameter.annotation is not inspect.Parameter.empty:
                piece += f": {inspect.formatannotation(parameter.annotation)}"
            if parameter.default is not inspect.Parameter.empty:
                piece += f" = {parameter.default!r}"

            parts.append(piece)

        return f"def {name}({', '.join(parts)}) -> str: ..."

    def _call_tool(self, name: str, arguments: Any) -> str:
        """Executes one tool call and returns its result for the model.

        Args:
            name: The tool name.
            arguments: The JSON-decoded arguments from the model.

        Returns:
            The tool result, or the error description for the model.
        """
        tool = self.tools.get(name)

        if tool is None:
            return f"Unknown tool {name!r}; use one of {sorted(self.tools)}."

        if not isinstance(arguments, dict):
            return "error: tool arguments must be a JSON object"

        try:
            return tool(**arguments)
        except TypeError as error:
            return f"error: {error}. Correct call shape: {self._call_shape(name, tool)}"
        except Exception as error:
            _logger.exception("Tool %s failed", name)
            return f"error: {error}"

    @property
    def stuck(self) -> bool:
        """Whether the model loops on the same tool calls.

        Returns:
            True once a streak of identical results, or of the same call
            re-sent, passes its bound.  A streak on the suite tools gets the
            looser bound of _MAX_IDENTICAL_SUITE_LOOPS.
        """
        bound = _MAX_IDENTICAL_SUITE_LOOPS if self.loop_on_suite else _MAX_IDENTICAL_RESULTS

        return max(self.identical_results, self.identical_calls) >= bound

    def serve_call(self, name: str, arguments: str) -> str:
        """Serves one tool call: guards it, answers it, and counts the streaks.

        Args:
            name: The tool's name.
            arguments: The raw JSON arguments.

        Returns:
            The result message the model gets back.
        """
        call_id = f"{name}|{arguments or ''}"
        key = hashlib.sha256(call_id.encode("utf-8")).hexdigest()

        if refusal := self._refusal_for(name, key):
            result = refusal
        else:
            self.repeat_refusals = 0

            try:
                parsed = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                parsed = None

            source_before = self.conversation.suite_source
            runs_before = self.conversation.pytest_runs
            result = self._call_tool(name, parsed)
            result = self._annotate(name, result, source_before, runs_before)

            if name in _CONTEXT_TOOL_NAMES:
                max_calls = config.configuration.large_language_model.context_tools_max_calls
                budget = max_calls if max_calls is not None and max_calls > 0 else None
                self._note_context_call(key, budget)
                count(RuntimeVariable.LLMContextToolCalls)

            if self.conversation.pytest_runs != runs_before:
                self.seen_context_calls.clear()

        if result == self.last_result:
            self.identical_results += 1
        else:
            self.last_result = result
            self.identical_results = 1

        if key == self.last_call:
            self.identical_calls += 1
        else:
            self.last_call = key
            self.identical_calls = 1

        self.loop_on_suite = name in _SUITE_TOOLS

        return result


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
        self._search_deadline: float | None = None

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
        """Set the wall-clock deadline of the running search.

        Every LLM request this agent sends afterwards clamps its timeout to the
        time left and starts nothing new once the deadline has passed.

        Args:
            deadline: The wall-clock deadline, or *None* for no deadline.
        """
        self._search_deadline = deadline

    def _send_turn(
        self,
        turn_request: RenderedRequest,
        messages: list[dict[str, Any]],
        usage: CallUsage,
        *,
        stream: bool = False,
    ) -> Any | None:
        """Sends one assistant turn of the tool-calling conversation.

        Args:
            turn_request: The request for this turn (with the tools attached).
            messages: The conversation so far.
            usage: The per-call usage the client fills in.
            stream: Whether to stream the turn.

        Returns:
            The assistant message, or None if the call failed.
        """
        self._llm_calls_counter += 1
        self._llm_logical_queries += 1
        start_time = time.time_ns()

        try:
            message = self._client.send_message(
                turn_request,
                usage=usage,
                deadline=self._search_deadline,
                messages=messages,
                stream=stream,
            )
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

    def _finish_turn(
        self,
        record: LLMCallRecord,
        response: str | None,
        usage: CallUsage,
        started: float,
    ) -> None:
        """Counts and writes the trace record of one finished turn.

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

    @staticmethod
    def serialize_tool_calls(message: object) -> list[dict]:
        """Converts the tool calls of an assistant message into chat-format dicts.

        Args:
            message: The assistant message.

        Returns:
            A list of chat-format dicts.
        """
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

    def _answer_tool_turn(
        self,
        session: _HarnessSession,
        record: LLMCallRecord,
        text: str,
        calls: list[dict],
    ) -> bool:
        """Serves one tool turn's calls, and restarts a conversation stuck on them.

        Args:
            session: The session the turn ran in.
            record: The turn's trace record, for the tool-call log.
            text: The answer text carrying the calls.
            calls: The serialised tool calls.

        Returns:
            True when the conversation is over, False when the next turn goes out.
        """
        session.messages.append({"role": "assistant", "content": text, "tool_calls": calls})

        log: list[dict] = []

        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            result = session.serve_call(name, arguments)
            session.messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result,
            })
            log.append({
                "name": name,
                "arguments": arguments[:500],
                "result_chars": len(result),
                # The result text itself is not repeated here: it is in the
                # next turn's record, as the prompt message the model got.
            })

        record.tool_calls = log

        if not session.stuck:
            return False

        return session.restart()

    def _continue_cut_off_turn(
        self,
        session: _HarnessSession,
        record: LLMCallRecord,
        text: str,
    ) -> bool:
        """Handles a turn that ended mid answer (at the output cap, or on a stream that died).

        Args:
            session: The session the turn ran in.
            record: The turn's trace record, for the continuation's parent id.
            text: The partial answer text.

        Returns:
            True when the conversation is over, False when the next turn goes out.
        """
        limit = config.configuration.large_language_model.harness_output_limit_continuations
        session.cut_offs += 1
        saved = session.conversation.bank_backup(text)
        session.messages.append({"role": "assistant", "content": text})

        if session.cut_offs <= limit:
            session.continuation_of = record.call_id
            notice = _OUTPUT_LIMIT_NOTICE + (_BACKUP_SAVED_NOTICE if saved else "")
            session.messages.append({"role": "user", "content": notice})
            return False

        _logger.warning(
            "The harness answer stayed truncated after %d output-limit "
            "continuations; treating it as the model's answer.",
            limit,
        )
        session.cut_offs = 0
        session.continuation_of = None
        verdict = session.finish_guard()

        if verdict is None:
            return True

        session.messages.append({"role": "user", "content": verdict})

        return False

    def _answer_plain_turn(self, session: _HarnessSession, text: str) -> bool:
        """Handles a plain answer with no tool call.

        Args:
            session: The session the turn ran in.
            text: The answer text.

        Returns:
            True when the conversation is over, False when the next turn goes out.
        """
        session.messages.append({"role": "assistant", "content": text})

        if session.conversation.bank_backup(text):
            session.messages.append({"role": "user", "content": _PLAIN_BLOCK_NOTICE})
            return False

        verdict = session.finish_guard()

        if verdict is None:
            return True

        session.messages.append({"role": "user", "content": verdict})

        return False

    def _run_harness_turn(self, session: _HarnessSession) -> bool:
        """Runs one assistant turn: sends it and acts on its answer.

        Args:
            session: The session to run the turn in.

        Returns:
            True when the conversation is over, False when the next turn goes out.
        """
        if session.check_context():
            return True

        llm_config = config.configuration.large_language_model
        max_tokens = (
            llm_config.harness_max_output_tokens or None
            if session.stream_turns
            else session.request.max_tokens
        )
        turn_request = dataclasses.replace(
            session.request,
            tools=session.offered() or None,
            max_tokens=max_tokens,
        )
        record = _new_record(
            turn_request,
            session.prompt,
            purpose=CallPurpose.HARNESS.value,
            parent_call_id=session.continuation_of,
        )

        if session.sent_upto:
            # Recording the whole conversation in every record would repeat
            # the history (and the opening prompt) once per turn: record
            # only what arrived since the model's previous answer.
            record.prompt = session.messages[session.sent_upto + 1 :]

        usage = CallUsage()
        started = time.perf_counter()
        session.sent_upto = len(session.messages)
        message = self._send_turn(
            turn_request,
            session.messages,
            usage,
            stream=session.stream_turns,
        )

        if message is None:
            self._finish_turn(record, None, usage, started)
            return True

        if usage.input_tokens:
            session.current_context_size = (
                usage.input_tokens + usage.output_tokens + usage.reasoning_tokens
            )

        calls = self.serialize_tool_calls(message)
        text = message.content or ""
        session.content = text or session.content
        record.response = text
        session.conversation.last_answer = text

        self._sync_usage()
        seconds = self._llm_calls_timer / 1e9
        tokens = self._llm_output_tokens

        if tokens > 0 and seconds > 0:
            session.conversation.speed = tokens / seconds

        if session.stream_turns and (
            usage.finish_reason == "length" or (usage.error is not None and text)
        ):
            done = self._continue_cut_off_turn(session, record, text)
        else:
            session.cut_offs = 0
            session.continuation_of = None

            if calls:
                done = self._answer_tool_turn(session, record, text, calls)
            else:
                done = self._answer_plain_turn(session, text)

        self._finish_turn(record, record.response, usage, started)

        return done

    def generate_tests_with_tools(
        self,
        request: RenderedRequest,
        prompt: Prompt,
        test_cluster: TestCluster,
        *,
        max_turns: int,
    ) -> Conversation:
        """Generates tests by driving one persistent tool-calling conversation.

        Args:
            request: The rendered first request (its model and sampling settings
                are reused for every turn).
            prompt: The prompt the conversation started from, for the trace.
            test_cluster: The analysed cluster, whose analysed_modules the
                context tools read.
            max_turns: The maximum number of assistant turns.

        Returns:
            The session's conversation state.
        """
        conversation = Conversation(self._search_deadline)
        tools = _build_tools(
            config.configuration.module_name,
            test_cluster.analysed_modules,
            conversation,
        )
        session = _HarnessSession(
            request,
            prompt,
            conversation,
            tools,
            stream_turns=bool(config.configuration.large_language_model.harness_stream_turns),
        )

        for _ in range(max(2, max_turns)):
            if self._run_harness_turn(session):
                break
        else:
            _logger.warning(
                "The harness conversation reached its %d-turn bound.",
                max_turns,
            )

        if conversation.unrun_edits and get_test_function_names(conversation.suite_source):
            _logger.info("The conversation ended with unrun suite edits; running them once.")

            measured = copy.copy(conversation)

            run_suite(conversation)

            if conversation.last_run.get("percent", 0.0) < measured.last_run.get("percent", 0.0):
                conversation = measured

        if not conversation.suite_source.strip():
            _logger.info("The harness session left no suite; seeding the starter imports.")
            _seed_import_suite(conversation)

        return conversation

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
            response_text = self._client.send(
                request,
                usage=usage,
                deadline=self._search_deadline,
            )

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
            response_text = await self._client.send_async(
                request,
                usage=usage,
                deadline=self._search_deadline,
            )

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
                uncached_requests,
                max_concurrency=max_concurrency,
                usages=usages,
                deadline=self._search_deadline,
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
