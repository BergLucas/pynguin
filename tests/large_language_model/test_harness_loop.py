# ruff: noqa: E501
# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import importlib
import json
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

import pynguin.configuration as config
import pynguin.large_language_model.tools as tools_module
from pynguin.large_language_model import llmagent
from pynguin.large_language_model.llmagent import LLMAgent
from pynguin.large_language_model.prompts.harnessprompt import HarnessPrompt
from pynguin.large_language_model.request import RenderedRequest
from pynguin.utils.statistics import stats as stat
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from pynguin.large_language_model.tracing import CallUsage

SUT = "tests.fixtures.llm_tools.sample"

SUITE = "def test_add_zero():\n    assert 0 == 0\n"

SUITE_BLOCK = f"```python\n{SUITE}```"

CONTEXT_SCHEMAS = [
    "list_modules",
    "get_module_outline",
    "read_module",
    "get_coverage_overview",
    "get_function_coverage",
]

SUITE_SCHEMAS = [
    "submit_suite",
    "write_suite",
    "use_backup",
    "read_suite",
    "replace_test",
    "edit",
    "run_python",
    "budget_left",
]

ALL_SCHEMAS = CONTEXT_SCHEMAS + SUITE_SCHEMAS

SUITE_RUN_REPORT = """pytest ran your suite: 1 test functions, 1 passed, 0 failed (exit 0). Module coverage 42%.
Per test:
PASSED test_add_zero"""

WRITE_STORED = (
    "write_suite: your suite source now holds 1 test functions. Call submit_suite to run them."
)

NEVER_SUBMITTED = (
    "You have not submitted any test yet, so nothing was ever run or measured: that "
    "answer ends a run with no evidence it could have gone further. Write one test "
    "with replace_test(name, code) and run it with submit_suite now."
)

BANKED = (
    "You have not submitted any test yet, so nothing was ever run or measured, "
    "while you have a banked half-suite from a cut-off answer: call use_backup "
    "to take it into your suite, fix its cut-off end with replace_test and run "
    "it with submit_suite now."
)

SEEDED_STARTER_42 = (
    "Your answer ended a run that had written and measured nothing, so the harness "
    "seeded its starter imports (pytest and the module under test) and ran them: the "
    "module coverage is 42%. Another plain answer ends the run on them: grow them "
    "into a suite with replace_test(name, code) and run it with submit_suite."
)

SEEDED_FRESH_42 = (
    "Your previous session on this module ended in a loop of repeated tool calls "
    "and wrote no suite, so the harness opened a fresh conversation and seeded its "
    "suite with the starter imports (pytest and the module under test): they ran "
    "and cover 42% of the module. Do not repeat the calls that looped: "
    "get_coverage_overview and budget_left tell you where you stand, grow the "
    "seeded imports into tests with replace_test(name, code), and run them with "
    "submit_suite."
)

SEED_SOURCE = f"import pytest\n\nimport {SUT}\n"

FAILED_1 = (
    "1 of your tests failed in the last pytest run (test_a). Fix them with "
    "replace_test(name, code) and submit_suite again. If a test asserts "
    "behaviour the module truly does not have, delete it. When everything "
    "runs and you cannot raise the coverage further, answer without a tool "
    "call once more to end the session."
)

COVERED_62 = (
    "The last pytest run covered 62% of the module. If you are confident "
    "nothing more can be covered, answer without a tool call once more to "
    "end the session. Otherwise check get_coverage_overview for the callables "
    "still uncovered and write tests for them."
)

NO_BLOCK = (
    "write_suite: nothing to commit: no code argument and no ```python block in "
    "your message. Put the FULL suite source (imports and every test_ function) "
    "in this call's code argument (or in one ```python block at the END of THIS "
    "message) and call write_suite again. A message that only announces the "
    "tests commits nothing."
)

ESCAPE = (
    " You have now tried this twice with nothing to commit. Do it "
    "differently: call write_suite again with a few tests in its code "
    "argument, then call submit_suite. If you only have one test, add it with "
    "replace_test(name=..., code=...) instead."
)

NUDGE = (
    "\nNext concrete step: call submit_suite now to run these 3 unrun edits. Their "
    "failures and coverage are what your next edits should be based on."
)

COVERED_42 = (
    "The last pytest run covered 42% of the module. If you are confident nothing "
    "more can be covered, answer without a tool call once more to end the session. "
    "Otherwise check get_coverage_overview for the callables still uncovered and "
    "write tests for them."
)

REPEAT_REFUSAL = (
    "list_modules: you already called this with these arguments and the answer "
    "is in this conversation; nothing changed since. Write and submit tests "
    "instead of re-reading."
)

WITHDRAWN = (
    "You repeated refused reads: the context tools are gone from this session. "
    "Write tests from what is already in this conversation and submit them, or "
    "answer without a tool call to stop."
)

WRITE_FIRST = (
    "You spent 4 reads and probes and your suite still has no test. Write one "
    "now: call write_suite with a few tests from what you have already seen as "
    "its code argument (or put them in a ```python block at the END of this "
    "message), then call submit_suite. Tests bank their coverage the moment "
    "they run, so an early imperfect test is worth more than another read; "
    "after submitting, reads and probes are yours again."
)

PROBE_REFUSAL = (
    "run_python: your last probes banked nothing while your tests all fail. A "
    "probe is not a fix: change the suite with replace_test(name, code), then "
    "call submit_suite. Once a submission has a test passing, the probes are "
    "yours again."
)

BUDGET_EXHAUSTED = (
    "Context-tool budget of 1 calls exhausted: work on from what you already "
    "read, or run and submit tests."
)

PLAIN_BLOCK = (
    "Your answer held a ```python block but no tool call, so nothing was written"
    " or run. What you wrote is kept in the backup: call use_backup to take it"
    " into your suite, or send the block again in the same message as a"
    " write_suite call, then run it with submit_suite."
)

NO_TESTS = (
    "No test has run yet, so there is no coverage to report. "
    "Get the module outline and write your tests from it."
)

OUTPUT_LIMIT = (
    "Your last response hit the output token limit and was cut off. Continue from "
    "where it stopped: do not apologize, recap, or repeat what you already wrote. "
    "If you were writing tests, one test per call from now on (replace_test); if "
    "you were calling a tool, re-send that call in full but smaller."
)

BACKUP_KEPT = (
    " What you had written is kept: call use_backup to take it, or ignore it and continue writing."
)


def _assistant(content=None, tool_calls=None):
    calls = [
        SimpleNamespace(
            id=f"call_{i}",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for i, (name, args) in enumerate(tool_calls or [])
    ]

    return SimpleNamespace(content=content, tool_calls=calls)


def _message(content=None, finish_reason=None):
    message = _assistant(content=content)
    message.finish_reason = finish_reason

    return message


def _request():
    return RenderedRequest(
        messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "write tests"},
        ],
        model="fake-model",
        temperature=0.0,
    )


def _value(variable: RuntimeVariable):
    output_variable = stat.statistics_tracker.output_variables.get(variable.name)

    return None if output_variable is None else output_variable.value


def _deadline_past(agent):
    """Runs the session as one whose wall-clock budget is already over."""
    agent._search_deadline = time.monotonic() - 1


@pytest.fixture
def sample():
    return importlib.import_module(SUT)


@pytest.fixture
def conversation():
    """A conversation state with no configured time limit."""
    return tools_module.Conversation()


@pytest.fixture
def prompt():
    harness = HarnessPrompt(module_name="m", module_path="m.py")

    assert harness.render_request().max_tokens is None

    return harness


class _MockAgent(LLMAgent):
    """An agent whose scripted messages stand in for the LLM's answers."""

    def __init__(self) -> None:
        self._model_name = "fake-model"
        self._llm_calls_counter = 0
        self._llm_calls_timer = 0
        self._llm_calls_with_no_python_code = 0
        self._llm_input_tokens = 0
        self._llm_output_tokens = 0
        self._reported_stats: dict = {}
        self._llm_logical_queries = 0
        self._llm_endpoint_requests = 0
        self._llm_cache_hits = 0
        self._search_deadline: float | None = None
        self.script: list = []
        self.turns: list = []
        self.requests: list = []
        self.stream_error = False

    def _send_turn(
        self,
        turn_request: RenderedRequest,
        messages: list[dict[str, Any]],
        usage: CallUsage,
        *,
        stream: bool = False,
    ) -> Any | None:
        self.turns.append(list(messages))
        self.requests.append(turn_request)
        message = self.script.pop(0)
        usage.finish_reason = getattr(message, "finish_reason", None)
        usage.input_tokens = getattr(message, "input_tokens", 0)

        if self.stream_error and len(self.turns) == 1:
            usage.error = "APITimeoutError('stream died')"
            self.stream_error = False

        return message

    def _sync_usage(self) -> None:
        """The scripted turns report no usage."""


@pytest.fixture
def agent(monkeypatch):
    """An agent serving the scripted turns."""
    monkeypatch.setattr(config.configuration.large_language_model, "harness_stream_turns", False)

    return _MockAgent()


@pytest.fixture
def fake_pytest(monkeypatch):
    """Stands in for the pytest subprocess, answering with a passing run."""
    calls: list[str] = []

    def fake(conversation, *_):
        calls.append(conversation.suite_source)

        return {
            "exit": 0,
            "percent": 42.0,
            "outcomes": {"test_add_zero": "PASSED"},
            "output": "",
        }

    monkeypatch.setattr(tools_module, "_exec_pytest", fake)

    return calls


@pytest.fixture
def run(agent, prompt, sample, tmp_path, monkeypatch):
    """Runs the scripted conversation over the sample's real tools."""

    def go(*, max_turns=40):
        monkeypatch.setattr(config.configuration, "module_name", SUT)
        monkeypatch.setattr(config.configuration.test_case_output, "output_path", str(tmp_path))
        cluster = SimpleNamespace(analysed_modules={SUT: sample})

        return agent.generate_tests_with_tools(_request(), prompt, cluster, max_turns=max_turns)

    return go


def _run_streamed(agent, run, *, stream_error=False):
    """Runs the scripted turns through the streaming paths of the loop."""
    agent.stream_error = stream_error
    agent._search_deadline = time.monotonic() - 1

    return run()


def test_conversation_serves_the_tools_and_keeps_history(agent, run, fake_pytest):
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": 14, "limit": 2})]),
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})]),
        _assistant(tool_calls=[("submit_suite", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert fake_pytest == [SUITE]
    assert conversation.suite_source == SUITE
    assert [message["role"] for message in agent.turns[-1]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    expected = f"""# {SUT}, lines 14-15 of 29
  14 | def add(a, b):
  15 |     \"\"\"Add two numbers."""

    assert agent.turns[1][-1]["content"] == expected
    assert agent.turns[2][-1]["content"] == WRITE_STORED
    assert agent.turns[3][-1]["content"] == SUITE_RUN_REPORT


def test_plain_answer_with_a_block_is_banked_and_sent_back(agent, run, fake_pytest):
    agent.script[:] = [
        _assistant(content=f"Here you go:\n{SUITE_BLOCK}"),
        _assistant(tool_calls=[("use_backup", {"mode": "overwrite"})]),
        _assistant(tool_calls=[("submit_suite", {})]),
        _assistant(content="done"),
        _assistant(content="done"),
        _assistant(content="done"),
    ]
    conversation = run()

    assert conversation.ended
    assert conversation.backup == SUITE
    assert agent.turns[1][-2] == {"role": "assistant", "content": f"Here you go:\n{SUITE_BLOCK}"}
    assert agent.turns[1][-1] == {"role": "user", "content": PLAIN_BLOCK}
    assert fake_pytest == [SUITE]
    assert agent.turns[3][-1]["content"] == SUITE_RUN_REPORT


def test_plain_answers_end_in_a_seeded_starter_import(agent, run, fake_pytest):
    refusals = llmagent._MAX_EMPTY_SESSION_REFUSALS
    agent.script[:] = [_assistant(content="I will write the tests now.")] * (refusals + 1)
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert conversation.pytest_runs == 1
    assert conversation.last_answer == "I will write the tests now."
    assert conversation.suite_source == SEED_SOURCE
    assert fake_pytest == [SEED_SOURCE]
    assert len(agent.turns) == 1


def test_the_empty_session_refusal_seeds_and_shows_the_starter(agent, run, fake_pytest):
    agent.script[:] = [
        _assistant(content="I will write the tests now."),
        _assistant(content="done"),
        _assistant(content="done"),
    ]
    conversation = run()

    assert conversation.ended
    assert conversation.suite_source == SEED_SOURCE
    assert fake_pytest == [SEED_SOURCE]
    assert agent.turns[1][-1] == {"role": "user", "content": SEEDED_STARTER_42}
    assert len(agent.turns) == 3


def test_the_guard_keeps_the_model_working_after_a_run(agent, run, fake_pytest):
    agent.script[:] = [
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {}), ("submit_suite", {})]),
        _assistant(content="done"),
        _assistant(content="done"),
        _assistant(content="done"),
    ]
    conversation = run()

    assert conversation.ended
    assert fake_pytest == [SUITE]
    assert agent.turns[2][-1] == {"role": "user", "content": COVERED_42}
    assert len(agent.turns) == 4


def test_failed_turn_ends_the_session(agent, run, fake_pytest):
    agent.script[:] = [None]
    conversation = run()

    assert not conversation.ended
    assert not conversation.last_answer
    assert conversation.suite_source == SEED_SOURCE
    assert fake_pytest == [SEED_SOURCE]


def test_turn_bound_ends_the_session(agent, run):
    agent.script[:] = [_assistant(tool_calls=[("read_suite", {})])] * 3
    conversation = run(max_turns=3)

    assert not conversation.ended
    assert len(agent.turns) == 3


def test_repeated_context_call_is_refused_until_a_submission(agent, run, fake_pytest):
    agent.script[:] = [
        _assistant(tool_calls=[("list_modules", {})]),
        _assistant(tool_calls=[("list_modules", {})]),
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {}), ("submit_suite", {})]),
        _assistant(tool_calls=[("list_modules", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert fake_pytest == [SUITE]
    assert agent.turns[2][-1]["content"] == REPEAT_REFUSAL
    assert agent.turns[4][-1]["content"].startswith(f"# modules analysed for `{SUT}`")


def test_repeated_refusals_withdraw_the_context_tools(agent, run):
    agent.script[:] = [_assistant(tool_calls=[("list_modules", {})])] * 4 + [
        _assistant(content="done")
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert agent.turns[2][-1]["content"] == REPEAT_REFUSAL
    assert agent.turns[3][-1]["content"] == REPEAT_REFUSAL
    assert agent.turns[4][-1]["content"] == WITHDRAWN
    assert [s["function"]["name"] for s in agent.requests[0].tools] == ALL_SCHEMAS
    assert [s["function"]["name"] for s in agent.requests[4].tools] == [
        name for name in SUITE_SCHEMAS if name != "run_python"
    ]


def test_a_new_call_resets_the_repeat_counter(agent, run):
    agent.script[:] = [
        _assistant(tool_calls=[("list_modules", {})]),
        _assistant(tool_calls=[("list_modules", {})]),
        _assistant(tool_calls=[("list_modules", {"offset": 1})]),
        _assistant(tool_calls=[("list_modules", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert agent.turns[2][-1]["content"] == REPEAT_REFUSAL
    assert agent.turns[4][-1]["content"] == REPEAT_REFUSAL
    assert "list_modules" in [s["function"]["name"] for s in agent.requests[-1].tools]


def test_context_tool_budget_withdraws_the_context_tools(agent, run, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "context_tools_max_calls", 1)
    agent.script[:] = [
        _assistant(tool_calls=[("list_modules", {})]),
        _assistant(tool_calls=[("list_modules", {"offset": 1})]),
        _assistant(tool_calls=[("read_suite", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert agent.turns[2][-1]["content"] == BUDGET_EXHAUSTED
    assert agent.requests[2].tools is not None
    third_tools = [s["function"]["name"] for s in agent.requests[2].tools]

    assert "list_modules" not in third_tools
    assert "read_suite" in third_tools


def test_read_only_model_meets_the_write_first_guard(agent, run):
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": line})]) for line in (1, 3, 5, 7, 9)
    ] + [_assistant(content="done")]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    refusal = agent.turns[-1][-1]

    assert refusal["role"] == "tool"
    assert refusal["content"] == WRITE_FIRST


def test_a_suite_without_tests_still_meets_the_write_first_guard(agent, run):
    imports = f"import pytest\n\nimport {SUT}\n"
    agent.script[:] = (
        [_assistant(content=f"```python\n{imports}```", tool_calls=[("write_suite", {})])]
        + [_assistant(tool_calls=[("read_module", {"offset": line})]) for line in (1, 3, 5, 7, 9)]
        + [_assistant(content="done")]
    )
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    refusal = agent.turns[-1][-1]

    assert refusal["role"] == "tool"
    assert refusal["content"] == WRITE_FIRST


def test_probes_spend_the_write_first_budget(agent, run):
    agent.script[:] = [
        _assistant(tool_calls=[("run_python", {"code": f"print({i})"})]) for i in range(5)
    ] + [_assistant(content="done")]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    refusal = agent.turns[-1][-1]

    assert refusal["role"] == "tool"
    assert refusal["content"] == WRITE_FIRST


def _failing_pytest(monkeypatch):
    """Stands in for the pytest subprocess, answering with an all-failing run."""

    def fake(_conversation, *_):
        return {
            "exit": 1,
            "percent": 21.0,
            "outcomes": {"test_add_zero": "FAILED"},
            "output": "",
        }

    monkeypatch.setattr(tools_module, "_exec_pytest", fake)


def _probe(i):
    return _assistant(tool_calls=[("run_python", {"code": f"print({i})"})])


def _tool_messages(agent):
    return [m["content"] for m in agent.turns[-1] if m["role"] == "tool"]


def test_probing_all_failing_tests_gets_refused(agent, run, monkeypatch):
    _failing_pytest(monkeypatch)
    fixed = "def test_add_zero():\n    assert 1 == 1\n"
    agent.script[:] = (
        [
            _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})]),
            _assistant(tool_calls=[("submit_suite", {})]),
        ]
        + [_probe(i) for i in range(4)]
        + [_probe(9)]
        + [
            _assistant(tool_calls=[("replace_test", {"name": "test_add_zero", "code": fixed})]),
            _assistant(tool_calls=[("submit_suite", {})]),
            _probe(10),
        ]
        + [_assistant(content="done")]
    )
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert _tool_messages(agent).count(PROBE_REFUSAL) == 1
    assert "probe exit=0" in _tool_messages(agent)[-1]


def test_probes_stay_refused_until_a_submission(agent, run, monkeypatch):
    _failing_pytest(monkeypatch)
    agent.script[:] = (
        [
            _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})]),
            _assistant(tool_calls=[("submit_suite", {})]),
        ]
        + [_probe(i) for i in range(4)]
        + [_probe(4), _probe(5), _probe(6)]
        + [_assistant(content="done")]
    )
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert _tool_messages(agent).count(PROBE_REFUSAL) == 3


def test_probing_a_partially_passing_suite_is_free(agent, run, fake_pytest):  # noqa: ARG001
    agent.script[:] = (
        [
            _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})]),
            _assistant(tool_calls=[("submit_suite", {})]),
        ]
        + [_probe(i) for i in range(8)]
        + [_assistant(content="done")]
    )
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert _tool_messages(agent).count(PROBE_REFUSAL) == 0


def test_writing_lifts_the_write_first_guard(agent, run, fake_pytest):
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": line})]) for line in (1, 3, 5, 7)
    ] + [
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {}), ("submit_suite", {})]),
        _assistant(tool_calls=[("read_module", {"offset": 9})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert fake_pytest == [SUITE]
    assert "   9 | " in agent.turns[-1][-1]["content"]


def _read(symbol):
    return _assistant(tool_calls=[("get_function_coverage", {"symbol": symbol})])


def _identical_reads():
    """Five drills into uncovered callables: five times the no-coverage notice."""
    return [_read(symbol) for symbol in ("add", "mul", "Calc", "missing", "other")]


def test_identical_answers_restart_the_conversation(agent, run):
    agent.script[:] = (
        [_assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})])]
        + _identical_reads() * 2
        + [_assistant(content="never reached")]
    )
    conversation = run()

    assert not conversation.ended
    restarts = [
        turn
        for turn in agent.turns
        if len(turn) == 3
        and turn[0]["role"] == "system"
        and "fresh conversation" in turn[2]["content"]
    ]

    assert len(restarts) == 1
    assert len(agent.turns) == 1 + 2 * llmagent._MAX_IDENTICAL_RESULTS


def test_identical_suite_calls_restart_then_end(agent, run, fake_pytest):
    submitting = _assistant(tool_calls=[("submit_suite", {})])
    agent.script[:] = [_assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})])] + [
        submitting
    ] * (2 * llmagent._MAX_IDENTICAL_SUITE_LOOPS)
    conversation = run()

    assert not conversation.ended
    assert fake_pytest == [SUITE]
    assert len(agent.turns) == 1 + 2 * llmagent._MAX_IDENTICAL_SUITE_LOOPS


def test_a_restart_serves_seen_reads_again(agent, run):
    agent.script[:] = [
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})]),
        *_identical_reads(),
        _read("add"),
        _assistant(tool_calls=[("read_suite", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert agent.turns[7][-1]["content"].endswith(NO_TESTS)
    assert agent.turns[8][-1]["content"].startswith("Your suite (2 lines")


def test_a_model_that_varies_is_never_broken(agent, run):
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": line})]) for line in (1, 11, 14, 21, 24)
    ] + [_assistant(content="done")]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert len(agent.turns) == 6


def test_records_trace_the_new_input_and_the_tool_calls(agent, run, fake_pytest, monkeypatch):
    records = []
    monkeypatch.setattr(llmagent, "write_record", records.append)
    agent.script[:] = [
        _assistant(tool_calls=[("list_modules", {})]),
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {}), ("submit_suite", {})]),
        _assistant(content="done"),
        _assistant(content="done"),
        _assistant(content="done"),
    ]
    conversation = run()

    assert conversation.ended
    assert len(records) == 5
    assert records[0].purpose == "harness"
    assert [message["role"] for message in records[0].prompt] == ["system", "user"]
    assert [call["name"] for call in records[0].tool_calls] == ["list_modules"]
    assert records[0].tool_calls[0]["result_chars"] == len(agent.turns[1][-1]["content"])
    assert "result" not in records[0].tool_calls[0]
    assert [message["role"] for message in records[1].prompt] == ["tool"]
    assert [call["name"] for call in records[1].tool_calls] == ["write_suite", "submit_suite"]
    assert records[2].tool_calls is None
    assert [message["role"] for message in records[3].prompt] == ["user"]
    assert records[3].prompt[0]["content"] == COVERED_42
    assert fake_pytest == [SUITE]


def test_only_context_calls_count_toward_the_tool_stat(agent, run, fake_pytest):
    agent.script[:] = [
        _assistant(tool_calls=[("list_modules", {})]),
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {}), ("submit_suite", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    run()

    assert _value(RuntimeVariable.LLMContextToolCalls) == 1
    assert fake_pytest == [SUITE]


def test_an_unknown_tool_gets_a_notice(agent, run):
    agent.script[:] = [
        _assistant(tool_calls=[("frobnicate", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert agent.turns[1][-1]["content"].startswith("Unknown tool 'frobnicate'")


def test_a_mis_shaped_call_answers_the_call_shape(agent, run):
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"nonsense": 1})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    answer = agent.turns[1][-1]["content"]

    assert answer.startswith("error: ReadModuleTool.__call__()")
    assert "def read_module(" in answer


def test_an_output_cut_continues_from_its_partial_text(agent, run, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "harness_stream_turns", True)
    agent.script[:] = [
        _message(content="def test_a():\n    with pytest.er", finish_reason="length"),
        _assistant(content="done"),
    ]
    conversation = _run_streamed(agent, run)

    assert conversation.ended
    second = agent.turns[1]

    assert second[-2] == {"role": "assistant", "content": "def test_a():\n    with pytest.er"}
    assert "tool_calls" not in second[-2]
    assert second[-1] == {"role": "user", "content": OUTPUT_LIMIT}


def test_a_cut_off_block_is_offered_through_the_backup(agent, run, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "harness_stream_turns", True)
    agent.script[:] = [
        _message(content="```python\ndef test_a():", finish_reason="length"),
        _assistant(tool_calls=[("use_backup", {})]),
        _assistant(content="done"),
    ]
    conversation = _run_streamed(agent, run)

    assert conversation.ended
    assert agent.turns[1][-1]["content"] == OUTPUT_LIMIT + BACKUP_KEPT
    assert agent.turns[2][-1]["content"].startswith("use_backup: the banked text is appended")
    assert conversation.suite_source == "def test_a():\n"


def test_output_limit_continuations_are_bounded(agent, run, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "harness_stream_turns", True)
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_output_limit_continuations", 1
    )
    monkeypatch.setattr(llmagent, "_MAX_EMPTY_SESSION_REFUSALS", 0)
    agent.script[:] = [
        _message(content="a", finish_reason="length"),
        _message(content="ab", finish_reason="length"),
        _message(content="abc", finish_reason="length"),
    ]
    conversation = _run_streamed(agent, run)

    assert conversation.ended
    notices = sum(
        message.get("content") == OUTPUT_LIMIT for turn in agent.turns for message in turn
    )

    assert notices == 1


def test_a_dead_stream_with_text_is_a_cut_off(agent, run, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "harness_stream_turns", True)
    agent.script[:] = [
        _message(content="def test_a():\n    ret"),
        _assistant(content="done"),
    ]
    conversation = _run_streamed(agent, run, stream_error=True)

    assert conversation.ended
    assert agent.turns[1][-2]["content"] == "def test_a():\n    ret"
    assert agent.turns[1][-1] == {"role": "user", "content": OUTPUT_LIMIT}


def test_streamed_turns_send_the_output_cap(agent, run, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "harness_stream_turns", True)
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_max_output_tokens", 8192
    )
    agent.script[:] = [_assistant(content="done")]
    conversation = _run_streamed(agent, run)

    assert conversation.ended
    assert agent.requests[0].max_tokens == 8192


def test_a_continuation_records_its_parent_call(agent, run, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "harness_stream_turns", True)
    agent.script[:] = [
        _message(content="def test_a(", finish_reason="length"),
        _assistant(tool_calls=[("budget_left", {})]),
        _assistant(content="done"),
    ]
    records = []
    monkeypatch.setattr(llmagent, "write_record", records.append)
    conversation = _run_streamed(agent, run)

    assert conversation.ended
    assert records[0].parent_call_id is None
    assert records[1].parent_call_id == records[0].call_id
    assert records[2].parent_call_id is None


def guards_for(conversation):
    """A session whose guards judge one conversation state."""
    return llmagent._HarnessSession(_request(), None, conversation, {}, stream_turns=False)


def test_the_finish_guard_seeds_an_empty_session(
    conversation,
    fake_pytest,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(config.configuration, "module_name", SUT)
    monkeypatch.setattr(config.configuration.test_case_output, "output_path", str(tmp_path))
    guards = guards_for(conversation)

    assert guards.finish_guard() == SEEDED_STARTER_42
    assert guards.finish_guard() == COVERED_42
    assert fake_pytest == [SEED_SOURCE]
    assert conversation.pytest_runs == 1


def test_the_guard_never_seeds_over_an_existing_suite(agent, run, fake_pytest):
    refusals = llmagent._MAX_EMPTY_SESSION_REFUSALS
    agent.script[:] = [_assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})])] + [
        _assistant(content="done")
    ] * (refusals + 1)
    conversation = run()

    assert conversation.ended
    assert conversation.suite_source == SUITE
    assert fake_pytest == [SUITE]
    assert agent.turns[2][-1] == {"role": "user", "content": NEVER_SUBMITTED}


def test_a_restart_rereads_and_records_its_notice(agent, run, fake_pytest, monkeypatch):
    records = []
    monkeypatch.setattr(llmagent, "write_record", records.append)
    agent.script[:] = (
        [_assistant(tool_calls=[("read_module", {"offset": line})]) for line in (1, 3, 5, 7)]
        + [
            _assistant(tool_calls=[("read_module", {"offset": line})])
            for line in (9, 11, 13, 15, 17)
        ]
        + [_assistant(tool_calls=[("read_module", {"offset": 1, "limit": 2})])]
        + [_assistant(content="done")] * 3
    )
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert fake_pytest == [SEED_SOURCE]
    assert agent.turns[9][2]["content"] == SEEDED_FRESH_42
    assert "   1 | " in agent.turns[10][-1]["content"]
    assert records[9].prompt == [{"role": "user", "content": SEEDED_FRESH_42}]


def test_a_stuck_restart_seeds_the_empty_session(agent, run, fake_pytest):
    agent.script[:] = _identical_reads() * 2 + [
        _assistant(content="done"),
        _assistant(content="done"),
        _assistant(content="done"),
    ]
    conversation = run()

    assert conversation.suite_source == SEED_SOURCE
    assert fake_pytest == [SEED_SOURCE]
    assert any(turn[-1]["content"] == SEEDED_FRESH_42 for turn in agent.turns)


def test_a_session_that_never_wrote_a_suite_is_seeded_at_its_end(agent, run, fake_pytest):
    agent.script[:] = [_assistant(tool_calls=[("read_suite", {})])] * 3
    conversation = run(max_turns=3)

    assert not conversation.ended
    assert conversation.suite_source == SEED_SOURCE
    assert fake_pytest == [SEED_SOURCE]


def _big(n_tokens, tool_calls=None, content=""):
    """An answer whose content alone is n_tokens tokens under chars/4."""
    return _assistant(content=f"{content}{'y' * (n_tokens * 4)}", tool_calls=tool_calls)


def context_window(monkeypatch, tokens, buffer=500):
    """Turns the harness context restart on with a window and a buffer."""
    monkeypatch.setattr(config.configuration.large_language_model, "harness_context_window", tokens)
    monkeypatch.setattr(config.configuration.large_language_model, "harness_context_buffer", buffer)


def test_a_filled_context_restarts_the_conversation_before_the_next_send(agent, run, monkeypatch):
    context_window(monkeypatch, 2000)
    agent.script[:] = [
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})]),
        _big(2000, tool_calls=[("read_suite", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()
    assert conversation.ended
    assert conversation.suite_source == SUITE

    restarted = agent.turns[2]
    assert restarted[2]["content"].startswith("Your conversation filled its context window")
    assert "1 test functions is intact" in restarted[2]["content"]
    assert "none of them has run yet" in restarted[2]["content"]
    assert len(restarted) == 3


def test_a_context_restart_survives_the_suite_and_the_last_run(
    agent, run, fake_pytest, monkeypatch
):
    context_window(monkeypatch, 2000)
    agent.script[:] = [
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {}), ("submit_suite", {})]),
        _big(2000, tool_calls=[("read_suite", {})]),
        _assistant(content="done"),
        _assistant(content="done"),
        _assistant(content="done"),
        _assistant(content="done"),
    ]
    conversation = run()
    assert conversation.ended
    assert conversation.suite_source == SUITE
    assert conversation.pytest_runs == 1

    notice = agent.turns[2][2]["content"]
    assert "covered 42% of the module." in notice
    assert fake_pytest == [SUITE]


def test_a_context_restart_banks_a_cut_off_write(agent, run, monkeypatch):
    context_window(monkeypatch, 2000)
    partial = f"{'y' * 8000}\n```python\ndef test_x():\n    pass"
    agent.script[:] = [
        _assistant(tool_calls=[("read_suite", {})]),
        _assistant(content=partial, tool_calls=[("read_suite", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert conversation.backup == "def test_x():\n    pass"
    assert agent.turns[2][2]["content"].endswith(
        "Your last answer was cut off mid-suite: use_backup takes it in."
    )


def test_a_clean_turn_when_filled_banks_nothing(agent, run, monkeypatch):
    context_window(monkeypatch, 2000)
    agent.script[:] = [
        _assistant(tool_calls=[("read_suite", {})]),
        _big(2000, tool_calls=[("read_suite", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert not conversation.backup
    assert "use_backup" not in agent.turns[2][2]["content"]


def test_the_endpoint_reported_prompt_size_triggers_the_restart(agent, run, monkeypatch):
    context_window(monkeypatch, 2000)
    reported = _assistant(tool_calls=[("read_suite", {})])
    reported.input_tokens = 9000
    agent.script[:] = [
        reported,
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert agent.turns[1][2]["content"].startswith("Your conversation filled its context window")


def test_a_context_restart_serves_seen_reads_again(agent, run, monkeypatch):
    context_window(monkeypatch, 2000)
    agent.script[:] = [
        _assistant(tool_calls=[("list_modules", {})]),
        _big(2000, tool_calls=[("read_suite", {})]),
        _assistant(tool_calls=[("list_modules", {})]),
        _assistant(content="done"),
        _assistant(content="done"),
        _assistant(content="done"),
    ]
    conversation = run()
    assert conversation.ended
    assert agent.turns[1][-1]["content"].startswith("# modules analysed for")

    notice = agent.turns[2][2]["content"]
    assert notice.startswith("Your conversation filled its context window")
    assert "loop of repeated tool calls" not in notice
    assert agent.turns[3][-1]["content"].startswith("# modules analysed for")


def test_no_window_never_restarts(agent, run):
    agent.script[:] = [
        _big(20000, tool_calls=[("read_suite", {})]),
        _big(20000, tool_calls=[("read_suite", {})]),
        _assistant(content="done"),
        _assistant(content="done"),
        _assistant(content="done"),
        _assistant(content="done"),
    ]
    conversation = run()

    assert conversation.ended
    assert not any(
        "context window" in str(message.get("content") or "")
        for turn in agent.turns
        for message in turn
    )
    assert len(agent.turns[1]) > len(agent.turns[0])


def test_an_append_then_submit_session_keeps_the_concatenated_suite(agent, run, fake_pytest):
    added = "def test_add_two():\n    assert 2 == 2\n"
    joined = f"{SUITE}\n{added}"
    agent.script[:] = [
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})]),
        _assistant(
            content=f"```python\n{added}```",
            tool_calls=[("write_suite", {"mode": "append"}), ("submit_suite", {})],
        ),
        _assistant(content="done"),
        _assistant(content="done"),
        _assistant(content="done"),
    ]
    conversation = run()

    assert conversation.ended
    assert conversation.suite_source == joined
    assert fake_pytest == [joined]
    assert agent.turns[1][-1]["content"] == WRITE_STORED
    assert agent.turns[2][-1]["content"].startswith(
        "pytest ran your suite: 2 test functions, 1 passed, 0 failed"
    )


def test_a_banked_backup_is_offered_by_the_empty_session_guard(conversation):
    conversation.backup = "def test_a():\n    ass"

    assert guards_for(conversation).finish_guard() == BANKED


def test_the_finish_guard_judges_the_last_run(conversation):
    guards = guards_for(conversation)
    conversation.pytest_runs = 1
    conversation.last_run = {
        "exit": 1,
        "percent": 40.0,
        "outcomes": {"test_a": "FAILED"},
        "output": "",
    }
    assert guards.finish_guard() == FAILED_1

    guards.guard_refusals = llmagent._MAX_GUARD_REFUSALS + 5
    assert guards.finish_guard() is None

    conversation.last_run = {
        "exit": 0,
        "percent": 62.0,
        "outcomes": {"test_a": "PASSED"},
        "output": "",
    }
    guards.guard_refusals = 0
    assert guards.finish_guard() == COVERED_62


def test_the_finish_guard_ends_a_dead_session(conversation):
    conversation.deadline = time.monotonic() - 1

    assert guards_for(conversation).finish_guard() is None


def test_a_second_empty_commit_gets_the_escape(agent, run):
    agent.script[:] = [
        _assistant(content="I will write the tests now.", tool_calls=[("write_suite", {})]),
        _assistant(content="still nothing", tool_calls=[("write_suite", {})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert agent.turns[1][-1]["content"] == NO_BLOCK
    assert agent.turns[2][-1]["content"] == NO_BLOCK + ESCAPE


def test_the_edit_tools_nudge_after_three_unrun_edits(agent, run):
    added = (
        "replace_test: added {0}, your suite has {1} test functions. Call submit_suite to run them."
    )
    agent.script[:] = [
        _assistant(
            content=SUITE_BLOCK,
            tool_calls=[
                (
                    "replace_test",
                    {"name": f"test_{i}", "code": f"def test_{i}():\n    pass\n"},
                )
            ],
        )
        for i in range(llmagent._UNRUN_EDIT_NUDGE)
    ] + [_assistant(content="done")]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert agent.turns[1][-1]["content"] == added.format("test_0", 1)
    assert agent.turns[2][-1]["content"] == added.format("test_1", 2)
    assert agent.turns[3][-1]["content"] == added.format("test_2", 3) + NUDGE


def test_edits_left_unrun_are_run_once_at_the_end(agent, run, fake_pytest):
    agent.script[:] = [
        _assistant(
            content=SUITE_BLOCK,
            tool_calls=[("replace_test", {"name": "test_add_zero", "code": SUITE})],
        ),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert conversation.unrun_edits == 0
    assert conversation.pytest_runs == 1
    assert fake_pytest == [SUITE]


def test_a_breaking_edit_at_the_end_keeps_the_better_coverage(agent, run, monkeypatch):
    fixed = "import no_such_module_xyz\n\n\ndef test_add_zero():\n    assert 0 == 0\n"
    n = 0

    def fake_exec_pytest(_conversation, *_):
        nonlocal n
        n += 1

        return {
            "exit": 0 if n == 1 else 2,
            "percent": 42.0 if n == 1 else 0.0,
            "outcomes": {},
            "output": "",
        }

    monkeypatch.setattr(tools_module, "_exec_pytest", fake_exec_pytest)
    agent.script[:] = [
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})]),
        _assistant(tool_calls=[("submit_suite", {})]),
        _assistant(tool_calls=[("replace_test", {"name": "test_add_zero", "code": fixed})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert n == 2
    assert conversation.pytest_runs == 1
    assert conversation.suite_source == fixed
    assert conversation.last_run["percent"] == 42.0


def test_a_run_at_the_end_of_the_session_still_gets_its_edits_run(agent, run, fake_pytest):
    fixed = "def test_add_zero():\n    assert 1 == 1\n"
    agent.script[:] = [
        _assistant(content=SUITE_BLOCK, tool_calls=[("write_suite", {})]),
        _assistant(tool_calls=[("submit_suite", {})]),
        _assistant(tool_calls=[("replace_test", {"name": "test_add_zero", "code": fixed})]),
        _assistant(content="done"),
    ]
    _deadline_past(agent)
    conversation = run()

    assert conversation.ended
    assert conversation.pytest_runs == 2
    assert conversation.suite_source == fixed
    assert fake_pytest == [SUITE, fixed]
