# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Tests for the persistent tool-calling conversation of the LLM harness."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import pynguin.configuration as config
from pynguin.large_language_model import llmagent
from pynguin.large_language_model.llmagent import LLMAgent
from pynguin.large_language_model.prompts.harnessprompt import HarnessPrompt
from pynguin.large_language_model.request import RenderedRequest


def _assistant(content=None, tool_calls=None):
    calls = [
        SimpleNamespace(
            id=f"call_{i}",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for i, (name, args) in enumerate(tool_calls or [])
    ]
    return SimpleNamespace(content=content, tool_calls=calls)


def _request():
    return RenderedRequest(
        messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "write tests"},
        ],
        model="fake-model",
        temperature=0.0,
    )


def _prompt():
    prompt = HarnessPrompt(
        module_name="m",
        module_path="m.py",
        tool_instructions="",
        search_instructions="",
    )
    # One turn's output is uncapped: a strong model writes a whole multi-test
    # block in one answer; a runaway costs one turn either way (the request
    # timeout bounds it) and the stuck-loop breakers end the session.
    assert prompt.render_request().max_tokens is None
    return prompt


@pytest.fixture
def agent():
    """An agent whose client serves the scripted turns and snapshots every turn.

    ``agent.script`` holds the scripted assistant messages; ``agent.turns`` records
    a copy of the conversation as it was when each turn was sent.
    """
    instance = LLMAgent.__new__(LLMAgent)
    # The scripted turns answer non-streamed, like the pre-streaming client did;
    # the streaming tests flip this back.
    config.configuration.large_language_model.harness_stream_turns = False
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
    instance.script = []
    instance.turns = []
    instance.requests = []

    def _send_turn(request, messages, usage=None, *, stream=False):  # noqa: ARG001
        instance.turns.append(list(messages))
        instance.requests.append(request)
        return instance.script.pop(0)

    instance._client = MagicMock()
    instance._client.send_turn.side_effect = _send_turn
    instance._client.get_usage.return_value = {
        "input_tokens": 0,
        "output_tokens": 0,
        "calls_with_no_python_code": 0,
        "endpoint_requests": 0,
    }
    return instance


@pytest.fixture
def toolkit():
    toolkit = MagicMock()
    toolkit.schemas.return_value = [{"type": "function", "function": {"name": "read_module"}}]
    toolkit.call.return_value = "1 | def f(x): ..."
    return toolkit


@pytest.fixture
def handlers():
    return {
        "submit_suite": MagicMock(return_value="1 test runs, goals 1/3."),
    }


def _run(
    agent,
    toolkit,
    handlers,
    *,
    schemas=None,
    finish_guard=None,
    max_turns=10,
    suite_is_empty=None,
    on_truncated_output=None,
):
    return agent.run_harness(
        _request(),
        _prompt(),
        toolkit,
        schemas if schemas is not None else [],
        handlers,
        finish_guard=finish_guard,
        max_turns=max_turns,
        suite_is_empty=suite_is_empty,
        on_truncated_output=on_truncated_output,
    )


def test_conversation_serves_harness_and_context_tools(agent, toolkit, handlers):
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": 1})]),
        _assistant(tool_calls=[("submit_suite", {"code": "def test_f(): pass"})]),
        _assistant(content="Done, everything is covered."),
    ]
    _content, finished = _run(agent, toolkit, handlers)

    assert finished
    toolkit.call.assert_called_once_with("read_module", {"offset": 1})
    handlers["submit_suite"].assert_called_once_with({"code": "def test_f(): pass"})
    # The conversation is persistent: every later turn carries all earlier messages.
    roles = [message["role"] for message in agent.turns[-1]]
    assert roles == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]


def test_plain_answer_with_code_is_written_and_run(agent, toolkit, handlers):
    handlers["write_suite"] = MagicMock(return_value="Suite written, 1 test.")
    agent.script[:] = [
        _assistant(content="```python\ndef test_f(): pass\n```"),
        _assistant(content="Done."),
    ]
    _content, finished = _run(agent, toolkit, handlers)

    assert finished
    handlers["write_suite"].assert_called_once_with(
        {"code": "```python\ndef test_f(): pass\n```", "run": True}
    )


def test_plain_answer_ends_the_session_when_the_guard_accepts(agent, toolkit, handlers):
    guard = MagicMock(return_value=None)
    agent.script[:] = [_assistant(content="All goals are covered, I am done.")]
    content, finished = _run(agent, toolkit, handlers, finish_guard=guard)

    assert finished
    assert content == "All goals are covered, I am done."
    guard.assert_called_once_with("All goals are covered, I am done.")
    assert len(agent.turns) == 1


def test_guard_refusal_sends_the_model_back_to_work(agent, toolkit, handlers):
    # The guard answers while work is left; when it finally returns None, the
    # session ends. The refusal text reaches the model as a user message.
    verdicts = ["Not everything is covered yet: 2 of 3 goals are uncovered.", None]
    agent.script[:] = [
        _assistant(content="I think I am done."),
        _assistant(tool_calls=[("submit_suite", {"code": "def test_g(): pass"})]),
        _assistant(content="Now everything is covered."),
    ]
    content, finished = _run(agent, toolkit, handlers, finish_guard=lambda _text: verdicts.pop(0))

    assert finished
    assert content == "Now everything is covered."
    handlers["submit_suite"].assert_called_once()
    refusal = agent.turns[1][-1]
    assert refusal["role"] == "user"
    assert "Not everything is covered" in refusal["content"]


def test_plain_answer_without_guard_ends_immediately(agent, toolkit, handlers):
    agent.script[:] = [_assistant(content="I will write the tests now.")]
    content, finished = _run(agent, toolkit, handlers)

    assert finished
    assert content == "I will write the tests now."
    handlers["submit_suite"].assert_not_called()


def test_plain_answer_stops_even_with_more_turns_budget(agent, toolkit, handlers):
    agent.script[:] = [_assistant(content="done")]
    _content, finished = _run(agent, toolkit, handlers)

    assert finished
    assert len(agent.turns) == 1


def test_turn_bound(agent, toolkit, handlers):
    agent.script[:] = [_assistant(tool_calls=[("submit_suite", {"code": "x"})])] * 3
    _content, finished = _run(agent, toolkit, handlers, max_turns=3)

    assert not finished
    assert len(agent.turns) == 3


def test_failed_turn_ends_conversation(agent, toolkit, handlers):
    agent.script[:] = [None]
    content, finished = _run(agent, toolkit, handlers)

    assert not finished
    assert content is None
    handlers["submit_suite"].assert_not_called()


def test_identical_results_restart_the_conversation(agent, toolkit, handlers):
    # A model stuck on calls that all answer exactly alike is stuck on its own
    # history: the conversation restarts from a fresh context (the original
    # prompt plus a notice) instead of ending. A second loop then ends it.
    toolkit.call.return_value = "the same answer every time"
    agent.script[:] = [_assistant(tool_calls=[("read_module", {"offset": 9})])] * 40
    _content, finished = _run(agent, toolkit, handlers, max_turns=40)

    assert not finished
    # The restart is visible as a turn that opens with the fresh-context notice
    # right after the original prompt messages.
    restarts = [
        turn
        for turn in agent.turns
        if len(turn) == 3
        and turn[0]["role"] == "system"
        and "fresh conversation" in turn[2]["content"]
    ]
    assert restarts, [len(turn) for turn in agent.turns]
    # Both loops ran their full identical streak before acting.
    assert len(agent.turns) >= 2 * llmagent._MAX_IDENTICAL_RESULTS


def test_resent_identical_calls_end_a_stuck_conversation(agent, toolkit, handlers):
    # A model re-submitting the same code loops even though the answers differ
    # (the round counter moves): the identical *calls* trip the breaker, the
    # restart buys one more identical streak, and the session then ends.
    rounds = iter(range(1, 100))
    handlers["submit_suite"].side_effect = lambda _args: f"After {next(rounds)} rounds, 3/47."
    agent.script[:] = [
        _assistant(tool_calls=[("submit_suite", {"code": "def test_f(): pass"})])
    ] * 40
    _content, finished = _run(agent, toolkit, handlers, max_turns=40)

    assert not finished
    # Two full identical streaks: the first restarts, the second ends.
    assert handlers["submit_suite"].call_count == 2 * llmagent._MAX_IDENTICAL_RESULTS


def test_a_model_that_works_on_after_a_restart_continues(agent, toolkit, handlers):
    # The restart is a second chance, not a death sentence: a model that varies
    # its calls after the fresh context keeps the session alive to its end.
    toolkit.call.return_value = "the same answer every time"
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": line})]) for line in range(1, 6)
    ] + [
        _assistant(tool_calls=[("read_module", {"offset": 40})]),
        _assistant(content="All goals are covered, I am done."),
    ]
    _content, finished = _run(
        agent, toolkit, handlers, max_turns=20, finish_guard=lambda _text: None
    )

    assert finished
    assert toolkit.call.call_count == llmagent._MAX_IDENTICAL_RESULTS + 1


def test_varied_results_never_trigger_the_breaker(agent, toolkit, handlers):
    # Distinct calls answer distinctly: a working session is never broken, even
    # with more calls than the breaker's threshold.
    answers = iter(f"1 | line {i}" for i in range(100))
    toolkit.call.side_effect = lambda *_a, **_k: next(answers)
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": line})]) for line in range(1, 9)
    ] + [_assistant(content="done")]
    _content, finished = _run(agent, toolkit, handlers, max_turns=20)
    assert finished
    assert toolkit.call.call_count == 8


def test_compaction_retires_old_tool_results(agent, toolkit, handlers, monkeypatch):
    # Past the size bound, old tool results shrink to placeholders while the
    # newest messages and all pairing survive; the conversation keeps working.
    toolkit.call.return_value = "x" * 40000
    monkeypatch.setattr(llmagent, "_COMPACT_AFTER_CHARS", 60000)
    monkeypatch.setattr(llmagent, "_COMPACT_KEEP_RECENT", 2)
    monkeypatch.setattr(llmagent, "_COMPACT_WAVE_MESSAGES", 2)
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": line})]) for line in (1, 401, 801)
    ] + [_assistant(content="done")]
    _content, finished = _run(agent, toolkit, handlers, max_turns=10)

    assert finished
    last = agent.turns[-1]
    retired = [m for m in last if m["role"] == "tool" and "retired" in m["content"]]
    assert retired, [m["role"] + m["content"][:40] for m in last]
    # The newest tool result survived with its content.
    assert last[-1]["role"] == "tool"
    assert len(last[-1]["content"]) > 1000


def test_compaction_advances_in_waves_not_message_by_message(agent, toolkit, handlers, monkeypatch):
    # Between two waves the conversation bytes stay identical (the provider's
    # prefix cache keeps them); a wave only retires what an earlier one left.
    answers = iter(f"{i:0>6}" + "x" * 40000 for i in range(10))
    toolkit.call.side_effect = lambda *_a, **_k: next(answers)
    monkeypatch.setattr(llmagent, "_COMPACT_AFTER_CHARS", 1)
    monkeypatch.setattr(llmagent, "_COMPACT_KEEP_RECENT", 2)
    monkeypatch.setattr(llmagent, "_COMPACT_WAVE_MESSAGES", 6)
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": line})]) for line in range(1, 8)
    ] + [_assistant(content="done")]
    _content, finished = _run(agent, toolkit, handlers, max_turns=12)

    assert finished
    turns = agent.turns
    retired_counts = [
        sum(1 for m in t if m["role"] == "tool" and "retired" in m["content"]) for t in turns
    ]
    assert any(retired_counts), retired_counts
    # Within a wave the retired set is byte-stable: two consecutive turns of the
    # same wave saw the same placeholders, so some count value repeats.
    assert len(set(retired_counts)) < len(retired_counts), retired_counts
    # A retired placeholder is never rewritten by a later wave (same content).
    seen = {}
    for turn in turns:
        for i, message in enumerate(turn):
            if message["role"] == "tool" and message["content"].startswith("[result of"):
                assert seen.setdefault(i, message["content"]) == message["content"]


def test_turn_records_show_only_the_new_input(agent, toolkit, handlers, monkeypatch):
    # The opening record carries the prompt; every later record carries only what
    # the model received since its previous answer (the tool results, or the
    # guard's coverage complaint) instead of the whole conversation.
    records = []
    monkeypatch.setattr(llmagent, "write_record", records.append)
    verdicts = ["Not everything is covered yet: 1 of 3 goals are uncovered.", None]
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": 1})]),
        _assistant(content="I am done."),
        _assistant(content="OK, now I am done."),
    ]
    _content, finished = _run(agent, toolkit, handlers, finish_guard=lambda _text: verdicts.pop(0))

    assert finished
    assert len(records) == 3
    # Turn 0: the full opening prompt (system + user).
    assert [m["role"] for m in records[0].prompt] == ["system", "user"]
    # Turn 1: only the tool result the model received after its first answer.
    assert [m["role"] for m in records[1].prompt] == ["tool"]
    assert "def f(x)" in records[1].prompt[0]["content"]
    # Turn 2: only the guard's refusal, not the repeated history.
    assert [m["role"] for m in records[2].prompt] == ["user"]
    assert "Not everything is covered" in records[2].prompt[0]["content"]


def test_tool_call_log_points_at_the_result(toolkit, handlers):
    # The log carries the call and the result size; the result text itself is in
    # the next turn's record (the prompt the model received), not duplicated here.
    state = llmagent._HarnessToolState(
        schemas=list(toolkit.schemas.return_value),
        context_names={"read_module"},
        handlers=handlers,
        toolkit=toolkit,
    )
    messages: list[dict] = []
    call = {
        "id": "c1",
        "function": {"name": "read_module", "arguments": "{}"},
    }
    log = state.serve([call], messages)
    assert log[0]["name"] == "read_module"
    assert "result" not in log[0]
    assert log[0]["result_chars"] == len(toolkit.call.return_value)
    # The text is in the conversation, as the tool message.
    assert messages[-1]["content"] == toolkit.call.return_value


def test_repeated_context_call_refused_until_suite_changes(agent, toolkit, handlers):
    # The same (tool, arguments) twice answers identically: the repeat is refused
    # with a pointer back to the conversation. submit_suite changes what the
    # coverage tools answer, so it re-opens the call.
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {})]),
        _assistant(tool_calls=[("read_module", {})]),
        _assistant(tool_calls=[("submit_suite", {"code": "def test_f(): pass"})]),
        _assistant(tool_calls=[("read_module", {})]),
        _assistant(content="done"),
    ]
    _content, finished = _run(agent, toolkit, handlers)

    assert finished
    # Served, refused, (submit), served again.
    assert toolkit.call.call_count == 2
    refused = agent.turns[2][-1]["content"]
    assert "already called" in refused
    assert "submit" in refused


def test_repeated_refusals_withdraw_the_context_tools(agent, toolkit, handlers):
    # A model that keeps repeating after the refusal loses the context tools:
    # after _MAX_REPEAT_REFUSALS consecutive refusals they are gone from the
    # schemas and every further context call answers with the withdrawal notice.
    calls = [("read_module", {})]
    agent.script[:] = (
        [_assistant(tool_calls=calls)]  # served
        + [_assistant(tool_calls=calls)] * 3  # refusals; the 3rd withdraws
        + [_assistant(tool_calls=[("read_module", {"offset": 1})])]  # withdrawal notice
        + [_assistant(content="done")]
    )
    _content, finished = _run(agent, toolkit, handlers)

    assert finished
    assert toolkit.call.call_count == 1  # never served again
    assert "already called" in agent.turns[2][-1]["content"]
    assert "context tools are gone" in agent.turns[-1][-1]["content"]
    # The withdrawn tools are gone from the schemas of the later turns (with no
    # harness schemas in this test, that leaves no tools at all).
    assert "read_module" in [s["function"]["name"] for s in agent.requests[0].tools]
    assert not agent.requests[-1].tools


def test_a_new_call_resets_the_repeat_counter(agent, toolkit, handlers):
    # Alternating distinct calls never withdraws: only *consecutive* refusals count.
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": 1})]),  # served
        _assistant(tool_calls=[("read_module", {"offset": 1})]),  # refused
        _assistant(tool_calls=[("read_module", {"offset": 11})]),  # served, resets
        _assistant(tool_calls=[("read_module", {"offset": 1})]),  # refused, not withdrawn
        _assistant(content="done"),
    ]
    _content, finished = _run(agent, toolkit, handlers)
    assert finished
    assert toolkit.call.call_count == 2  # the repeats were refused, never withdrawn
    assert "read_module" in [s["function"]["name"] for s in agent.requests[-1].tools]


def test_no_default_call_budget(agent, toolkit, handlers):
    # context_tools_max_calls defaults to None: the model decides, nothing is
    # withdrawn.
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": 1})]),
        _assistant(tool_calls=[("read_module", {"offset": 11})]),
        _assistant(tool_calls=[("read_module", {"offset": 21})]),
        _assistant(content="done"),
    ]
    _content, finished = _run(agent, toolkit, handlers)

    assert finished
    assert toolkit.call.call_count == 3
    for turn in agent.requests:
        assert "read_module" in [schema["function"]["name"] for schema in turn.tools]


def test_context_tool_budget_withdraws_context_tools_only(agent, toolkit, handlers, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "context_tools_max_calls", 1)
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {})]),
        _assistant(tool_calls=[("read_module", {})]),
        _assistant(tool_calls=[("submit_suite", {"code": "def test_f(): pass"})]),
        _assistant(content="done"),
    ]
    schemas = [{"type": "function", "function": {"name": "submit_suite"}}]
    _content, finished = _run(agent, toolkit, handlers, schemas=schemas)

    assert finished
    toolkit.call.assert_called_once()
    # The second read was refused, but submit_suite (a harness tool) still worked.
    assert "exhausted" in agent.turns[2][-1]["content"]
    # The third turn was offered the harness tools only.
    third_tools = [schema["function"]["name"] for schema in agent.requests[2].tools]
    assert third_tools == ["submit_suite"]


def test_handler_exception_becomes_tool_result(agent, toolkit, handlers):
    handlers["submit_suite"].side_effect = RuntimeError("kaboom")
    agent.script[:] = [
        _assistant(tool_calls=[("submit_suite", {"code": "def test_f(): pass"})]),
        _assistant(content="done"),
    ]
    _content, finished = _run(agent, toolkit, handlers)

    assert finished
    answer = agent.turns[1][-1]
    assert answer["role"] == "tool"
    assert "kaboom" in answer["content"]


def test_unknown_tool_gets_notice(agent, toolkit, handlers):
    agent.script[:] = [
        _assistant(tool_calls=[("frobnicate", {})]),
        _assistant(content="done"),
    ]
    _content, finished = _run(agent, toolkit, handlers)

    assert finished
    assert "Unknown tool" in agent.turns[1][-1]["content"]


def test_write_first_guard_refuses_reads_while_suite_is_empty(agent, toolkit, handlers):
    # Four served reads with a suite that holds no test: the fifth read is
    # refused with the write-first notice instead of served.
    answers = iter(f"   {line} | line {line}" for line in (1, 151, 301, 451, 601))
    toolkit.call.side_effect = lambda *_a, **_k: next(answers)
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": line})])
        for line in (1, 151, 301, 451, 601)
    ] + [_assistant(content="done")]
    _content, finished = _run(agent, toolkit, handlers, max_turns=10, suite_is_empty=lambda: True)

    assert finished
    # Four reads were served; the fifth was refused by the guard, not the toolkit.
    assert toolkit.call.call_count == llmagent._WRITE_FIRST_AFTER_CALLS
    refusal = agent.turns[-1][-1]
    assert refusal["role"] == "tool"
    assert "Write one now" in refusal["content"]


def test_write_first_guard_lifted_once_the_suite_has_a_test(agent, toolkit, handlers):
    # Submitting (here: the suite stops being empty) lifts the guard: reads work
    # again from the next turn on.
    state = {"empty": True}
    handlers["submit_suite"] = MagicMock(
        side_effect=lambda _a: state.update(empty=False) or "1 test runs, goals 1/3."
    )
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": line})]) for line in (1, 151, 301, 451)
    ] + [
        _assistant(tool_calls=[("submit_suite", {"code": "def test_f(): pass"})]),
        _assistant(tool_calls=[("read_module", {"offset": 601})]),
        _assistant(content="done"),
    ]
    _content, finished = _run(
        agent, toolkit, handlers, max_turns=10, suite_is_empty=lambda: state["empty"]
    )

    assert finished
    # The read after the submission was served: 5 context calls.
    assert toolkit.call.call_count == 5


def test_write_first_guard_never_applies_without_probe(agent, toolkit, handlers):
    # Without a suite probe (suite_is_empty=None), reads are never refused for
    # not having written: every other guard behavior is unchanged.
    answers = iter(f"   {line} | line {line}" for line in (1, 151, 301, 451, 601, 751))
    toolkit.call.side_effect = lambda *_a, **_k: next(answers)
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": line})])
        for line in (1, 151, 301, 451, 601, 751)
    ] + [_assistant(content="done")]
    _content, finished = _run(agent, toolkit, handlers, max_turns=10)

    assert finished
    assert toolkit.call.call_count == 6


def test_write_first_guard_counts_probes_and_refuses_them(agent, toolkit, handlers):
    # Probing is exploring: run_python spends the write-first budget like a read
    # (measured on the cluster: a session with 58 probes and 0 tests), and once
    # the budget is spent on an empty suite, further probes are refused too.
    handlers["run_python"] = MagicMock(return_value="probe says ok")
    agent.script[:] = [
        _assistant(tool_calls=[("run_python", {"code": f"f({i})"})]) for i in range(5)
    ] + [_assistant(content="done")]
    _content, finished = _run(agent, toolkit, handlers, max_turns=10, suite_is_empty=lambda: True)

    assert finished
    # Four probes were served; the fifth was refused by the guard.
    assert handlers["run_python"].call_count == llmagent._WRITE_FIRST_AFTER_CALLS
    refusal = agent.turns[-1][-1]
    assert refusal["role"] == "tool"
    assert "Write one now" in refusal["content"]


def test_write_first_guard_lets_probes_after_a_test(agent, toolkit, handlers):
    # Debugging stays allowed: once the suite holds a test, probes answer even
    # after the budget was spent while it was empty.
    state = {"empty": True}
    handlers["run_python"] = MagicMock(return_value="probe says ok")
    handlers["submit_suite"] = MagicMock(
        side_effect=lambda _a: state.update(empty=False) or "1 test runs, goals 1/3."
    )
    agent.script[:] = [
        _assistant(tool_calls=[("run_python", {"code": f"f({i})"})]) for i in range(4)
    ] + [
        _assistant(tool_calls=[("submit_suite", {"code": "def test_f(): pass"})]),
        _assistant(tool_calls=[("run_python", {"code": "f(99)"})]),
        _assistant(content="done"),
    ]
    _content, finished = _run(
        agent, toolkit, handlers, max_turns=10, suite_is_empty=lambda: state["empty"]
    )

    assert finished
    # The probe after the submission was served: 5 probes.
    assert handlers["run_python"].call_count == 5


def test_compaction_lets_a_retired_result_be_fetched_again(agent, toolkit, handlers, monkeypatch):
    # A retired read is no longer a "seen" call: re-calling it is served (the
    # placeholder tells the model to do exactly that), not refused as a repeat.
    toolkit.call.return_value = "x" * 40000
    monkeypatch.setattr(llmagent, "_COMPACT_AFTER_CHARS", 60000)
    monkeypatch.setattr(llmagent, "_COMPACT_KEEP_RECENT", 2)
    monkeypatch.setattr(llmagent, "_COMPACT_WAVE_MESSAGES", 2)
    agent.script[:] = [
        _assistant(tool_calls=[("read_module", {"offset": 1})]),
        _assistant(tool_calls=[("read_module", {"offset": 401})]),
        _assistant(tool_calls=[("read_module", {"offset": 1})]),
        _assistant(content="done"),
    ]
    _content, finished = _run(agent, toolkit, handlers, max_turns=10)

    assert finished
    # All three reads reached the toolkit: the re-fetch was not refused.
    assert toolkit.call.call_count == 3
    assert len(agent.turns[-1][-1]["content"]) > 1000


def _message(content=None, tool_calls=None, finish_reason=None):
    message = _assistant(content=content, tool_calls=tool_calls)
    message.finish_reason = finish_reason
    return message


def test_an_output_cut_turn_continues_from_its_partial_text(agent, toolkit, handlers, monkeypatch):
    # With streaming on, a turn that ended at the output cap keeps its partial
    # text in the conversation (no tool calls) and gets the continuation notice;
    # the next turn continues from it.
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_stream_turns", True
    )
    agent.script = [
        _message(content="def test_a():\n    with pytest.er", finish_reason="length"),
        _assistant(content="rors(): pass\n```", tool_calls=[("submit_suite", {})]),
        _assistant(content="done"),
    ]
    sent = []

    def _send_turn(request, messages, usage=None, *, stream=False):  # noqa: ARG001
        sent.append(stream)
        agent.turns.append(list(messages))
        if usage is not None and agent.script:
            usage.finish_reason = getattr(agent.script[0], "finish_reason", None)
        return agent.script.pop(0)

    agent._client.send_turn.side_effect = _send_turn
    agent.turns = []
    handlers["submit_suite"] = MagicMock(return_value="1 test runs.")
    _content, ended = _run(agent, toolkit, handlers, finish_guard=lambda _t: None)
    assert ended
    assert all(sent)  # every turn streamed
    # the continuation turn saw the partial answer + the notice, and no tool call
    second = agent.turns[1]
    assert second[-2]["role"] == "assistant"
    assert "pytest.er" in second[-2]["content"]
    assert "tool_calls" not in second[-2]
    assert second[-1]["role"] == "user"
    assert "output token limit" in second[-1]["content"]


def test_output_limit_continuations_are_bounded(agent, toolkit, handlers, monkeypatch):
    # A model that keeps hitting the cap is not continued forever: after the
    # bound, the cut-off answer goes through the finish guard (opencode's rule).
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_stream_turns", True
    )
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_output_limit_continuations", 1
    )
    agent.script = [
        _message(content="a", finish_reason="length"),
        _message(content="ab", finish_reason="length"),
        _message(content="abc", finish_reason="length"),
    ]
    guard_results = iter([None])
    verdicts = []

    def guard(text):
        verdicts.append(text)
        return next(guard_results)

    def _send_turn(request, messages, usage=None, *, stream=False):  # noqa: ARG001
        nxt = agent.script[0]
        if usage is not None:
            usage.finish_reason = nxt.finish_reason
        return agent.script.pop(0)

    agent._client.send_turn.side_effect = _send_turn
    _content, ended = _run(agent, toolkit, handlers, finish_guard=guard, max_turns=10)
    # one continuation allowed: the SECOND cut-off ("ab") goes through the
    # guard, which accepts it as the answer.
    assert ended
    assert verdicts == ["ab"]


def test_streamed_turns_send_the_output_cap(agent, toolkit, handlers, monkeypatch):
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_stream_turns", True
    )
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_max_output_tokens", 8192
    )
    agent.script = [_assistant(content="done")]
    agent.requests = []
    _run(agent, toolkit, handlers, finish_guard=lambda _t: None)
    assert agent.requests[0].max_tokens == 8192


def test_a_cut_off_block_is_offered_through_the_backup(agent, toolkit, handlers, monkeypatch):
    # When the algorithm banks the cut-off text, the notice points at use_backup.
    monkeypatch.setattr(config.configuration.large_language_model, "harness_stream_turns", True)
    agent.script = [
        _message(content="```python\ndef test_a():\n    ass", finish_reason="length"),
        _assistant(content="done"),
    ]
    banked = []

    def on_truncated(text):
        banked.append(text)
        return True

    def _send_turn(request, messages, usage=None, *, stream=False):  # noqa: ARG001
        agent.turns.append(list(messages))
        message = agent.script[0]
        if usage is not None:
            usage.finish_reason = getattr(message, "finish_reason", None)
        return agent.script.pop(0)

    agent._client.send_turn.side_effect = _send_turn
    _content, ended = _run(
        agent,
        toolkit,
        handlers,
        finish_guard=lambda _t: None,
        on_truncated_output=on_truncated,
    )
    assert ended
    assert banked == ["```python\ndef test_a():\n    ass"]
    assert "use_backup" in agent.turns[1][-1]["content"]


def test_a_dead_stream_with_text_is_treated_as_a_cut_off(agent, toolkit, handlers, monkeypatch):
    # A stream that died mid answer (an error, no finish reason) keeps its
    # partial text and gets the same continuation as a cap cut-off.
    monkeypatch.setattr(config.configuration.large_language_model, "harness_stream_turns", True)
    agent.script = [
        _message(content="def test_a():\n    ret"),
        _assistant(content="done"),
    ]

    calls = []

    def _send_turn(request, messages, usage=None, *, stream=False):  # noqa: ARG001
        agent.turns.append(list(messages))
        calls.append(1)
        message = agent.script.pop(0)
        if usage is not None and len(calls) == 1:
            usage.error = "APITimeoutError('stream died')"
        return message

    agent._client.send_turn.side_effect = _send_turn
    _content, ended = _run(agent, toolkit, handlers, finish_guard=lambda _t: None)
    assert ended
    assert agent.turns[1][-2]["content"] == "def test_a():\n    ret"
    assert "output token limit" in agent.turns[1][-1]["content"]


def test_a_continuation_records_its_parent_call(agent, toolkit, handlers, monkeypatch):
    # The trace links a continuation to the cut-off call it continues.
    monkeypatch.setattr(config.configuration.large_language_model, "harness_stream_turns", True)
    agent.script = [
        _message(content="def test_a(", finish_reason="length"),
        _assistant(tool_calls=[("budget_left", {})]),
        _assistant(content="done"),
    ]

    def _send_turn(request, messages, usage=None, *, stream=False):  # noqa: ARG001
        message = agent.script[0]
        if usage is not None:
            usage.finish_reason = getattr(message, "finish_reason", None)
        return agent.script.pop(0)

    agent._client.send_turn.side_effect = _send_turn
    records = []
    monkeypatch.setattr(
        "pynguin.large_language_model.llmagent.write_record", records.append
    )
    _content, ended = _run(agent, toolkit, handlers, finish_guard=lambda _t: None)
    assert ended
    assert records[0].parent_call_id is None
    assert records[1].parent_call_id == records[0].call_id
    assert records[2].parent_call_id is None
