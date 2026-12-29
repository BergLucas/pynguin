#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the LLM harness algorithm."""

from __future__ import annotations

import datetime
from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
import pynguin.ga.algorithms.llmharnessalgorithm as harness_module
import pynguin.generator as generator_module
import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.llmharnessalgorithm import LLMHarnessAlgorithm, search_deadline
from pynguin.ga.stoppingcondition import (
    MaxIterationsStoppingCondition,
    MaxSearchTimeStoppingCondition,
)
from pynguin.large_language_model.tools import Conversation
from pynguin.utils.statistics.runtimevariable import RuntimeVariable


class _FrozenDate(datetime.datetime):
    @classmethod
    def now(cls, tz=None):  # noqa: ARG003
        return cls(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)


def _conversation(source: str, percent: float) -> Conversation:
    conversation = Conversation()
    conversation.suite_source = source
    conversation.last_run = {"percent": percent}

    return conversation


@pytest.fixture
def algorithm():
    """A harness algorithm with a mocked LLM and no search wiring exercised."""
    with (
        patch("pynguin.large_language_model.client.require_api_key") as mock_key,
        patch("pynguin.large_language_model.llmagent.openai.OpenAI"),
    ):
        mock_key.return_value.get_secret_value.return_value = "test-api-key"
        algorithm = LLMHarnessAlgorithm()

    algorithm.model = MagicMock()
    algorithm.model.generate_tests_with_tools.return_value = _conversation(
        "def test_a():\n    assert 0 == 0\n", 42.0
    )
    algorithm._logger = MagicMock()
    algorithm._search_observers = []
    algorithm._stopping_conditions = []
    algorithm._test_suite_fitness_functions = []
    algorithm._test_suite_coverage_functions = []
    algorithm._archive = MagicMock()
    algorithm.test_cluster = MagicMock()

    return algorithm


def test_search_deadline_without_a_time_condition_is_none():
    assert search_deadline([]) is None
    assert search_deadline([MaxIterationsStoppingCondition(10)]) is None


def test_search_deadline_reads_the_remaining_search_time(monkeypatch):
    condition = MaxSearchTimeStoppingCondition(120)
    condition.reset()
    monkeypatch.setattr(harness_module.time, "monotonic", lambda: 1000.0)

    assert search_deadline([condition]) == 1120.0


def test_generate_tests_sets_the_deadline_and_runs_the_conversation(algorithm, monkeypatch):
    monkeypatch.setattr(harness_module, "search_deadline", lambda _: 1234.5)

    with patch.object(stat, "track_output_variable") as tracked:
        suite = algorithm.generate_tests()

    algorithm.model.set_search_deadline.assert_called_once_with(1234.5)
    algorithm.model.generate_tests_with_tools.assert_called_once()
    algorithm.model.cancel_all.assert_called_once()
    assert suite.size() == 0

    tracked.assert_any_call(RuntimeVariable.LLMOnlyIterations, 0)


def test_generate_tests_cancels_when_the_conversation_raises(algorithm):
    algorithm.model.generate_tests_with_tools.side_effect = RuntimeError("boom")

    with pytest.raises(RuntimeError):
        algorithm.generate_tests()

    algorithm.model.cancel_all.assert_called_once()


def test_generate_tests_starts_the_search_callbacks(algorithm):
    with (
        patch.object(algorithm, "before_search_start") as started,
        patch.object(algorithm, "before_first_search_iteration") as first,
        patch.object(algorithm, "after_search_finish") as finished,
    ):
        algorithm.generate_tests()

    started.assert_called_once()
    first.assert_called_once()
    finished.assert_called_once()


def test_run_conversation_builds_the_prompt_from_the_configuration(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration, "module_name", "some.module")
    monkeypatch.setattr(harness_module, "get_importable_module_path", lambda: "some/module.py")
    monkeypatch.setattr(
        harness_module, "get_visibility_instructions", lambda: "only public members"
    )
    monkeypatch.setattr(harness_module.time, "monotonic", lambda: 700.0)

    algorithm._run_conversation(1000.0)

    request, prompt, cluster = algorithm.model.generate_tests_with_tools.call_args.args
    roles = [message["role"] for message in request.messages]
    user = request.messages[-1]["content"]

    assert roles == ["system", "user"]
    assert "some.module" in user
    assert "some/module.py" in user
    assert "only public members" in user
    assert "budget of 300 seconds" in user
    assert cluster is algorithm.test_cluster
    assert prompt._resource_name == "harness"
    assert harness_module._SEARCH_INSTRUCTIONS in request.messages[0]["content"]


def test_run_conversation_sends_the_configured_turn_bound(algorithm):
    config.configuration.large_language_model.harness_max_turns = 17

    algorithm._run_conversation(None)

    kwargs = algorithm.model.generate_tests_with_tools.call_args.kwargs

    assert kwargs == {"max_turns": 17}


def test_run_conversation_exports_the_conversation_state(algorithm):
    conversation = _conversation("def test_a():\n    assert 0 == 0\n", 63.0)
    algorithm.model.generate_tests_with_tools.return_value = conversation

    algorithm._run_conversation(None)

    assert algorithm.raw_export_source == conversation.suite_source
    assert algorithm.last_run == {"percent": 63.0}


def test_session_info_is_empty_without_a_deadline(algorithm):
    assert not algorithm._session_info(None)


def test_session_info_states_the_budget(algorithm, monkeypatch):
    monkeypatch.setattr(harness_module.datetime, "datetime", _FrozenDate)
    monkeypatch.setattr(harness_module.time, "monotonic", lambda: 700.0)

    assert algorithm._session_info(1000.0) == (
        "This session started at 2026-01-02 03:04:05 UTC with a wall-clock budget"
        " of 300 seconds: the search ends at the deadline whether or not you are"
        " done, and everything you have not submitted by then is lost. Call"
        " `budget_left()` to see the seconds remaining, and submit your tests as"
        " you go instead of saving them for the end."
    )


def test_finalize_generation_wraps_the_empty_archive(algorithm):
    suite = algorithm._finalize_generation()

    assert suite.size() == 0


@pytest.fixture
def harness_export(tmp_path, monkeypatch):
    """A harness run exporting into a tmp folder, as the target file path."""
    monkeypatch.setattr(config.configuration, "module_name", "pkg.sample")
    monkeypatch.setattr(config.configuration.test_case_output, "output_path", str(tmp_path / "out"))

    return tmp_path / "out" / "test_sample.py"


def test_finalize_pytest_harness_writes_measures_and_scores(harness_export):
    source = "def test_a():\n    assert 0 == 0\n\ndef test_b(): ...\n"

    with (
        patch.object(stat, "track_output_variable") as tracked,
        patch.object(stat, "write_statistics", return_value=True),
        patch.object(generator_module, "_collect_miscellaneous_statistics"),
    ):
        code = generator_module._finalize_pytest_harness(source, 63.0, MagicMock())

    assert code == generator_module.ReturnCode.OK
    assert harness_export.read_text() == source

    tracked.assert_any_call(RuntimeVariable.Coverage, 63.0)
    tracked.assert_any_call(RuntimeVariable.Size, 2)
    tracked.assert_any_call(RuntimeVariable.FinalSize, 2)


def test_finalize_pytest_harness_without_tests_scores_no_tests(harness_export):
    with (
        patch.object(stat, "track_output_variable"),
        patch.object(stat, "write_statistics", return_value=True),
        patch.object(generator_module, "_collect_miscellaneous_statistics"),
    ):
        code = generator_module._finalize_pytest_harness("", 0.0, MagicMock())

    assert code == generator_module.ReturnCode.NO_TESTS_GENERATED
    assert not harness_export.read_text()


def test_finalize_generation_result_takes_the_raw_export():
    algorithm = MagicMock()
    algorithm.raw_export_source = "def test_a(): ...\n"
    algorithm.last_run = {"percent": 63.0}

    with patch.object(
        generator_module,
        "_finalize_pytest_harness",
        return_value=generator_module.ReturnCode.OK,
    ) as finalize:
        code = generator_module.finalize_generation_result(
            algorithm, MagicMock(), MagicMock(), MagicMock(), MagicMock(), []
        )

    assert code == generator_module.ReturnCode.OK

    finalize.assert_called_once()
