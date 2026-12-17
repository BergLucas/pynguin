#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the LLM harness algorithm."""

from __future__ import annotations

import collections
import datetime
import time
from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
import pynguin.ga.algorithms.llmharnessalgorithm as harness_module
import pynguin.ga.testcasechromosome as tcc
import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.llmharnessalgorithm import LLMHarnessAlgorithm
from pynguin.large_language_model.parsing.deserializer import (
    DeserializationResult,
    Disposition,
    ParseStatus,
)


class _Archive:
    """A minimal archive: each update adds one goal and keeps the solutions."""

    def __init__(self) -> None:
        self.solutions: list[MagicMock] = []
        self.covered_goals: set[object] = set()

    def update(self, chromosomes: list[MagicMock]) -> None:
        self.solutions.extend(chromosomes)
        self.covered_goals.add(f"goal{len(self.covered_goals)}")

    @property
    def uncovered_goals(self) -> list[object]:
        return [] if len(self.covered_goals) >= 3 else ["open goal"]

    def get_covering_solution(self, goal: object) -> MagicMock | None:
        return None


@pytest.fixture
def algorithm():
    """A harness algorithm with a mocked LLM and three goals."""
    with (
        patch("pynguin.large_language_model.client.require_api_key") as mock_key,
        patch("pynguin.large_language_model.llmagent.openai.OpenAI"),
    ):
        mock_key.return_value.get_secret_value.return_value = "test-api-key"
        algorithm = LLMHarnessAlgorithm()
    algorithm.model = MagicMock()
    algorithm.model.llm_test_case_handler.repair_chromosomes.return_value = None
    algorithm.model.extract_python_code_from_llm_output.side_effect = lambda text: text or ""
    # Concrete usage for the speed tool (llm_calls_timer is in nanoseconds).
    algorithm.model.llm_output_tokens = 0
    algorithm.model.llm_calls_timer = 0
    algorithm._llm_query_strategy = MagicMock()
    algorithm._logger = MagicMock()
    algorithm._archive = _Archive()
    algorithm._test_case_fitness_functions = ["g1", "g2", "g3"]
    algorithm._test_suite_coverage_functions = []
    algorithm._test_suite_fitness_functions = []
    algorithm._number_of_goals = 3
    algorithm.executor = MagicMock()
    algorithm.executor.execute_multiple.side_effect = lambda test_cases: [
        MagicMock(**{"has_test_exceptions.return_value": False, "timeout": False})
        for _ in test_cases
    ]
    algorithm.test_cluster = MagicMock()
    algorithm._test_factory = MagicMock()
    algorithm._branch_goal_pool = MagicMock()
    algorithm._chromosome_factory = MagicMock()
    algorithm._selection_function = MagicMock()
    algorithm._crossover_function = MagicMock()
    algorithm._ranking_function = MagicMock()
    algorithm._stopping_conditions = []
    algorithm._problem_cards = MagicMock()
    algorithm._iterations = 0
    return algorithm


def _result(*, status: ParseStatus = ParseStatus.OK, test_cases: int = 2) -> DeserializationResult:
    return DeserializationResult(
        test_cases=[MagicMock() for _ in range(test_cases)],
        status=status,
        counts=collections.Counter({Disposition.ADMITTED: test_cases * 3}),
    )


def _patched_deserialize(result: DeserializationResult):
    return patch.object(harness_module, "deserialize_code_to_testcases", return_value=result)


def test_search_tool_offered_only_with_config(algorithm):
    config.configuration.large_language_model.harness_search = None
    conversation = _run_conversation_probe(algorithm)
    assert "run_search" not in conversation["handlers"]
    names = [schema["function"]["name"] for schema in conversation["schemas"]]
    assert names == ["submit_tests", "budget_left"]

    config.configuration.large_language_model.harness_search = config.Algorithm.MOSA
    conversation = _run_conversation_probe(algorithm)
    assert "run_search" in conversation["handlers"]
    names = [schema["function"]["name"] for schema in conversation["schemas"]]
    assert names == ["submit_tests", "run_search", "budget_left"]


def _run_conversation_probe(algorithm) -> dict:
    """Opens the conversation with a mocked agent loop and captures its arguments."""
    captured: dict = {}

    def fake_run_harness(request, prompt, toolkit, schemas, handlers, **kwargs):
        captured.update(
            request=request,
            prompt=prompt,
            toolkit=toolkit,
            schemas=schemas,
            handlers=handlers,
            kwargs=kwargs,
        )
        return "done", True

    algorithm.model.run_harness.side_effect = fake_run_harness
    with (
        patch.object(harness_module, "get_importable_module_path", return_value="m.py"),
        patch.object(harness_module, "get_visibility_instructions", return_value=""),
        patch.object(harness_module, "get_context_tool_instructions", return_value=""),
    ):
        algorithm._run_conversation()
    return captured


def test_generate_tests_runs_conversation(algorithm):
    config.configuration.large_language_model.harness_search = None

    def fake_run_harness(_request, _prompt, _toolkit, _schemas, _handlers, **_kwargs):
        return "done", True

    algorithm.model.run_harness.side_effect = fake_run_harness
    with (
        patch.object(harness_module, "get_importable_module_path", return_value="m.py"),
        patch.object(harness_module, "get_visibility_instructions", return_value=""),
        patch.object(harness_module, "get_context_tool_instructions", return_value=""),
        patch.object(stat, "track_output_variable"),
    ):
        suite = algorithm.generate_tests()

    assert suite.size() == 0
    algorithm.model.run_harness.assert_called_once()


def test_submit_tests_executes_and_reports(algorithm):
    with (
        _patched_deserialize(_result()),
        patch.object(algorithm, "_refresh_coverage_snapshot"),
        patch.object(harness_module, "TestCaseChromosome", MagicMock(spec=tcc.TestCaseChromosome)),
    ):
        report = algorithm._tool_submit_tests({"code": "def test_0(): pass\ndef test_1(): pass"})

    assert report.startswith("Submitted 2 test functions")
    assert "cover 1 of 3 goals" in report
    assert algorithm._iterations == 1
    assert algorithm._submissions == 1
    assert len(algorithm._archive.solutions) == 2


def test_submit_tests_unparseable_runs_nothing(algorithm):
    with _patched_deserialize(_result(status=ParseStatus.UNPARSEABLE)):
        report = algorithm._tool_submit_tests({"code": "def broken(:"})

    assert "does not parse" in report
    assert algorithm._submissions == 0
    assert algorithm._iterations == 0


def test_submit_tests_without_code_or_tests(algorithm):
    assert "no Python code" in algorithm._tool_submit_tests({})
    assert "no Python code" in algorithm._tool_submit_tests({"code": "   "})
    with _patched_deserialize(_result(test_cases=0)):
        assert "no test functions" in algorithm._tool_submit_tests({"code": "x = 1"})


def test_submit_tests_reports_failures(algorithm):
    results = iter([
        MagicMock(timeout=False, **{"has_test_exceptions.return_value": False}),
        MagicMock(
            timeout=False,
            has_test_exceptions=MagicMock(return_value=True),
            exceptions={0: ValueError("boom")},
        ),
    ])
    algorithm.executor.execute_multiple.side_effect = lambda _test_cases: list(results)
    failing = MagicMock(spec=tcc.TestCaseChromosome)
    failing.get_last_execution_result.return_value = MagicMock(
        timeout=False, exceptions={0: ValueError("boom")}
    )
    failing.test_case.to_test_function.return_value.code = "def test_0():\n    explode()\n"
    chromosomes = [MagicMock(spec=tcc.TestCaseChromosome), failing]
    with (
        _patched_deserialize(_result(test_cases=2)),
        patch.object(algorithm, "_refresh_coverage_snapshot"),
        patch.object(
            harness_module,
            "TestCaseChromosome",
            MagicMock(side_effect=chromosomes),
        ),
    ):
        report = algorithm._tool_submit_tests({"code": "def test_0(): pass\ndef test_1(): pass"})

    assert "did not run cleanly" in report
    assert "ValueError" in report


def test_run_search_evolves_and_reports_gain(algorithm):
    config.configuration.large_language_model.harness_search = config.Algorithm.MOSA
    algorithm._archive.solutions = [MagicMock()]
    strategy = MagicMock()
    searches = {config.Algorithm.MOSA: MagicMock(return_value=strategy)}
    with patch.dict(harness_module._EMBEDDED_SEARCHES, searches):
        report = algorithm._tool_run_search({"generations": 3})

    assert strategy.bootstrap.call_count == 1
    assert strategy.evolve.call_count == 3
    assert "MOSA ran 3 of" in report
    assert algorithm._search is strategy

    # The same algorithm is reused; the population is not re-seeded.
    algorithm._tool_run_search({"generations": 1})
    assert strategy.bootstrap.call_count == 1
    assert strategy.evolve.call_count == 4


def test_run_search_rejects_unknown_algorithm(algorithm):
    config.configuration.large_language_model.harness_search = config.Algorithm.MOSA
    assert "unknown algorithm" in algorithm._tool_run_search({"algorithm": "SPEAKEASY"})
    assert "not available" in algorithm._tool_run_search({"algorithm": "MIO"})


def test_run_search_without_tests(algorithm):
    config.configuration.large_language_model.harness_search = config.Algorithm.MOSA
    report = algorithm._tool_run_search({})
    assert "no working test" in report


def test_run_search_clamps_generations(algorithm):
    config.configuration.large_language_model.harness_search = config.Algorithm.MOSA
    config.configuration.large_language_model.harness_search_generations = 5
    algorithm._archive.solutions = [MagicMock()]
    strategy = MagicMock()
    searches = {config.Algorithm.MOSA: MagicMock(return_value=strategy)}
    with patch.dict(harness_module._EMBEDDED_SEARCHES, searches):
        algorithm._tool_run_search({"generations": 500})

    assert strategy.evolve.call_count == 5


def test_budget_left_reports_the_budget(algorithm):
    assert "no wall-clock limit" in algorithm._tool_budget_left({})
    algorithm._deadline = time.monotonic() + 120
    out = algorithm._tool_budget_left({})
    assert "119" in out or "120" in out
    # The pace answer the model gets must carry the speed too: weak models
    # never ask for the rate on their own.
    assert "speed" in out
    algorithm._deadline = time.monotonic() - 1
    assert "used up" in algorithm._tool_budget_left({})


def test_the_speed_text_carries_the_rate(algorithm):
    assert "no completed LLM call" in algorithm._speed_text()
    algorithm.model.llm_output_tokens = 900
    algorithm.model.llm_calls_timer = int(180e9)  # 180 seconds
    speed = algorithm._speed_text()
    assert "speed 5 output tokens/s" in speed
    assert "test function" in speed


def test_session_info_states_start_and_budget(algorithm):
    assert not algorithm._session_info()
    algorithm._deadline = time.monotonic() + 600
    info = algorithm._session_info()
    assert "budget of 600 seconds" in info
    assert "budget_left()" in info
    today = datetime.datetime.now(datetime.timezone.utc).date()
    assert today.strftime("%Y-%m-%d") in info


def test_finish_guard_ends_when_goals_are_covered(algorithm):
    algorithm.resources_left = lambda: True
    assert len(algorithm._archive.covered_goals) < 3  # the fixture starts uncovered
    algorithm._archive.covered_goals = {"g1", "g2", "g3"}
    assert algorithm._archive.uncovered_goals == []
    assert algorithm._finish_guard() is None


def test_finish_guard_ends_when_the_budget_is_out(algorithm):
    algorithm.resources_left = lambda: False
    assert algorithm._finish_guard() is None


def test_finish_guard_sends_an_early_give_up_back(algorithm):
    algorithm.resources_left = lambda: True
    algorithm._submissions = 0
    message = algorithm._finish_guard()
    assert message is not None
    assert "not submitted any test" in message


def test_finish_guard_lists_the_uncovered_goals(algorithm):
    algorithm.resources_left = lambda: True
    algorithm._submissions = 1
    algorithm._coverage_summary = lambda: "After 1 round, 2/3 goals covered."
    message = algorithm._finish_guard()
    assert message is not None
    assert "1 of 3 goals are still uncovered" in message
    assert "2/3 goals covered" in message
    assert "get_coverage_overview" in message


def test_finish_guard_accepts_after_repeated_refusals(algorithm):
    # The guard refuses twice, then accepts the model's insistence to end.
    algorithm.resources_left = lambda: True
    algorithm._submissions = 1
    algorithm._coverage_summary = lambda: ""
    assert algorithm._finish_guard() is not None
    assert algorithm._finish_guard() is not None
    assert algorithm._finish_guard() is None
    # Working again re-opens the refusals.
    algorithm._submissions += 1
    algorithm._guard_refusals = 0
    assert algorithm._finish_guard() is not None


def test_search_instructions_only_mention_run_search_when_configured(algorithm):
    # The tool descriptions live in the schemas; the prose only adds the rule
    # telling the model when to use run_search, and only when it exists.
    config.configuration.large_language_model.harness_search = None
    assert "run_search" not in algorithm._search_instructions()
    config.configuration.large_language_model.harness_search = config.Algorithm.DYNAMOSA
    assert "run_search" in algorithm._search_instructions()
