#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the LLM harness algorithm."""

from __future__ import annotations

import ast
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


def _result(
    *,
    status: ParseStatus = ParseStatus.OK,
    test_cases: int = 2,
    test_names: list[str] | None = None,
    statement_drops: dict[str, list[str]] | None = None,
) -> DeserializationResult:
    return DeserializationResult(
        test_cases=[MagicMock() for _ in range(test_cases)],
        status=status,
        counts=collections.Counter({Disposition.ADMITTED: test_cases * 3}),
        test_names=test_names if test_names is not None else [
            f"test_{i}" for i in range(test_cases)
        ],
        statement_drops=statement_drops or {},
    )


def _patched_deserialize(result: DeserializationResult):
    return patch.object(harness_module, "deserialize_code_to_testcases", return_value=result)


def test_search_tool_offered_only_with_config(algorithm):
    config.configuration.large_language_model.harness_search = None
    conversation = _run_conversation_probe(algorithm)
    assert "run_search" not in conversation["handlers"]
    names = [schema["function"]["name"] for schema in conversation["schemas"]]
    assert names == [
        "submit_suite",
        "write_suite",
        "use_backup",
        "read_suite",
        "replace_test",
        "edit",
        "run_python",
        "budget_left",
    ]

    config.configuration.large_language_model.harness_search = config.Algorithm.MOSA
    conversation = _run_conversation_probe(algorithm)
    assert "run_search" in conversation["handlers"]
    names = [schema["function"]["name"] for schema in conversation["schemas"]]
    assert names == [
        "submit_suite",
        "run_search",
        "write_suite",
        "use_backup",
        "read_suite",
        "replace_test",
        "edit",
        "run_python",
        "budget_left",
    ]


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


def test_submit_suite_executes_and_reports(algorithm):
    with (
        _patched_deserialize(_result()),
        patch.object(algorithm, "_refresh_coverage_snapshot"),
        patch.object(harness_module, "TestCaseChromosome", MagicMock(spec=tcc.TestCaseChromosome)),
    ):
        code = "def test_0(): pass\ndef test_1(): pass"
        report = algorithm._tool_write_suite({"code": code, "run": True})

    assert report.startswith("Ran 2 test functions from your suite")
    assert "cover 1 of 3 goals" in report
    assert algorithm._iterations == 1
    assert algorithm._submissions == 1
    assert len(algorithm._archive.solutions) == 2


def test_submit_suite_unparseable_runs_nothing(algorithm):
    with _patched_deserialize(_result(status=ParseStatus.UNPARSEABLE)):
        code = "def broken(:"
        report = algorithm._tool_write_suite({"code": code, "run": True})

    assert "does not parse" in report
    assert algorithm._submissions == 0
    assert algorithm._iterations == 0


def test_submit_suite_without_tests(algorithm):
    assert "suite is empty" in algorithm._tool_submit_suite({})
    with _patched_deserialize(_result(test_cases=0)):
        algorithm._suite_source = "x = 1"
        assert "no test functions" in algorithm._tool_submit_suite({})
    with _patched_deserialize(_result(test_cases=0)):
        assert "nothing to commit" in algorithm._tool_write_suite({"code": "   "})


def test_submit_suite_reports_failures(algorithm):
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
        code = "def test_0(): pass\ndef test_1(): pass"
        report = algorithm._tool_write_suite({"code": code, "run": True})

    assert "did not run cleanly" in report
    assert "ValueError" in report


def _archive_solution(name: str = "test_a") -> MagicMock:
    """An archive chromosome that renders back to editable source."""
    solution = MagicMock()
    solution.test_case.external_imports = []
    solution.test_case.to_test_function.return_value.code = f"def {name}():\n    pass\n"
    return solution


def test_run_search_evolves_and_reports_gain(algorithm):
    config.configuration.large_language_model.harness_search = config.Algorithm.MOSA
    algorithm._archive.solutions = [_archive_solution()]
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
    algorithm._archive.solutions = [_archive_solution()]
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


def test_finish_guard_sends_announcements_back_without_counting_them(algorithm):
    # "I'll start by writing tests..." is not a finish attempt: it is refused
    # without consuming the refusal budget, and points at replace_test/submit_suite.
    algorithm.resources_left = lambda: True
    algorithm._submissions = 0
    for _ in range(harness_module._MAX_ANNOUNCEMENT_REFUSALS):
        message = algorithm._finish_guard("I'll now write a comprehensive test suite.")
        assert message is not None
        assert "replace_test" in message
        assert algorithm._guard_refusals == 0
    # An announcement repeated past the bound counts as an end attempt again.
    message = algorithm._finish_guard("I'll now write the tests.")
    assert algorithm._guard_refusals == 1


def test_finish_guard_points_at_unrun_suite_edits(algorithm):
    # Suite functions that were written but never run: the guard says so.
    algorithm.resources_left = lambda: True
    algorithm._submissions = 0
    algorithm._suite_source = "def test_a():\n    pass\n"
    message = algorithm._finish_guard("I'll write some tests now.")
    assert message is not None
    assert "1 test functions that were never run" in message
    assert "submit_suite" in message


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


def test_finish_guard_refuses_a_zero_submission_end_longer(algorithm):
    # A session with measured work gets 2 refusals; a session that measured
    # nothing keeps getting sent back to its first submit: an empty suite with
    # budget left is not evidence the job is done.
    algorithm.resources_left = lambda: True
    algorithm._submissions = 0
    for _ in range(harness_module._MAX_EMPTY_SESSION_REFUSALS):
        message = algorithm._finish_guard("I cannot write tests for this module.")
        assert message is not None
        assert "not submitted any test" in message
    assert algorithm._finish_guard("I cannot write tests for this module.") is None


def test_edit_tools_nudge_after_unrun_edits(algorithm):
    algorithm._suite_source = ""
    for i in range(harness_module._UNRUN_EDIT_NUDGE - 1):
        report = algorithm._tool_replace_test({
            "name": f"test_{i}",
            "code": f"def test_{i}():\n    pass\n",
        })
        assert "Next concrete step" not in report
    last = harness_module._UNRUN_EDIT_NUDGE - 1
    report = algorithm._tool_replace_test({
        "name": f"test_{last}",
        "code": f"def test_{last}():\n    pass\n",
    })
    assert "Next concrete step: call submit_suite now" in report
    # A measured run resets the count: the next edit answers plainly again.
    algorithm._unrun_edits = 0
    report = algorithm._tool_edit({
        "edits": [{"find": "def test_0():", "replace": "def test_0v2():"}]
    })
    assert "applied 1 edit" in report
    assert "Next concrete step" not in report


def test_final_safety_run_executes_unrun_edits(algorithm):
    algorithm._suite_source = "def test_a():\n    pass\n"
    algorithm._unrun_edits = 2
    captured: dict = {}

    def fake_deserialize(code, **_kwargs):
        captured["code"] = code
        return _result(test_cases=1)

    with (
        patch.object(harness_module, "deserialize_code_to_testcases", side_effect=fake_deserialize),
        patch.object(algorithm, "_refresh_coverage_snapshot"),
        patch.object(harness_module, "TestCaseChromosome", MagicMock(spec=tcc.TestCaseChromosome)),
    ):
        algorithm._final_safety_run()
    assert "def test_a" in captured["code"]
    assert algorithm._submissions == 1
    assert algorithm._unrun_edits == 0

    # Nothing pending: no extra run.
    algorithm._unrun_edits = 0
    captured.clear()
    algorithm._final_safety_run()
    assert "code" not in captured


def test_inline_preamble_moves_definitions_into_tests():
    source = (
        "import numpy as np\n"
        "CONST = 3\n\n"
        "class FakeMech:\n    def call(self): return np.zeros(CONST)\n\n"
        "def helper(x):\n    return x * 2\n\n\n"
        'def test_a():\n    """Doc."""\n    assert helper(2) == 4\n\n\n'
        "def test_b():\n    assert FakeMech().call().shape == (3,)\n"
    )
    inlined = harness_module._inline_module_preamble(source)
    # Each test carries the preamble after its docstring (copied, not moved: the
    # module level keeps its definitions, which the deserializer ignores);
    # imports stay outside, the deserializer hoists them itself.
    for name in ("class FakeMech", "def helper", "CONST = 3"):
        assert inlined.count(name) == 3
    assert inlined.count("import numpy as np") == 1
    assert '"Doc."' in inlined or '"""Doc."""' in inlined
    # The inlined source still parses and the tests reference the helpers.
    tree = ast.parse(inlined)
    tests = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    assert len(tests) == 2
    assert all(len(t.body) > 2 for t in tests)


def test_inline_preamble_strips_decorators_from_the_copy():
    source = (
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def data():\n    return [1]\n\n\n"
        "def test_a():\n    assert data() == [1]\n"
    )
    inlined = harness_module._inline_module_preamble(source)
    # The inlined copy is a plain function (a FixtureFunction object bound to
    # its name would not be callable); the module-level original keeps it.
    assert inlined.count("@pytest.fixture") == 1
    assert "def data():" in inlined


def test_inline_preamble_noop_without_preamble():
    source = "import numpy as np\n\n\ndef test_a():\n    assert np\n"
    assert harness_module._inline_module_preamble(source) == source
    broken = "def test_a(:\n"
    assert harness_module._inline_module_preamble(broken) == broken


def test_submit_suite_inlines_the_preamble(algorithm):
    captured: dict = {}

    def fake_deserialize(code, **_kwargs):
        captured["code"] = code
        return _result()

    with (
        patch.object(harness_module, "deserialize_code_to_testcases", side_effect=fake_deserialize),
        patch.object(algorithm, "_refresh_coverage_snapshot"),
        patch.object(harness_module, "TestCaseChromosome", MagicMock(spec=tcc.TestCaseChromosome)),
    ):
        algorithm._tool_write_suite({
            "code": "class Fake:\n    x = 1\n\n\ndef test_a():\n    assert Fake.x == 1\n",
            "run": True,
        })
    assert captured["code"].count("class Fake") == 2  # module level + inlined into the test
    assert "def test_a" in captured["code"]


def test_empty_tests_note_only_when_tests_are_missing():
    source = "def test_a():\n    pass\n"
    assert not harness_module._empty_tests_note(source, kept=1)
    assert not harness_module._empty_tests_note(source, kept=2)
    assert not harness_module._empty_tests_note("def test_a(:\n", kept=0)


def test_empty_tests_note_names_the_decorated_test():
    source = (
        "import pytest\n\n\n"
        "@pytest.mark.parametrize('x', [1, 2])\n"
        "def test_p(x):\n    assert x\n\n\n"
        "def test_ok():\n    assert 1\n"
    )
    note = harness_module._empty_tests_note(source, kept=1)
    assert "1 of your 2 test functions deserialised to nothing" in note
    assert "test_p" in note
    assert "parametrize" in note


def test_submit_suite_warns_about_gutted_tests(algorithm):
    code = (
        "import pytest\n\n\n"
        "@pytest.mark.parametrize('x', [1])\n"
        "def test_p(x):\n    assert x\n\n\n"
        "def test_a():\n    pass\n\n\ndef test_b():\n    pass\n"
    )
    with (
        _patched_deserialize(_result(test_cases=2)),
        patch.object(algorithm, "_refresh_coverage_snapshot"),
        patch.object(harness_module, "TestCaseChromosome", MagicMock(spec=tcc.TestCaseChromosome)),
    ):
        report = algorithm._tool_write_suite({"code": code, "run": True})
    assert "deserialised to nothing" in report
    assert "test_p" in report


def test_submit_suite_reports_dropped_statements(algorithm):
    with (
        _patched_deserialize(
            _result(statement_drops={"test_0": ["dropped: q = missing() (unknown: missing)"]})
        ),
        patch.object(algorithm, "_refresh_coverage_snapshot"),
        patch.object(harness_module, "TestCaseChromosome", MagicMock(spec=tcc.TestCaseChromosome)),
    ):
        report = algorithm._tool_write_suite({"code": "def test_0(): pass", "run": True})
    assert "test_0: dropped: q = missing()" in report
    # The shape rules ride along so the model can rewrite what went.
    assert "name = " in report


def test_submit_suite_silent_without_drops(algorithm):
    with (
        _patched_deserialize(_result()),
        patch.object(algorithm, "_refresh_coverage_snapshot"),
        patch.object(harness_module, "TestCaseChromosome", MagicMock(spec=tcc.TestCaseChromosome)),
    ):
        report = algorithm._tool_write_suite({"code": "def test_0(): pass", "run": True})
    assert "dropped" not in report


def _submitted_chromosome(*, covered: bool, exception: bool = False) -> MagicMock:
    """A submission chromosome with a clean execution result and given coverage."""
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    chromosome.get_last_execution_result.return_value = MagicMock(
        timeout=False, **{"has_test_exceptions.return_value": exception}
    )
    chromosome.get_is_covered.return_value = covered
    return chromosome


def test_per_test_report_classes_each_test(algorithm):
    covered = _submitted_chromosome(covered=True)
    dead = _submitted_chromosome(covered=False)
    raised = _submitted_chromosome(covered=False, exception=True)
    report = algorithm._per_test_report(
        [covered, dead, raised],
        ["test_a", "test_b", "test_c"],
        goals_before=set(),
        failures={id(raised)},
    )
    assert "- test_a covers 3 new goals." in report
    assert "- test_b ran cleanly but covered no goal." in report
    assert "- test_c did not run cleanly" in report
    # Some test covered goals: the soft note, not the wrong-module one.
    assert "covered no goal; they" in report
    assert "read_module" not in report


def test_per_test_report_goals_before_makes_repeat_redundant(algorithm):
    covered = _submitted_chromosome(covered=True)
    report = algorithm._per_test_report(
        [covered],
        ["test_a"],
        goals_before=set(algorithm._test_case_fitness_functions),
        failures=set(),
    )
    assert "covers only goals another test already covers" in report


def test_per_test_report_all_dead_names_the_module_blind_spot(algorithm):
    report = algorithm._per_test_report(
        [_submitted_chromosome(covered=False) for _ in range(2)],
        ["test_a", "test_b"],
        goals_before=set(),
        failures=set(),
    )
    assert "Every test that ran cleanly covered no goal" in report
    assert "read_module" in report


def test_submit_suite_hints_when_tests_cover_nothing(algorithm):
    # 2 tests ran cleanly, neither covers a goal: the result must name the
    # dead tests and point at the module-under-test confusion.
    chromosomes = [_submitted_chromosome(covered=False) for _ in range(2)]
    with (
        _patched_deserialize(_result(test_cases=2)),
        patch.object(algorithm, "_refresh_coverage_snapshot"),
        patch.object(harness_module, "TestCaseChromosome", MagicMock(side_effect=chromosomes)),
    ):
        code = "def test_a(): pass\ndef test_b(): pass"
        report = algorithm._tool_write_suite({"code": code, "run": True})
    assert "covered no goal of the module under test" in report
    assert "read_module" in report


def test_submit_suite_dead_tests_note_soft_when_some_tests_cover(algorithm):
    # One test covers a goal, two are dead: the short variant, without the
    # wrong-module instruction.
    chromosomes = [
        _submitted_chromosome(covered=True),
        _submitted_chromosome(covered=False),
        _submitted_chromosome(covered=False),
    ]
    with (
        _patched_deserialize(_result(test_cases=2)),
        patch.object(algorithm, "_refresh_coverage_snapshot"),
        patch.object(harness_module, "TestCaseChromosome", MagicMock(side_effect=chromosomes)),
    ):
        code = "def test_a(): pass\ndef test_b(): pass"
        report = algorithm._tool_write_suite({"code": code, "run": True})
    assert "covered no goal" in report
    assert "read_module" not in report


def test_replace_test_replaces_one_function(algorithm):
    algorithm._suite_source = "def test_a():\n    pass\n\ndef test_b():\n    pass\n"
    report = algorithm._tool_replace_test({
        "name": "test_b",
        "code": "def test_b():\n    assert 1 == 1\n",
    })
    assert "replaced test_b" in report
    assert "2 test" in report
    assert "assert 1 == 1" in algorithm._suite_source
    assert "def test_a():\n    pass" in algorithm._suite_source


def test_replace_test_appends_new_function(algorithm):
    algorithm._suite_source = "def test_a():\n    pass\n"
    report = algorithm._tool_replace_test({
        "name": "test_new",
        "code": "def test_new():\n    assert 2 == 2\n",
    })
    assert "added test_new" in report
    assert algorithm._suite_source.count("def test_new") == 1


def test_replace_test_rejects_bad_replacement(algorithm):
    algorithm._suite_source = "def test_a():\n    pass\n"
    report = algorithm._tool_replace_test({"name": "test_a", "code": "def other():"})
    assert "must be the full" in report
    assert algorithm._suite_source == "def test_a():\n    pass\n"


def test_replace_test_deletes(algorithm):
    algorithm._suite_source = "def test_a():\n    pass\n\ndef test_b():\n    pass\n"
    report = algorithm._tool_replace_test({"name": "test_a", "delete": True})
    assert "deleted test_a" in report
    assert "test_a" not in algorithm._suite_source


def test_edit_replaces_unique_text(algorithm):
    algorithm._suite_source = "import numpy as np\n\ndef test_a():\n    pass\n"
    report = algorithm._tool_edit({"edits": [{"find": "import numpy", "replace": "import math"}]})
    assert "applied 1 edit" in report
    assert "import math" in algorithm._suite_source


def test_edit_applies_a_list_in_order(algorithm):
    # One call patches several places, like an agent's multi-edit patch.
    algorithm._suite_source = "import numpy as np\n\ndef test_a():\n    assert np.x\n"
    report = algorithm._tool_edit({
        "edits": [
            {"find": "import numpy as np", "replace": "import math as np"},
            {"find": "assert np.x", "replace": "assert np.pi"},
        ]
    })
    assert "applied 2 edits" in report
    assert "import math as np" in algorithm._suite_source
    assert "assert np.pi" in algorithm._suite_source


def test_edit_replace_all(algorithm):
    algorithm._suite_source = "def test_a():\n    pass\n\ndef test_b():\n    pass\n"
    ambiguous = {"edits": [{"find": "    pass", "replace": "    ..."}]}
    assert "occurs 2 times" in algorithm._tool_edit(ambiguous)
    report = algorithm._tool_edit({
        "edits": [{"find": "    pass", "replace": "    assert True", "replace_all": True}]
    })
    assert "applied 1 edit" in report
    assert algorithm._suite_source.count("    assert True") == 2


def test_edit_is_atomic_when_a_step_fails(algorithm):
    # A half-applied list would leave a suite the model never wrote: one
    # failing step leaves the source untouched.
    algorithm._suite_source = "import numpy as np\n\ndef test_a():\n    pass\n"
    report = algorithm._tool_edit({
        "edits": [
            {"find": "import numpy as np", "replace": "import math"},
            {"find": "xxx", "replace": "yyy"},
        ]
    })
    assert "not in your suite" in report
    assert "Nothing was changed" in report
    assert "import numpy as np" in algorithm._suite_source


def test_edit_rejects_ambiguous_or_missing_find(algorithm):
    algorithm._suite_source = "def test_a():\n    pass\n\ndef test_b():\n    pass\n"
    missing = {"edits": [{"find": "xxx", "replace": "y"}]}
    assert "not in your suite" in algorithm._tool_edit(missing)
    twice = {"edits": [{"find": "    pass", "replace": "y"}]}
    assert "occurs 2 times" in algorithm._tool_edit(twice)
    assert "pass `edits`" in algorithm._tool_edit({})


def test_write_suite_stores_then_runs(algorithm):
    # write_suite alone stores the source and counts as an edit to run; with
    # run=True it is the whole write+measure step of one turn (the agent's
    # file-level action granularity).
    algorithm._suite_source = ""
    report = algorithm._tool_write_suite({"code": "def test_a():\n    pass\n"})
    assert "1 test functions" in report
    assert "submit_suite" in report
    assert algorithm._suite_source == "def test_a():\n    pass\n"
    assert algorithm._unrun_edits == 1
    empty = algorithm._tool_write_suite({"code": "   "})
    assert "nothing to commit" in empty


def test_read_suite_shows_numbered_source(algorithm):
    algorithm._suite_source = "def test_a():\n    pass\n"
    report = algorithm._tool_read_suite({})
    assert "1 | def test_a():" in report
    assert "tests: test_a" in report


def test_run_python_reports_output_and_error(algorithm):
    report = algorithm._tool_run_python({"code": "print(1+1)"})
    assert "exit=0" in report
    assert "stdout:\n2" in report
    report = algorithm._tool_run_python({"code": "import sys; sys.exit(3)"})
    assert "exit=3" in report


def test_run_python_runs_test_snippets_under_pytest(algorithm):
    # A snippet that defines a test_ function is collected by pytest: the model
    # gets the real pytest verdict and traceback, the agent arm's inner loop.
    report = algorithm._tool_run_python({"code": "def test_ok():\n    assert 1 + 1 == 2\n"})
    assert "pytest exit=0" in report
    assert "1 passed" in report
    report = algorithm._tool_run_python({"code": "def test_bad():\n    assert 1 == 2\n"})
    assert "pytest exit=1" in report
    assert "1 failed" in report
    assert "assert 1 == 2" in report  # the traceback names the failing assert


def test_run_python_plain_snippet_is_not_pytest(algorithm):
    # No test_ definition: the classic script probe, unchanged.
    report = algorithm._tool_run_python({"code": "def helper():\n    return 1\nprint(helper())"})
    assert "probe exit=0" in report
    assert "stdout:\n1" in report


def test_search_writes_tests_back_into_the_suite_source(algorithm):
    config.configuration.large_language_model.harness_search = config.Algorithm.MOSA
    solution = _archive_solution("test_evolved")
    solution.test_case.external_imports = ["import numpy as np"]
    algorithm._archive.solutions = [solution]
    strategy = MagicMock()
    with patch.dict(
        harness_module._EMBEDDED_SEARCHES, {config.Algorithm.MOSA: MagicMock(return_value=strategy)}
    ):
        report = algorithm._tool_run_search({"generations": 1})
    assert "read_suite" in report
    assert "def test_evolved():" in algorithm._suite_source
    assert "import numpy as np" in algorithm._suite_source


def test_search_instructions_only_mention_run_search_when_configured(algorithm):
    # The tool descriptions live in the schemas; the prose only adds the rule
    # telling the model when to use run_search, and only when it exists.
    config.configuration.large_language_model.harness_search = None
    assert "run_search" not in algorithm._search_instructions()
    config.configuration.large_language_model.harness_search = config.Algorithm.DYNAMOSA
    assert "run_search" in algorithm._search_instructions()


# ---------------------------------------------------------------------------
# Exporting the last submission's failing tests
# ---------------------------------------------------------------------------


def _failing_chromosome() -> MagicMock:
    chromosome = MagicMock(spec=tcc.TestCaseChromosome)
    chromosome.size.return_value = 3
    clone = MagicMock(spec=tcc.TestCaseChromosome)
    chromosome.clone.return_value = clone
    return chromosome, clone


def test_finalize_exports_only_archive_by_default(algorithm):
    solution = MagicMock(spec=tcc.TestCaseChromosome)
    algorithm._archive.solutions.append(solution)
    failing, _clone = _failing_chromosome()
    algorithm._last_failures = [failing]
    suite = algorithm._finalize_generation()
    assert suite.test_case_chromosomes == [solution]
    failing.clone.assert_not_called()


def test_finalize_exports_failing_tests_with_the_option(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "harness_export_failing", True)
    solution = MagicMock(spec=tcc.TestCaseChromosome)
    algorithm._archive.solutions.append(solution)
    failing, clone = _failing_chromosome()
    algorithm._last_failures = [failing]
    suite = algorithm._finalize_generation()
    assert suite.test_case_chromosomes == [solution, clone]
    clone.clone.assert_not_called()


def test_finalize_skips_empty_failing_tests(algorithm, monkeypatch):
    monkeypatch.setattr(config.configuration.large_language_model, "harness_export_failing", True)
    empty = MagicMock(spec=tcc.TestCaseChromosome)
    empty.size.return_value = 0
    algorithm._last_failures = [empty]
    suite = algorithm._finalize_generation()
    assert suite.size() == 0


def test_final_block_only_a_block_at_the_end():
    final = harness_module._final_block
    assert final("text\n```python\ndef test_a(): pass\n```") == "def test_a(): pass\n"
    assert final("```py\ncode\n```") == "code\n"
    # A block the model comments on after was illustrative, not a suite.
    assert final("```python\ndef test_a(): pass\n```\nThis covers the branch.") is None
    # An open block is a stream cut off mid generation: its text counts.
    assert final("prose\n```python\ndef test_a():\n    re") == "def test_a():\n    re"
    assert final("no block here") is None
    # Only the LAST block commits.
    assert final("```python\nold\n```\nmid\n```python\nnew\n```") == "new\n"


def test_write_suite_commits_the_answer_block(algorithm):
    # Commit mode: no code argument, the suite is the answer's last block.
    algorithm._suite_source = "def test_old():\n    pass\n"
    report = algorithm._tool_write_suite({
        "__answer__": "Here is the suite:\n```python\ndef test_a():\n    assert 1\n```"
    })
    assert "1 test functions" in report
    assert algorithm._suite_source == "def test_a():\n    assert 1\n"


def test_write_suite_commit_without_block_is_refused(algorithm):
    algorithm._suite_source = "def test_a():\n    pass\n"
    report = algorithm._tool_write_suite({"__answer__": "I will write the tests now."})
    assert "write_suite" in report
    # Nothing was overwritten by the prose.
    assert algorithm._suite_source == "def test_a():\n    pass\n"


def test_backup_is_banked_from_a_cut_off_block(algorithm):
    assert not algorithm._bank_backup("thinking about the module...")
    assert not algorithm._backup
    assert algorithm._bank_backup("```python\ndef test_a():\n    ass")
    assert algorithm._backup == "def test_a():\n    ass"
    assert algorithm._backups_banked == 1


def test_use_backup_appends_and_overwrites(algorithm):
    assert "nothing is banked" in algorithm._tool_use_backup({})
    algorithm._bank_backup("```python\ndef test_b():\n    ass")
    algorithm._suite_source = "def test_a():\n    pass\n"
    report = algorithm._tool_use_backup({})
    assert "appended" in report
    assert algorithm._suite_source == "def test_a():\n    pass\n\ndef test_b():\n    ass\n"
    report = algorithm._tool_use_backup({"mode": "overwrite"})
    assert "banked text" in report
    assert algorithm._suite_source == "def test_b():\n    ass"
    assert algorithm._backups_taken == 2


def test_pytest_outcomes_parses_the_short_summary():
    output = (
        "collected 3 items\n\n"
        "tests/test_mod.py .F.\n\n"
        "========= short test summary info =========\n"
        "PASSED tests/test_mod.py::test_a\n"
        "FAILED tests/test_mod.py::test_b - assert 1 == 2\n"
        "PASSED tests/test_mod.py::test_c\n"
        "1 failed, 2 passed in 0.42s\n"
    )
    outcomes = harness_module._pytest_outcomes(output)
    assert outcomes == {"test_a": "PASSED", "test_b": "FAILED", "test_c": "PASSED"}


def test_pytest_outcomes_keeps_the_worst_status_of_a_name():
    output = "PASSED x.py::test_a\nFAILED x.py::test_a\n"
    assert harness_module._pytest_outcomes(output) == {"test_a": "FAILED"}


def test_pytest_run_executes_writes_and_reports(algorithm, tmp_path, monkeypatch):
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_pytest", True
    )
    monkeypatch.setattr(config.configuration.test_case_output, "output_path", str(tmp_path))
    monkeypatch.setattr(config.configuration, "module_name", "foo")
    run = {"exit": 1, "percent": 42.0, "outcomes": {"test_a": "PASSED", "test_b": "FAILED"},
           "output": "FAILED tests/.../test_b - assert 1 == 2"}
    monkeypatch.setattr(algorithm, "_exec_pytest", lambda *_a: run)
    algorithm._suite_source = "def test_a():\n    pass\n\ndef test_b():\n    assert 1 == 2\n"
    report = algorithm._tool_submit_suite({})
    assert (tmp_path / "test_foo.py").is_file()
    assert "1 passed, 1 failed" in report
    assert "coverage 42%" in report
    assert "assert 1 == 2" in report
    assert algorithm.raw_export_source == algorithm._suite_source
    assert algorithm._pytest_runs == 1


def test_pytest_run_empty_suite_is_refused(algorithm, tmp_path, monkeypatch):
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_pytest", True
    )
    monkeypatch.setattr(config.configuration.test_case_output, "output_path", str(tmp_path))
    assert "suite is empty" in algorithm._tool_submit_suite({})


def test_pytest_timeout_run_reports_a_split_hint(algorithm, tmp_path, monkeypatch):
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_pytest", True
    )
    monkeypatch.setattr(config.configuration.test_case_output, "output_path", str(tmp_path))
    run = {"exit": 124, "percent": 0.0, "outcomes": {}, "output": ""}
    monkeypatch.setattr(algorithm, "_exec_pytest", lambda *_a: run)
    algorithm._suite_source = "def test_a():\n    while True:\n        pass\n"
    report = algorithm._tool_submit_suite({})
    assert "timeout" in report


def test_pytest_guard_judges_the_last_run(algorithm, monkeypatch):
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_pytest", True
    )
    # Never submitted: an early give-up is sent back, up to the empty bound.
    message = algorithm._finish_guard("I am done")
    assert "not submitted any test" in message
    for _ in range(harness_module._MAX_EMPTY_SESSION_REFUSALS - 1):
        assert algorithm._finish_guard("done") is not None
    assert algorithm._finish_guard("done") is None
    # A run with failures sends the model back to fix them.
    algorithm._guard_refusals = 0
    algorithm._pytest_runs = 1
    algorithm._last_pytest = {
        "exit": 1, "percent": 40.0,
        "outcomes": {"test_a": "FAILED"}, "output": "",
    }
    message = algorithm._finish_guard("done")
    assert "1 of your tests failed" in message
    # Past the bound, even failures do not keep the session alive.
    algorithm._guard_refusals = harness_module._MAX_GUARD_REFUSALS + 5
    assert algorithm._finish_guard("done") is None


def test_repeated_empty_commit_points_at_replace_test(algorithm):
    # First refusal: the standard message. Second one in a row: the refusal
    # offers the escape (replace_test takes the code as an argument).
    first = algorithm._tool_write_suite({})
    assert "nothing to commit" in first
    assert "replace_test" not in first
    second = algorithm._tool_write_suite({})
    assert "nothing to commit" in second
    assert "twice" in second
    assert "replace_test" in second
    # A real commit resets the streak.
    algorithm._tool_write_suite({"code": "def test_a():\n    pass\n"})
    assert algorithm._empty_commit_streak == 0
    assert "twice" not in algorithm._tool_write_suite({})


def test_pytest_collection_error_reports_the_recipe(algorithm, tmp_path, monkeypatch):
    monkeypatch.setattr(
        config.configuration.large_language_model, "harness_pytest", True
    )
    monkeypatch.setattr(config.configuration.test_case_output, "output_path", str(tmp_path))
    monkeypatch.setattr(config.configuration, "module_name", "foo")
    run = {
        "exit": 2, "percent": 0.0, "outcomes": {},
        "output": "ERROR collecting test_foo.py\nE ModuleNotFoundError:"
        " No module named 'matplotlib'",
    }
    monkeypatch.setattr(algorithm, "_exec_pytest", lambda *_a: run)
    algorithm._suite_source = "import matplotlib\n\ndef test_a():\n    pass\n"
    report = algorithm._tool_submit_suite({})
    assert "A collection error means pytest could not even import your file" in report
    assert "MagicMock" in report
