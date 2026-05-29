from __future__ import annotations

import unittest

from debate_coding.models import ProblemSpec, RunResult, TestCase, Verdict
from debate_coding.dynamic_problem import problem_from_text
from debate_coding.orchestrator import DebateOrchestrator
from debate_coding.providers import AgentProvider, OfflineHeuristicProvider
from debate_coding.sandbox import PythonSandbox


class SandboxTests(unittest.TestCase):
    def test_accepts_valid_solution(self) -> None:
        code = "def solve(input_data: str) -> str:\n    return str(sum(map(int, input_data.split())))\n"
        result = PythonSandbox().run_case(code, TestCase("2 5\n", "7\n", "basic"))
        self.assertEqual(result.verdict, Verdict.ACCEPTED)

    def test_rejects_wrong_answer(self) -> None:
        code = "def solve(input_data: str) -> str:\n    return '0'\n"
        result = PythonSandbox().run_case(code, TestCase("2 5\n", "7\n", "basic"))
        self.assertEqual(result.verdict, Verdict.WRONG_ANSWER)


class RefiningProvider(AgentProvider):
    def __init__(self) -> None:
        self.refined = False

    def write_code(self, problem: ProblemSpec, feedback: str = "") -> str:
        return "def solve(input_data: str) -> str:\n    return '0'\n"

    def generate_tests(self, problem: ProblemSpec, code: str) -> list[TestCase]:
        return [TestCase("2 3\n", "5\n", "hidden_sum")]

    def refine_code(self, problem: ProblemSpec, code: str, results: list[RunResult], feedback: str) -> str:
        self.refined = True
        return "def solve(input_data: str) -> str:\n    return str(sum(map(int, input_data.split())))\n"


class OrchestratorTests(unittest.TestCase):
    def test_offline_sum_problem_passes(self) -> None:
        problem = ProblemSpec(
            title="Sum of Two Integers",
            statement="Given two integers a and b, print their sum.",
            samples=[TestCase("1 4\n", "5\n", "sample")],
        )
        result = DebateOrchestrator(OfflineHeuristicProvider(), max_rounds=2).solve(problem)
        self.assertTrue(result.passed)
        self.assertEqual(result.verdict, Verdict.ACCEPTED)

    def test_judge_feedback_drives_refinement(self) -> None:
        provider = RefiningProvider()
        problem = ProblemSpec(title="Sum", statement="Return sum.")
        result = DebateOrchestrator(provider, max_rounds=2).solve(problem)
        self.assertTrue(provider.refined)
        self.assertTrue(result.passed)
        self.assertEqual(len(result.rounds), 2)


class DynamicProblemTests(unittest.TestCase):
    def test_extracts_problem_and_sample_from_pasted_text(self) -> None:
        raw = """Two Sum
Given two integers a and b, print their sum.

Input
Two integers.

Output
Their sum.

Sample Input
2 3

Sample Output
5
"""
        problem = problem_from_text(raw)
        self.assertEqual(problem.title, "Two Sum")
        self.assertEqual(len(problem.samples), 1)
        self.assertEqual(problem.samples[0].stdin, "2 3\n")
        self.assertEqual(problem.samples[0].expected, "5\n")


if __name__ == "__main__":
    unittest.main()
