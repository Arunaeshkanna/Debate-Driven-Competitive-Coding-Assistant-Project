from __future__ import annotations

from .models import ProblemSpec, RunResult, TestCase, Verdict
from .providers import AgentProvider


class CoderAgent:
    def __init__(self, provider: AgentProvider):
        self.provider = provider

    def draft(self, problem: ProblemSpec) -> str:
        return self.provider.write_code(problem)

    def refine(self, problem: ProblemSpec, code: str, results: list[RunResult], feedback: str) -> str:
        return self.provider.refine_code(problem, code, results, feedback)


class TesterAgent:
    def __init__(self, provider: AgentProvider):
        self.provider = provider

    def generate(self, problem: ProblemSpec, code: str) -> list[TestCase]:
        return self.provider.generate_tests(problem, code)


class JudgeAgent:
    def feedback(self, results: list[RunResult]) -> str:
        failed = [result for result in results if result.verdict != Verdict.ACCEPTED]
        if not failed:
            return "All tests passed."
        lines = [f"{len(failed)} test(s) failed:"]
        for result in failed[:8]:
            lines.append(
                "\n".join(
                    [
                        f"- {result.test.name}: {result.verdict.value}",
                        f"  input: {result.test.stdin.strip()!r}",
                        f"  expected: {result.test.expected.strip()!r}",
                        f"  actual: {result.actual.strip()!r}",
                        f"  error: {result.error.strip()[:500]!r}" if result.error else "",
                    ]
                ).rstrip()
            )
        return "\n".join(lines)
