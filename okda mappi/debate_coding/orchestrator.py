from __future__ import annotations

from .agents import CoderAgent, JudgeAgent, TesterAgent
from .models import DebateResult, ProblemSpec, RoundReport, Verdict
from .providers import AgentProvider
from .sandbox import PythonSandbox


class DebateOrchestrator:
    def __init__(self, provider: AgentProvider, max_rounds: int = 4, timeout_seconds: float = 2.0):
        self.coder = CoderAgent(provider)
        self.tester = TesterAgent(provider)
        self.judge = JudgeAgent()
        self.sandbox = PythonSandbox(timeout_seconds=timeout_seconds)
        self.max_rounds = max_rounds

    def solve(self, problem: ProblemSpec) -> DebateResult:
        code = self.coder.draft(problem)
        reports: list[RoundReport] = []
        last_feedback = ""

        for round_number in range(1, self.max_rounds + 1):
            tests = self.tester.generate(problem, code)
            results = self.sandbox.run_all(code, tests)
            feedback = self.judge.feedback(results)
            report = RoundReport(
                round_number=round_number,
                code=code,
                tests=tests,
                results=results,
                judge_feedback=feedback,
            )
            reports.append(report)
            if report.passed:
                return DebateResult(verdict=Verdict.ACCEPTED, final_code=code, rounds=reports)

            last_feedback = feedback
            code = self.coder.refine(problem, code, results, last_feedback)

        return DebateResult(verdict=Verdict.MAX_ROUNDS, final_code=code, rounds=reports)
