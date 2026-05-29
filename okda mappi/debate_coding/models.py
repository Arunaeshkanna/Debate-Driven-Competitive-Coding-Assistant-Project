from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Verdict(str, Enum):
    ACCEPTED = "accepted"
    WRONG_ANSWER = "wrong_answer"
    RUNTIME_ERROR = "runtime_error"
    TIME_LIMIT = "time_limit"
    INVALID_CODE = "invalid_code"
    MAX_ROUNDS = "max_rounds"


@dataclass(frozen=True)
class ProblemSpec:
    title: str
    statement: str
    input_format: str = ""
    output_format: str = ""
    constraints: str = ""
    samples: list["TestCase"] = field(default_factory=list)

    def as_prompt(self) -> str:
        samples = "\n".join(
            f"Sample {idx + 1}\nInput:\n{case.stdin}\nOutput:\n{case.expected}"
            for idx, case in enumerate(self.samples)
        )
        return "\n\n".join(
            part
            for part in [
                f"Title: {self.title}",
                f"Statement:\n{self.statement}",
                f"Input format:\n{self.input_format}" if self.input_format else "",
                f"Output format:\n{self.output_format}" if self.output_format else "",
                f"Constraints:\n{self.constraints}" if self.constraints else "",
                samples,
            ]
            if part
        )


@dataclass(frozen=True)
class TestCase:
    stdin: str
    expected: str
    name: str = "case"


@dataclass(frozen=True)
class RunResult:
    test: TestCase
    verdict: Verdict
    actual: str = ""
    error: str = ""
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class RoundReport:
    round_number: int
    code: str
    tests: list[TestCase]
    results: list[RunResult]
    judge_feedback: str

    @property
    def passed(self) -> bool:
        return all(result.verdict == Verdict.ACCEPTED for result in self.results)


@dataclass(frozen=True)
class DebateResult:
    verdict: Verdict
    final_code: str
    rounds: list[RoundReport]

    @property
    def passed(self) -> bool:
        return self.verdict == Verdict.ACCEPTED
