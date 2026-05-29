from __future__ import annotations

import argparse
from pathlib import Path

from .orchestrator import DebateOrchestrator
from .problem_loader import load_problem
from .providers import ChatCompletionProvider, OfflineHeuristicProvider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Debate-driven competitive coding assistant")
    parser.add_argument("problem", help="Path to a problem JSON file")
    parser.add_argument("--provider", choices=["offline", "llm"], default="offline")
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--out", default="solution.py", help="Where to write the final Python solution")
    parser.add_argument("--verbose", action="store_true", help="Print round-by-round judge feedback")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    problem = load_problem(args.problem)
    provider = ChatCompletionProvider.from_env() if args.provider == "llm" else OfflineHeuristicProvider()
    result = DebateOrchestrator(provider, max_rounds=args.max_rounds, timeout_seconds=args.timeout).solve(problem)

    Path(args.out).write_text(result.final_code.rstrip() + "\n", encoding="utf-8")
    print(f"Verdict: {result.verdict.value}")
    print(f"Rounds: {len(result.rounds)}")
    print(f"Final solution written to: {args.out}")
    if args.verbose:
        for report in result.rounds:
            print(f"\nRound {report.round_number}:")
            print(report.judge_feedback)
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
