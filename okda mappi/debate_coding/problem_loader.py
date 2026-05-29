from __future__ import annotations

import json
from pathlib import Path

from .models import ProblemSpec, TestCase


def load_problem(path: str | Path) -> ProblemSpec:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = [
        TestCase(
            stdin=str(case["stdin"]),
            expected=str(case["expected"]),
            name=str(case.get("name", f"sample_{idx + 1}")),
        )
        for idx, case in enumerate(raw.get("samples", []))
    ]
    return ProblemSpec(
        title=str(raw["title"]),
        statement=str(raw["statement"]),
        input_format=str(raw.get("input_format", "")),
        output_format=str(raw.get("output_format", "")),
        constraints=str(raw.get("constraints", "")),
        samples=samples,
    )
