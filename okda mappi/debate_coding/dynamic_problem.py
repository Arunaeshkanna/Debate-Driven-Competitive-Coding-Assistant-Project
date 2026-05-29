from __future__ import annotations

import re

from .models import ProblemSpec, TestCase


SECTION_HEADERS = {
    "input": "input_format",
    "input format": "input_format",
    "output": "output_format",
    "output format": "output_format",
    "constraints": "constraints",
}


def problem_from_text(raw_text: str) -> ProblemSpec:
    """Turn pasted competitive-programming text into a ProblemSpec.

    This parser is intentionally forgiving. The full raw text remains in the
    statement so LLM providers can reason over the original problem even if the
    section extraction is imperfect.
    """
    text = raw_text.strip()
    if not text:
        raise ValueError("Paste a coding problem before running the debate.")

    lines = [line.rstrip() for line in text.splitlines()]
    title = _first_meaningful_line(lines)
    samples = extract_samples(text)
    sections = _extract_sections(lines)

    return ProblemSpec(
        title=title,
        statement=text,
        input_format=sections.get("input_format", ""),
        output_format=sections.get("output_format", ""),
        constraints=sections.get("constraints", ""),
        samples=samples,
    )


def extract_samples(text: str) -> list[TestCase]:
    cases: list[TestCase] = []

    paired_pattern = re.compile(
        r"sample\s*input\s*(?:\d+)?\s*:?\s*\n(?P<input>.*?)\n"
        r"sample\s*output\s*(?:\d+)?\s*:?\s*\n(?P<output>.*?)(?=\n\s*sample\s*input\s*\d*\s*:?\s*\n|\Z)",
        re.IGNORECASE | re.DOTALL,
    )
    for index, match in enumerate(paired_pattern.finditer(text), start=1):
        stdin = _clean_sample_block(match.group("input"))
        expected = _clean_sample_block(match.group("output"))
        if stdin and expected:
            cases.append(TestCase(stdin=_ensure_newline(stdin), expected=_ensure_newline(expected), name=f"sample_{index}"))

    if cases:
        return cases

    inline_pattern = re.compile(
        r"sample\s*input\s*:\s*(?P<input>[^\n]+)\s*\n\s*sample\s*output\s*:\s*(?P<output>[^\n]+)",
        re.IGNORECASE,
    )
    for index, match in enumerate(inline_pattern.finditer(text), start=1):
        cases.append(
            TestCase(
                stdin=_ensure_newline(match.group("input").strip()),
                expected=_ensure_newline(match.group("output").strip()),
                name=f"sample_{index}",
            )
        )
    return cases


def _extract_sections(lines: list[str]) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    active: str | None = None
    for line in lines:
        normalized = re.sub(r"[:\s]+$", "", line.strip().lower())
        if normalized in SECTION_HEADERS:
            active = SECTION_HEADERS[normalized]
            sections.setdefault(active, [])
            continue
        if active:
            if _looks_like_header(line):
                active = None
            else:
                sections.setdefault(active, []).append(line)
    return {key: "\n".join(value).strip() for key, value in sections.items() if "\n".join(value).strip()}


def _first_meaningful_line(lines: list[str]) -> str:
    for line in lines:
        clean = line.strip().strip("#").strip()
        if clean:
            return clean[:90]
    return "Untitled Coding Problem"


def _looks_like_header(line: str) -> bool:
    clean = re.sub(r"[:\s]+$", "", line.strip().lower())
    known = set(SECTION_HEADERS) | {"example", "examples", "sample input", "sample output", "note", "explanation"}
    return clean in known


def _clean_sample_block(block: str) -> str:
    lines = []
    for line in block.strip().splitlines():
        if re.match(r"^\s*(explanation|note)\s*:?\s*$", line, re.IGNORECASE):
            break
        lines.append(line.rstrip())
    return "\n".join(lines).strip()


def _ensure_newline(value: str) -> str:
    return value if value.endswith("\n") else value + "\n"
