from __future__ import annotations

import json
import os
import re
import textwrap
import urllib.error
import urllib.request
from abc import ABC, abstractmethod

from .env_loader import groq_config
from .models import ProblemSpec, RunResult, TestCase, Verdict


CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def extract_python_code(text: str) -> str:
    match = CODE_BLOCK_RE.search(text)
    return (match.group(1) if match else text).strip()


class AgentProvider(ABC):
    @abstractmethod
    def write_code(self, problem: ProblemSpec, feedback: str = "") -> str:
        raise NotImplementedError

    @abstractmethod
    def generate_tests(self, problem: ProblemSpec, code: str) -> list[TestCase]:
        raise NotImplementedError

    @abstractmethod
    def refine_code(self, problem: ProblemSpec, code: str, results: list[RunResult], feedback: str) -> str:
        raise NotImplementedError


class OfflineHeuristicProvider(AgentProvider):
    """A small deterministic provider used for demos and local verification."""

    def write_code(self, problem: ProblemSpec, feedback: str = "") -> str:
        text = f"{problem.title}\n{problem.statement}".lower()
        if self._is_sum_problem(text):
            return textwrap.dedent(
                """
                def solve(input_data: str) -> str:
                    nums = list(map(int, input_data.split()))
                    if not nums:
                        return ""
                    return str(sum(nums))
                """
            ).strip()

        if "maximum subarray" in text or "max subarray" in text or "kadane" in text:
            return textwrap.dedent(
                """
                def solve(input_data: str) -> str:
                    data = list(map(int, input_data.split()))
                    if not data:
                        return "0"
                    n = data[0]
                    arr = data[1:1 + n]
                    best = cur = arr[0]
                    for value in arr[1:]:
                        cur = max(value, cur + value)
                        best = max(best, cur)
                    return str(best)
                """
            ).strip()

        if "palindrome" in text:
            return textwrap.dedent(
                """
                def solve(input_data: str) -> str:
                    s = input_data.strip()
                    compact = "".join(ch.lower() for ch in s if ch.isalnum())
                    return "YES" if compact == compact[::-1] else "NO"
                """
            ).strip()

        if problem.samples:
            sample_map = {case.stdin.strip(): case.expected.strip() for case in problem.samples}
            return (
                "def solve(input_data: str) -> str:\n"
                f"    samples = {sample_map!r}\n"
                "    return samples.get(input_data.strip(), '')\n"
            )

        return "def solve(input_data: str) -> str:\n    return ''\n"

    def generate_tests(self, problem: ProblemSpec, code: str) -> list[TestCase]:
        tests = list(problem.samples)
        text = f"{problem.title}\n{problem.statement}".lower()

        if self._is_sum_problem(text):
            tests.extend(
                [
                    TestCase("0 0\n", "0", "zeroes"),
                    TestCase("-7 5\n", "-2", "negative_and_positive"),
                    TestCase("1000000000000 -1\n", "999999999999", "large_values"),
                ]
            )
        elif "maximum subarray" in text or "max subarray" in text or "kadane" in text:
            tests.extend(
                [
                    TestCase("1\n-5\n", "-5", "single_negative"),
                    TestCase("5\n-8 -3 -6 -2 -5\n", "-2", "all_negative"),
                    TestCase("8\n-2 1 -3 4 -1 2 1 -5\n", "6", "mixed_peak"),
                ]
            )
        elif "palindrome" in text:
            tests.extend(
                [
                    TestCase("racecar\n", "YES", "odd_palindrome"),
                    TestCase("A man, a plan, a canal: Panama\n", "YES", "punctuation"),
                    TestCase("openai\n", "NO", "not_palindrome"),
                ]
            )

        return _deduplicate_tests(tests)

    def refine_code(self, problem: ProblemSpec, code: str, results: list[RunResult], feedback: str) -> str:
        return self.write_code(problem, feedback)

    @staticmethod
    def _is_sum_problem(text: str) -> bool:
        return (
            "sum" in text
            and ("two integer" in text or "two number" in text or "integers a and b" in text or "a+b" in text)
        )


class ChatCompletionProvider(AgentProvider):
    """Provider for OpenAI-compatible /v1/chat/completions APIs."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        max_tokens: int = 1024,
        prompt_token_budget: int = 4200,
        compress_prompts: bool = True,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.prompt_token_budget = prompt_token_budget
        self.compress_prompts = compress_prompts

    @classmethod
    def from_env(cls) -> "ChatCompletionProvider":
        groq_api_key, groq_model, groq_base_url = groq_config()
        api_key = groq_api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        model = groq_model or os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL")
        base_url = groq_base_url or os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        if not api_key or not model:
            raise ValueError("Set GROQ_API_KEY and GROQ_MODEL in .env to use the dynamic Groq provider.")
        return cls(api_key=api_key, model=model, base_url=base_url)

    def write_code(self, problem: ProblemSpec, feedback: str = "") -> str:
        prompt = "\n\n".join(
            part
            for part in [
                "Write a correct and efficient Python solution for this competitive programming problem.\n"
                "Return only Python code. The code must define solve(input_data: str) -> str.\n"
                "The function must parse input_data and return exactly the output text.",
                self._problem_prompt(problem),
                f"Judge feedback to address:\n{feedback}" if feedback else "",
            ]
            if part
        )
        return extract_python_code(self._chat("CoderAgent", prompt))

    def generate_tests(self, problem: ProblemSpec, code: str) -> list[TestCase]:
        prompt = (
            "You are TesterAgent. Generate edge-case tests for the problem and candidate code.\n"
            "Return JSON only as an array of objects with stdin, expected, and name fields.\n\n"
            f"{self._problem_prompt(problem)}\n\nCandidate code:\n```python\n{_clip_text(code, 9000)}\n```"
        )
        content = self._chat("TesterAgent", prompt)
        try:
            raw_tests = json.loads(_json_payload(content))
        except json.JSONDecodeError:
            return list(problem.samples)
        if isinstance(raw_tests, dict):
            raw_tests = raw_tests.get("tests", [])
        tests = [
            TestCase(stdin=str(item["stdin"]), expected=str(item["expected"]), name=str(item.get("name", "llm_case")))
            for item in raw_tests
            if isinstance(item, dict) and "stdin" in item and "expected" in item
        ]
        return _deduplicate_tests([*problem.samples, *tests])

    def refine_code(self, problem: ProblemSpec, code: str, results: list[RunResult], feedback: str) -> str:
        failures = "\n\n".join(_format_result(result) for result in results if result.verdict != Verdict.ACCEPTED)
        prompt = (
            "You are CoderAgent revising failed Python code. Return only corrected Python code.\n"
            "The code must define solve(input_data: str) -> str and must not read from stdin directly.\n\n"
            f"{self._problem_prompt(problem)}\n\nCurrent code:\n```python\n{_clip_text(code, 9000)}\n```\n\n"
            f"Judge feedback:\n{feedback}\n\nFailing tests:\n{failures}"
        )
        return extract_python_code(self._chat("CoderAgent", prompt))

    def explain_solution(self, problem: ProblemSpec, code: str) -> str:
        prompt = (
            "Explain this final competitive-programming solution clearly and briefly.\n"
            "Include the approach, why it is correct, and time/space complexity.\n\n"
            f"{self._problem_prompt(problem)}\n\nFinal code:\n```python\n{_clip_text(code, 9000)}\n```"
        )
        return self._chat("ExplainerAgent", prompt)

    def explain_approaches(self, problem: ProblemSpec) -> str:
        prompt = (
            "Create a LeetCode-style editorial for this coding problem.\n"
            "Give all meaningful approaches, from simple to optimal. For each approach include:\n"
            "- Intuition\n"
            "- Algorithm steps\n"
            "- Time complexity\n"
            "- Space complexity\n"
            "Keep it practical and concise. Do not write full code.\n\n"
            f"{self._problem_prompt(problem)}"
        )
        return self._chat("ApproachAgent", prompt)

    def _problem_prompt(self, problem: ProblemSpec) -> str:
        prompt = problem.as_prompt()
        if not self.compress_prompts or estimate_tokens(prompt) <= self.prompt_token_budget:
            return prompt
        return _compact_problem(problem, self.prompt_token_budget).as_prompt()

    def _chat(self, role_name: str, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are {role_name} in a multi-agent competitive coding debate. "
                        "Be precise, terse, and output exactly the requested artifact."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": self.max_tokens,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "DebateCodingLab/1.0"
                ),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 403 and "1010" in body:
                raise RuntimeError(
                    "Groq blocked the HTTP client with Cloudflare error 1010. "
                    "The app now sends a User-Agent header; restart Streamlit and try again. "
                    "If it still happens, your network/VPN may be blocked by Groq."
                ) from exc
            raise RuntimeError(f"LLM request failed: HTTP {exc.code}: {body}") from exc
        return str(data["choices"][0]["message"]["content"])


def _deduplicate_tests(tests: list[TestCase]) -> list[TestCase]:
    seen: set[tuple[str, str]] = set()
    unique: list[TestCase] = []
    for test in tests:
        key = (test.stdin, test.expected)
        if key not in seen:
            unique.append(test)
            seen.add(key)
    return unique


def _json_payload(content: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    array_match = re.search(r"\[.*\]", content, re.DOTALL)
    if array_match:
        return array_match.group(0).strip()
    object_match = re.search(r"\{.*\}", content, re.DOTALL)
    if object_match:
        return object_match.group(0).strip()
    return content.strip()


def _clip_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return f"{text[:head]}\n\n[...clipped for request size...]\n\n{text[-tail:]}"


def _compact_problem(problem: ProblemSpec, token_budget: int) -> ProblemSpec:
    max_chars = max(2400, token_budget * 4)
    samples = problem.samples[:3]
    reserved = len(problem.title) + len(problem.input_format) + len(problem.output_format) + len(problem.constraints) + 900
    statement_chars = max(1200, max_chars - reserved)
    return ProblemSpec(
        title=problem.title,
        statement=_clip_text(problem.statement, statement_chars),
        input_format=_clip_text(problem.input_format, 1200),
        output_format=_clip_text(problem.output_format, 1200),
        constraints=_clip_text(problem.constraints, 1600),
        samples=samples,
    )


def _format_result(result: RunResult) -> str:
    return (
        f"Name: {result.test.name}\n"
        f"Input:\n{result.test.stdin}\n"
        f"Expected:\n{result.test.expected}\n"
        f"Actual:\n{result.actual}\n"
        f"Verdict: {result.verdict.value}\n"
        f"Error:\n{result.error}"
    )
