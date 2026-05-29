from __future__ import annotations

import multiprocessing as mp
import queue
import time
import traceback
from types import MappingProxyType

from .models import RunResult, TestCase, Verdict


ALLOWED_IMPORTS = {
    "bisect",
    "collections",
    "functools",
    "heapq",
    "itertools",
    "math",
    "re",
    "string",
}


def guarded_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
    root = name.split(".", 1)[0]
    if level != 0 or root not in ALLOWED_IMPORTS:
        raise ImportError(f"Import '{name}' is not allowed in the execution sandbox.")
    return __import__(name, globals, locals, fromlist, level)


ALLOWED_BUILTINS = MappingProxyType(
    {
        "__import__": guarded_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "chr": chr,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "ord": ord,
        "pow": pow,
        "print": print,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }
)


def normalize_output(value: object) -> str:
    text = "" if value is None else str(value)
    lines = [line.rstrip() for line in text.strip().splitlines()]
    return "\n".join(lines)


def _execute_worker(code: str, stdin: str, outbox: mp.Queue) -> None:
    namespace: dict[str, object] = {"__builtins__": ALLOWED_BUILTINS}
    try:
        exec(compile(code, "<candidate>", "exec"), namespace)
        solve = namespace.get("solve")
        if not callable(solve):
            outbox.put(("invalid", "", "Candidate must define solve(input_data: str) -> str."))
            return
        outbox.put(("ok", str(solve(stdin)), ""))
    except BaseException:
        outbox.put(("error", "", traceback.format_exc(limit=5)))


class PythonSandbox:
    def __init__(self, timeout_seconds: float = 2.0):
        self.timeout_seconds = timeout_seconds

    def run_case(self, code: str, test: TestCase) -> RunResult:
        started = time.perf_counter()
        outbox: mp.Queue = mp.Queue(maxsize=1)
        process = mp.Process(target=_execute_worker, args=(code, test.stdin, outbox))
        process.start()
        process.join(self.timeout_seconds)
        elapsed_ms = (time.perf_counter() - started) * 1000

        if process.is_alive():
            process.terminate()
            process.join(0.2)
            return RunResult(test=test, verdict=Verdict.TIME_LIMIT, elapsed_ms=elapsed_ms)

        try:
            status, actual, error = outbox.get_nowait()
        except queue.Empty:
            return RunResult(
                test=test,
                verdict=Verdict.RUNTIME_ERROR,
                error="Candidate exited without returning a result.",
                elapsed_ms=elapsed_ms,
            )

        if status == "invalid":
            return RunResult(test=test, verdict=Verdict.INVALID_CODE, error=error, elapsed_ms=elapsed_ms)
        if status == "error":
            return RunResult(test=test, verdict=Verdict.RUNTIME_ERROR, error=error, elapsed_ms=elapsed_ms)

        expected = normalize_output(test.expected)
        got = normalize_output(actual)
        verdict = Verdict.ACCEPTED if got == expected else Verdict.WRONG_ANSWER
        return RunResult(test=test, verdict=verdict, actual=got, elapsed_ms=elapsed_ms)

    def run_all(self, code: str, tests: list[TestCase]) -> list[RunResult]:
        return [self.run_case(code, test) for test in tests]
