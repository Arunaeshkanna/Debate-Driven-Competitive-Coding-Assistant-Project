from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from debate_coding.dynamic_problem import problem_from_text
from debate_coding.env_loader import groq_config
from debate_coding.models import DebateResult, TestCase, Verdict
from debate_coding.orchestrator import DebateOrchestrator
from debate_coding.providers import ChatCompletionProvider, estimate_tokens
from debate_coding.sandbox import PythonSandbox


DEFAULT_PROBLEM = """Maximum Subarray
Given an array of n integers, find the maximum possible sum of a non-empty contiguous subarray.

Input
The first line contains n.
The second line contains n integers.

Output
Print the maximum subarray sum.

Constraints
1 <= n <= 200000
-10^9 <= ai <= 10^9

Sample Input
9
-2 1 -3 4 -1 2 1 -5 4

Sample Output
6
"""

PROBLEM_TEMPLATES = {
    "Maximum Subarray": DEFAULT_PROBLEM,
    "Sum of Two Numbers": """Sum of Two Numbers
Given two integers a and b, print their sum.

Input
The first line contains two integers a and b.

Output
Print a + b.

Sample Input
2 3

Sample Output
5
""",
    "Graph Shortest Path": """Shortest Path
Given an undirected unweighted graph with n nodes and m edges, find the shortest distance from node 1 to node n.

Input
The first line contains n and m.
Each of the next m lines contains u and v.

Output
Print the shortest distance from 1 to n, or -1 if unreachable.

Sample Input
4 4
1 2
2 3
1 4
4 3

Sample Output
1
""",
    "Dynamic Programming": """Climbing Stairs
You can climb 1 or 2 stairs at a time. Given n, count how many distinct ways there are to reach step n.

Input
The first line contains n.

Output
Print the number of ways.

Sample Input
5

Sample Output
8
""",
    "String Processing": """Palindrome Check
Given a string, print YES if it is a palindrome and NO otherwise.

Input
A single string.

Output
YES or NO.

Sample Input
racecar

Sample Output
YES
""",
}

DEBATE_MODES = {
    "Short": {"rounds": 2, "output_tokens": 768, "prompt_budget": 3200},
    "Normal": {"rounds": 4, "output_tokens": 1024, "prompt_budget": 4200},
    "Deep": {"rounds": 6, "output_tokens": 1536, "prompt_budget": 5200},
}

MODEL_OPTIONS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]


st.set_page_config(
    page_title="Debate Coding Lab",
    page_icon="DC",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    inject_css()
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("last_elapsed", None)
    st.session_state.setdefault("last_problem", None)
    st.session_state.setdefault("custom_run_result", None)
    st.session_state.setdefault("custom_batch_results", [])
    st.session_state.setdefault("session_history", [])
    st.session_state.setdefault("solution_explanation", "")
    st.session_state.setdefault("problem_approaches", "")
    st.session_state.setdefault("active_problem_text", DEFAULT_PROBLEM)

    with st.sidebar:
        api_key, model, base_url = groq_config()
        st.markdown("### Groq Engine")
        st.caption("Loaded automatically from `.env`")
        model_choices = list(dict.fromkeys([model, *MODEL_OPTIONS]))
        selected_model = st.selectbox("Model", model_choices, index=0)
        st.text_input("Base URL", value=base_url, disabled=True)
        if api_key and "PASTE_YOUR" not in api_key:
            st.success("Groq API key loaded")
        else:
            st.error("Add your Groq API key in `.env`")
        st.markdown("### Debate Controls")
        debate_mode = st.radio(
            "Mode",
            options=list(DEBATE_MODES),
            index=1,
            horizontal=True,
            help="Short is faster, Deep spends more rounds and output tokens.",
        )
        mode_config = DEBATE_MODES[debate_mode or "Normal"]
        max_rounds = st.slider("Max rounds", min_value=1, max_value=8, value=mode_config["rounds"])
        max_output_tokens = st.slider(
            "Max output tokens",
            min_value=384,
            max_value=2048,
            value=mode_config["output_tokens"],
            step=128,
        )
        prompt_budget = st.slider(
            "Prompt token budget",
            min_value=2500,
            max_value=6000,
            value=mode_config["prompt_budget"],
            step=250,
        )
        compress_prompts = st.toggle("Auto-compress long prompts", value=True)
        timeout = st.slider("Timeout per test", min_value=1.0, max_value=8.0, value=2.0, step=0.5)
        render_history_sidebar()

    st.markdown(
        """
        <section class="topbar">
          <div>
            <p class="eyebrow">Multi-Agent Competitive Coding Assistant</p>
            <h1>Debate Coding Lab</h1>
          </div>
          <div class="status-pill">Coder / Tester / Judge</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.08, 0.92], gap="large")

    with left:
        st.markdown('<div class="panel-title">Problem Workspace</div>', unsafe_allow_html=True)
        template_name = st.selectbox("Start from a template", list(PROBLEM_TEMPLATES), label_visibility="collapsed")
        if st.button("Load template", use_container_width=True):
            st.session_state.active_problem_text = PROBLEM_TEMPLATES[template_name]
        problem_text = st.text_area(
            "Paste the complete problem statement",
            key="active_problem_text",
            height=430,
            label_visibility="collapsed",
        )
        token_estimate = estimate_tokens(problem_text)
        status = "will be compressed before Groq call" if compress_prompts and token_estimate > prompt_budget else "fits current prompt budget"
        st.caption(f"Estimated problem tokens: {token_estimate} / {prompt_budget} - {status}")
        render_problem_approaches(
            problem_text,
            selected_model,
            max_output_tokens,
            prompt_budget,
            compress_prompts,
        )
        run = st.button("Run Debate", use_container_width=True, type="primary")

    with right:
        st.markdown('<div class="panel-title">Live Verdict</div>', unsafe_allow_html=True)
        result_slot = st.empty()
        summary_slot = st.empty()
        result_slot.info("Paste a problem and start the debate. Everything else is automatic.")

    if run:
        try:
            provider = make_provider(
                selected_model,
                max_output_tokens=max_output_tokens,
                prompt_budget=prompt_budget,
                compress_prompts=compress_prompts,
            )
            problem = problem_from_text(problem_text)
        except Exception as exc:
            result_slot.error(str(exc))
            return

        with right:
            render_problem_digest(problem)

        progress = st.progress(0, text="CoderAgent is drafting the first solution...")
        started = time.perf_counter()
        try:
            result = DebateOrchestrator(provider, max_rounds=max_rounds, timeout_seconds=timeout).solve(problem)
        except Exception as exc:
            progress.empty()
            result_slot.error(f"Debate failed: {exc}")
            return

        elapsed = time.perf_counter() - started
        st.session_state.last_result = result
        st.session_state.last_elapsed = elapsed
        st.session_state.last_problem = problem
        st.session_state.custom_run_result = None
        st.session_state.custom_batch_results = []
        st.session_state.solution_explanation = ""
        st.session_state.problem_approaches = ""
        add_history_entry(problem, result, elapsed)
        progress.progress(100, text="Debate complete")
        render_result(result_slot, summary_slot, result, elapsed)
        render_rounds(result)
        render_solution_tools(
            result,
            problem,
            selected_model,
            max_output_tokens,
            prompt_budget,
            compress_prompts,
        )
    elif st.session_state.last_result is not None:
        with right:
            if st.session_state.last_problem is not None:
                render_problem_digest(st.session_state.last_problem)
        render_result(result_slot, summary_slot, st.session_state.last_result, st.session_state.last_elapsed or 0.0)
        render_rounds(st.session_state.last_result)
        render_solution_tools(
            st.session_state.last_result,
            st.session_state.last_problem,
            selected_model,
            max_output_tokens,
            prompt_budget,
            compress_prompts,
        )


def make_provider(
    model: str,
    max_output_tokens: int = 1024,
    prompt_budget: int = 4200,
    compress_prompts: bool = True,
):
    api_key, env_model, base_url = groq_config()
    model = model or env_model
    if not api_key or "PASTE_YOUR" in api_key:
        raise ValueError("Open `.env` and replace `PASTE_YOUR_GROQ_API_KEY_HERE` with your real Groq API key.")
    if not model:
        raise ValueError("Set `GROQ_MODEL=llama-3.1-8b-instant` in `.env`.")
    return ChatCompletionProvider(
        api_key=api_key,
        model=model,
        base_url=base_url,
        max_tokens=max_output_tokens,
        prompt_token_budget=prompt_budget,
        compress_prompts=compress_prompts,
    )


def render_problem_digest(problem) -> None:
    st.markdown('<div class="metric-grid">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Detected title", problem.title[:32])
    c2.metric("Sample tests", len(problem.samples))
    c3.metric("Characters", len(problem.statement))
    st.markdown("</div>", unsafe_allow_html=True)


def render_result(result_slot, summary_slot, result: DebateResult, elapsed: float) -> None:
    if result.verdict == Verdict.ACCEPTED:
        result_slot.success("Accepted. The judge passed every generated test.")
    else:
        result_slot.warning(f"Stopped with verdict: {result.verdict.value}")
    passed = sum(1 for round_report in result.rounds for item in round_report.results if item.verdict == Verdict.ACCEPTED)
    total = sum(len(round_report.results) for round_report in result.rounds)
    summary_slot.markdown(
        f"""
        <div class="score-card">
          <div><span>Rounds</span><strong>{len(result.rounds)}</strong></div>
          <div><span>Tests Passed</span><strong>{passed}/{total}</strong></div>
          <div><span>Elapsed</span><strong>{elapsed:.1f}s</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_rounds(result: DebateResult) -> None:
    st.markdown("## Debate Timeline")
    for report in result.rounds:
        accepted = sum(1 for item in report.results if item.verdict == Verdict.ACCEPTED)
        with st.expander(f"Round {report.round_number} / {accepted}/{len(report.results)} tests passed", expanded=True):
            st.markdown("**Judge feedback**")
            st.code(report.judge_feedback, language="text")
            rows = [
                {
                    "test": item.test.name,
                    "verdict": item.verdict.value,
                    "expected": item.test.expected.strip(),
                    "actual": item.actual.strip(),
                    "time_ms": round(item.elapsed_ms, 2),
                }
                for item in report.results
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)


def render_problem_approaches(
    problem_text: str,
    selected_model: str,
    max_output_tokens: int,
    prompt_budget: int,
    compress_prompts: bool,
) -> None:
    with st.expander("LeetCode-style approaches", expanded=False):
        st.caption("Generate brute force, better, and optimal ideas before running the full debate.")
        if st.button("Generate approaches", use_container_width=True):
            try:
                problem = problem_from_text(problem_text)
                provider = make_provider(
                    selected_model,
                    max_output_tokens=max(max_output_tokens, 1200),
                    prompt_budget=prompt_budget,
                    compress_prompts=compress_prompts,
                )
                st.session_state.problem_approaches = provider.explain_approaches(problem)
            except Exception as exc:
                st.session_state.problem_approaches = f"Approach generation failed: {exc}"

        if st.session_state.problem_approaches:
            st.markdown(st.session_state.problem_approaches)


def render_solution_tools(
    result: DebateResult,
    problem,
    selected_model: str,
    max_output_tokens: int,
    prompt_budget: int,
    compress_prompts: bool,
) -> None:
    st.markdown("## Final Solution")
    solution_code = st.text_area(
        "Editable solution",
        value=result.final_code,
        height=360,
        key=f"editable_solution_{len(result.rounds)}_{hash(result.final_code)}",
    )
    Path("solution.py").write_text(solution_code.rstrip() + "\n", encoding="utf-8")

    tool_tabs = st.tabs(["Run", "Explain", "Export"])

    with tool_tabs[0]:
        custom_input = st.text_area("Custom input", height=140, key="custom_input")
        custom_expected = st.text_area("Expected output (optional)", height=90, key="custom_expected")
        if st.button("Execute custom input", use_container_width=True, key="execute_custom_input"):
            sandbox = PythonSandbox()
            case = TestCase(stdin=custom_input, expected=custom_expected, name="custom")
            st.session_state.custom_run_result = sandbox.run_case(solution_code, case)

        run_result = st.session_state.get("custom_run_result")
        if run_result:
            if run_result.error:
                st.error(run_result.error)
            else:
                if custom_expected:
                    if run_result.verdict == Verdict.ACCEPTED:
                        st.success("Custom test accepted.")
                    else:
                        st.warning(f"Custom test verdict: {run_result.verdict.value}")
                st.caption(f"Finished in {run_result.elapsed_ms:.1f} ms")
                st.code(run_result.actual or "(no output)", language="text")

        st.markdown("### Multiple Custom Tests")
        rows = st.data_editor(
            st.session_state.get(
                "custom_test_rows",
                [{"name": "case_1", "stdin": "", "expected": ""}],
            ),
            num_rows="dynamic",
            use_container_width=True,
            key="custom_test_rows_editor",
        )
        st.session_state.custom_test_rows = rows
        if st.button("Run all custom tests", use_container_width=True):
            sandbox = PythonSandbox()
            batch_results = []
            for index, row in enumerate(rows, start=1):
                stdin = str(row.get("stdin", ""))
                expected = str(row.get("expected", ""))
                if not stdin and not expected:
                    continue
                name = str(row.get("name") or f"case_{index}")
                batch_results.append(sandbox.run_case(solution_code, TestCase(stdin=stdin, expected=expected, name=name)))
            st.session_state.custom_batch_results = batch_results

        if st.session_state.custom_batch_results:
            st.dataframe(
                [
                    {
                        "test": item.test.name,
                        "verdict": item.verdict.value,
                        "expected": item.test.expected.strip(),
                        "actual": item.actual.strip(),
                        "time_ms": round(item.elapsed_ms, 2),
                    }
                    for item in st.session_state.custom_batch_results
                ],
                use_container_width=True,
                hide_index=True,
            )

    with tool_tabs[1]:
        if st.button("Explain final solution", use_container_width=True):
            if problem is None:
                st.error("No problem is available to explain against.")
            else:
                try:
                    provider = make_provider(
                        selected_model,
                        max_output_tokens=max_output_tokens,
                        prompt_budget=prompt_budget,
                        compress_prompts=compress_prompts,
                    )
                    st.session_state.solution_explanation = provider.explain_solution(problem, solution_code)
                except Exception as exc:
                    st.session_state.solution_explanation = f"Explanation failed: {exc}"
        if st.session_state.solution_explanation:
            st.markdown(st.session_state.solution_explanation)

    with tool_tabs[2]:
        report = build_markdown_report(problem, result, solution_code, st.session_state.solution_explanation)
        pdf_report = build_pdf_report(report)
        st.download_button(
            "Download solution.py",
            solution_code.rstrip() + "\n",
            file_name="solution.py",
            mime="text/x-python",
            use_container_width=True,
        )
        st.download_button(
            "Download Markdown report",
            report,
            file_name="debate_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.download_button(
            "Download PDF report",
            pdf_report,
            file_name="debate_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


def add_history_entry(problem, result: DebateResult, elapsed: float) -> None:
    passed = sum(1 for report in result.rounds for item in report.results if item.verdict == Verdict.ACCEPTED)
    total = sum(len(report.results) for report in result.rounds)
    entry = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "title": problem.title,
        "verdict": result.verdict.value,
        "rounds": len(result.rounds),
        "tests": f"{passed}/{total}",
        "elapsed": round(elapsed, 1),
    }
    st.session_state.session_history = [entry, *st.session_state.session_history[:24]]


def render_history_sidebar() -> None:
    history = st.session_state.get("session_history", [])
    st.markdown("### Session History")
    if not history:
        st.caption("Completed debates will appear here.")
        return
    st.dataframe(history, use_container_width=True, hide_index=True)
    st.download_button(
        "Download history JSON",
        json.dumps(history, indent=2),
        file_name="debate_history.json",
        mime="application/json",
        use_container_width=True,
    )


def build_markdown_report(problem, result: DebateResult, solution_code: str, explanation: str = "") -> str:
    title = problem.title if problem else "Coding Problem"
    lines = [
        f"# {title}",
        "",
        f"- Verdict: `{result.verdict.value}`",
        f"- Rounds: `{len(result.rounds)}`",
        "",
        "## Debate Summary",
        "",
    ]
    for report in result.rounds:
        accepted = sum(1 for item in report.results if item.verdict == Verdict.ACCEPTED)
        lines.extend(
            [
                f"### Round {report.round_number}",
                "",
                f"Passed `{accepted}/{len(report.results)}` tests.",
                "",
                "Judge feedback:",
                "",
                "```text",
                report.judge_feedback,
                "```",
                "",
            ]
        )

    if explanation:
        lines.extend(["## Explanation", "", explanation, ""])

    lines.extend(["## Final Code", "", "```python", solution_code.rstrip(), "```", ""])
    return "\n".join(lines)


def build_pdf_report(markdown_text: str) -> bytes:
    text_lines = []
    for raw_line in markdown_text.replace("`", "").splitlines():
        if raw_line.startswith("# "):
            raw_line = raw_line[2:].upper()
        elif raw_line.startswith("## "):
            raw_line = raw_line[3:]
        elif raw_line.startswith("### "):
            raw_line = raw_line[4:]
        text_lines.extend(_wrap_pdf_line(raw_line, 96) or [""])

    pages = [text_lines[index : index + 48] for index in range(0, len(text_lines), 48)] or [["Debate report"]]
    objects = ["<< /Type /Catalog /Pages 2 0 R >>"]
    page_refs = []
    content_refs = []
    next_obj = 3
    for page_lines in pages:
        page_obj = next_obj
        content_obj = next_obj + 1
        next_obj += 2
        page_refs.append(f"{page_obj} 0 R")
        content_refs.append((content_obj, page_lines))
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> /Contents {content_obj} 0 R >>")
        objects.append("")

    objects.insert(1, f"<< /Type /Pages /Kids [{' '.join(page_refs)}] /Count {len(page_refs)} >>")
    for content_obj, page_lines in content_refs:
        stream = _pdf_text_stream(page_lines)
        objects[content_obj - 1] = f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"

    pdf = ["%PDF-1.4\n"]
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(sum(len(part.encode("latin-1", errors="replace")) for part in pdf))
        pdf.append(f"{index} 0 obj\n{obj}\nendobj\n")
    xref_offset = sum(len(part.encode("latin-1", errors="replace")) for part in pdf)
    pdf.append(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.append(f"{offset:010d} 00000 n \n")
    pdf.append(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n")
    return "".join(pdf).encode("latin-1", errors="replace")


def _wrap_pdf_line(text: str, width: int) -> list[str]:
    if len(text) <= width:
        return [text]
    words = text.split()
    lines = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def _pdf_text_stream(lines: list[str]) -> str:
    commands = ["BT", "/F1 10 Tf", "50 750 Td", "14 TL"]
    for line in lines:
        commands.append(f"({_escape_pdf_text(line)}) Tj")
        commands.append("T*")
    commands.append("ET")
    return "\n".join(commands)


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
          background:
            linear-gradient(135deg, #101820 0%, #17221f 42%, #251f18 100%);
          color: #f8fafc;
        }
        [data-testid="stSidebar"] {
          background: rgba(15, 23, 42, .92);
          border-right: 1px solid rgba(148, 163, 184, .22);
        }
        .topbar {
          display: flex;
          justify-content: space-between;
          align-items: end;
          gap: 20px;
          padding: 22px 0 18px;
          border-bottom: 1px solid rgba(148, 163, 184, .22);
          margin-bottom: 20px;
        }
        .eyebrow {
          margin: 0 0 6px;
          color: #7dd3fc;
          font-size: 13px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0;
        }
        h1 {
          margin: 0;
          color: #f8fafc;
          font-size: 46px;
          line-height: 1.03;
          letter-spacing: 0;
        }
        .status-pill {
          color: #d9f99d;
          border: 1px solid rgba(217, 249, 157, .38);
          background: rgba(63, 98, 18, .28);
          padding: 10px 14px;
          border-radius: 8px;
          font-weight: 700;
          white-space: nowrap;
        }
        .panel-title {
          color: #e2e8f0;
          font-size: 18px;
          font-weight: 800;
          margin: 4px 0 10px;
        }
        textarea {
          border-radius: 8px !important;
          border: 1px solid rgba(148, 163, 184, .32) !important;
          background: rgba(15, 23, 42, .74) !important;
          color: #f8fafc !important;
          font-family: Consolas, monospace !important;
        }
        .stButton > button {
          border-radius: 8px;
          min-height: 46px;
          font-weight: 800;
        }
        .score-card {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 10px;
          margin-top: 14px;
        }
        .score-card div {
          border: 1px solid rgba(148, 163, 184, .22);
          background: rgba(15, 23, 42, .62);
          border-radius: 8px;
          padding: 14px;
        }
        .score-card span {
          display: block;
          color: #94a3b8;
          font-size: 13px;
          margin-bottom: 6px;
        }
        .score-card strong {
          color: #f8fafc;
          font-size: 24px;
        }
        .stDataFrame {
          border: 1px solid rgba(148, 163, 184, .22);
          border-radius: 8px;
          overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
