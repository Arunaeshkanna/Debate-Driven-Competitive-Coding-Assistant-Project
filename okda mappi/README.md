# Debate-Driven Competitive Coding Assistant

This project implements a dynamic Groq-powered three-agent coding loop:

- `CoderAgent` writes a Python `solve(input_data: str) -> str` solution.
- `TesterAgent` creates sample and edge-case tests.
- `JudgeAgent` runs the code in a lightweight sandbox, reports failures, and triggers refinement.

The Streamlit app reads Groq settings from `.env`, accepts a full pasted problem statement, and automatically runs the coder/tester/judge loop.

## Streamlit App

```powershell
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Before running, open `.env` and replace the placeholder key:

```env
GROQ_API_KEY=your-real-groq-api-key
GROQ_MODEL=llama-3.1-8b-instant
GROQ_BASE_URL=https://api.groq.com/openai/v1
```

Then paste any full coding problem into the app and click `Run Debate`. The app automatically:

- detects the problem title and sample tests,
- asks the coder agent for a solution,
- asks the tester agent for hidden edge cases,
- asks the judge agent to execute and critique the code,
- refines the solution until it passes or the round limit is reached.

The app also includes productivity tools:

- template starters for arrays, graphs, DP, strings, and simple arithmetic,
- model selection plus short/normal/deep debate modes,
- token estimates and automatic long-prompt compression to avoid Groq request-size failures,
- editable final solution code,
- single and batch custom test execution with optional expected outputs,
- final-solution explanation with complexity analysis,
- downloadable `solution.py`, Markdown report, PDF report, and session history JSON.

No API key or model entry is done inside Streamlit; the UI only reads `.env`.

## Tests

```powershell
python -m unittest discover -s tests
```

## CLI Option

The original command-line runner still works for JSON problem files. It can use the same Groq `.env` config:

```powershell
python -m debate_coding.cli examples/sum_two_numbers.json --provider llm --verbose --out solution.py
```

## Project Layout

- `streamlit_app.py` contains the dynamic UI.
- `debate_coding/dynamic_problem.py` parses pasted problem text.
- `debate_coding/models.py` contains shared dataclasses.
- `debate_coding/agents.py` contains the coder, tester, and judge roles.
- `debate_coding/providers.py` contains offline and LLM providers.
- `debate_coding/sandbox.py` runs candidate code with timeouts.
- `debate_coding/orchestrator.py` coordinates the debate rounds.
- `debate_coding/cli.py` exposes the command-line app.
