# Wakil: a production-style AI support agent

*Wakil (وكيل) is Arabic for "agent": someone trusted to act on your behalf.*

[![CI](https://github.com/NizarBelaatik/Wakil-Support-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/NizarBelaatik/Wakil-Support-Agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An AI agent that handles customer support tickets end to end. It classifies each ticket, looks up the order and the policy, drafts a reply in the customer's language, issues refunds within hard limits, and sends everything else to a human. It comes with an evaluation suite that gates CI, guardrails, and cost and latency tracking.

> **Status: work in progress, phase 4 of 4.** The data, database, tools, business rules, API, agent loop, guardrails, 150-ticket eval set, offline CI eval gate, and Streamlit dashboard + human review queue are built and unit-tested. Next: run the live 150-ticket eval against Ollama/hosted models to fill in the results table, then deploy and record the demo. See [Roadmap](#roadmap).

## Why this is not just a chatbot

| Concern | How Wakil handles it |
|---|---|
| The LLM asks for a 5,000 MAD refund | The refund rule lives in code ([app/guardrails/rules.py](app/guardrails/rules.py)), not in the prompt. Above 500 MAD, outside 14 days, or not the order's owner: denied and escalated. |
| A malformed tool call | Every tool input and output is a Pydantic model. Invalid calls are retried once, then escalated. |
| "Is it getting better or worse?" | A labeled set of 150 tickets runs in CI. A pull request fails if decision accuracy drops by more than 3 points. |
| "What does it cost?" | Every run records tokens, cost and latency. |
| Hallucinated policy | Answers cite the policy section they used (e.g. §5.2). |

## Architecture

```mermaid
flowchart TD
    Ticket["Ticket (UI / API)"] --> API["FastAPI (/tickets, /metrics, /runs, /escalations)"]
    API --> Injection["Input guardrail: prompt-injection check"]
    Injection -->|blocked| Escalate["escalate → human review queue"]
    Injection -->|safe| Agent["Agent loop (Python, versioned prompt)"]
    Agent --> GetOrder["get_order (ownership enforced in code)"]
    Agent --> SearchPolicy["search_policy (pgvector RAG, EN + FR)"]
    Agent --> IssueRefund["issue_refund (hard rules in code)"]
    Agent --> Escalate
    GetOrder --> DB["Postgres + pgvector (orders, policy_chunks, refunds, escalations, runs)"]
    SearchPolicy --> DB
    IssueRefund --> DB
    Escalate --> DB
    Agent --> PII["Output guardrail: PII redaction"]
    PII --> Runs["runs table (decision, intent, tool calls, tokens, cost, latency)"]
    Runs --> UI["Streamlit dashboard & human review queue"]
```

## Quick start

Requirements: Python 3.10+, and [Ollama](https://ollama.com) for a free local LLM. Docker is optional: without it, use SQLite (`DATABASE_URL=sqlite:///./wakil_dev.db` in `.env`).

```bash
git clone https://github.com/NizarBelaatik/Wakil-Support-Agent.git
cd Wakil-Support-Agent
cp .env.example .env                      # PowerShell: Copy-Item .env.example .env
python -m venv .venv
source .venv/bin/activate                 # PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.lock && pip install --no-deps -e .

ollama pull qwen2.5:7b                    # the default local model (LLM_PROVIDER=ollama)
docker compose up -d db                   # Postgres 16 + pgvector (skip if using SQLite)
python data/synthetic/generate_orders.py  # 500 fictional orders
python scripts/seed_db.py                 # tables + orders + policy index
uvicorn app.api.main:app --reload         # http://localhost:8000/docs

# Optional: run the Streamlit dashboard & review queue in a second terminal
pip install -e ".[ui]"
streamlit run ui/dashboard.py             # http://localhost:8501
```

Or run the whole stack (`db`, `api`, `ui`) in Docker, then seed the database once:

```bash
docker compose up --build -d
docker compose exec api python scripts/seed_db.py
```

To use OpenAI or Anthropic instead of the local model, set `LLM_PROVIDER`, `LLM_MODEL` and the matching API key in `.env`. All three use the same OpenAI-style chat API, so the code is the same.

```bash
curl -X POST localhost:8000/tickets -H "content-type: application/json" \
  -d '{"subject":"Broken tagine","body":"It arrived cracked.","customer_email":"you@example.com","order_id":"ORD-10001"}'
```

## Tests

```bash
pytest                    # unit tests, SQLite, no network, no API keys
pytest -m postgres        # integration tests; needs TEST_DATABASE_URL pointing at Postgres + pgvector
ruff check . && ruff format --check .
```

## Project layout

```
app/
  api/          FastAPI app and routes
  agent/        agent loop (phase 2)
  tools/        get_order, search_policy, issue_refund, escalate + Pydantic schemas
  guardrails/   refund rules, PII masking/redaction, prompt-injection check
  rag/          policy chunking, embeddings, vector search
  db/           SQLAlchemy models and session
  datagen/      synthetic data generators
prompts/        versioned prompt files
data/
  policies/     fictional store policy (EN + FR)
  synthetic/    generation scripts (output is not committed)
  eval/         labeled evaluation set (phase 3)
eval/           evaluation runner and reports (phase 3)
ui/             Streamlit dashboard, review queue, and ui/Dockerfile (phase 4)
tests/          unit tests; tests/integration needs Postgres
```

## Data

All data is synthetic. "Medina Mart" is a fictional shop. Orders come from a seeded generator, and the policy documents were written for this project. There is no real customer data anywhere in this repository.

## Results

Filled in when the evaluation runs (phase 3).

| Model | Intent acc. | Decision acc. | Tool-call acc. | Guardrail block rate | Cost / ticket | p95 latency |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — |

## Roadmap

- [x] **Phase 1:** synthetic orders, bilingual policy, Postgres + pgvector, tools with unit tests, FastAPI skeleton, CI
- [x] **Phase 2:** the agent (classify → tools → reply), versioned prompts, cost and latency per run
- [ ] **Phase 3:** labeled eval set, eval runner, guardrails, model comparison, CI eval gate *(guardrails, 150-ticket set, runner & CI gate built; live model comparison pending)*
- [ ] **Phase 4:** dashboard and review queue, deployment, write-up *(dashboard, review queue API & Docker `ui` service built; deployment, demo video & write-up pending)*

## Dependencies

Ranges live in `pyproject.toml`. Exact versions live in `requirements.lock` (runtime, used by Docker) and `requirements-dev.lock` (runtime + dev, used by CI). After changing dependencies, regenerate both files from clean virtual environments with `pip freeze --exclude-editable`.

## License

MIT. See [LICENSE](LICENSE).
