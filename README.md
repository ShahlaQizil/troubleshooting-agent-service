# Intelligent Troubleshooting Agent — Deployable RAG Service

A retrieval-augmented troubleshooting agent for an internal IT / equipment
support desk, shipped the way a production system should be: served over HTTP,
containerized, tested, evaluated, and monitored for coverage drift.

A user describes a technical problem in plain language; the service retrieves
the most relevant solutions from a knowledge base and an LLM rephrases the best
one into empathetic, step-by-step guidance — grounded strictly in the knowledge
base so it can never invent steps. When no solution matches confidently, it
escalates to a human instead of guessing.

This is the deployed, observable evolution of a course prototype: it reuses the
same knowledge base, agent persona, logging/error-handling, and evaluation
ideas, and wraps them in a real service boundary.

## Architecture

```
            ┌─────────────┐     ┌──────────────────┐     ┌─────────────────────┐
 problem ─► │  Retrieval  │ ──► │  Agent (augment  │ ──► │  Answer + steps     │
  text      │  (RAG: rank │     │  + generate)     │     │  or escalation      │
            │  KB by      │     │  backend:        │     └─────────────────────┘
            │  symptom    │     │  template /      │
            │  overlap ×  │     │  anthropic /     │
            │  confidence)│     │  transformers    │
            └─────────────┘     └──────────────────┘
                   ▲                     │
          knowledge_base.json            ▼
                              structured JSON logging + drift monitor
```

- **Retrieval** (`app/retrieval.py`) — ranks knowledge-base entries by query/symptom
  token overlap weighted by each entry's base confidence. This is the *retrieve*
  step of RAG: it bounds what the model may say.
- **Agent** (`app/agent.py`) — the *augment + generate* step. The generation
  backend is swappable and every backend is grounded only on the retrieved
  candidates. Backends:
  - `template` — deterministic, no model, no network (default; used in CI)
  - `anthropic` — Claude (`claude-opus-4-8` by default), grounded on the candidates
  - `transformers` — a local instruct model (e.g. `microsoft/Phi-4-mini-instruct`)
  - A configured backend that fails to load or errors at request time **falls
    back to `template`** rather than failing the request.
- **API** (`app/main.py`) — FastAPI service: `/health`, `/diagnose`, `/metrics`.
- **Observability** — structured JSON logs (`app/logging_config.py`) and a
  rolling **coverage-drift monitor** (`monitoring/drift.py`) that flags when
  users start asking about problems the knowledge base does not cover.

## Design decisions

- **RAG, not a fine-tuned model.** The knowledge base is the source of truth;
  swap `app/knowledge_base.json` and behavior changes with no retraining. The
  model rephrases, it does not decide.
- **Grounded generation.** The agent may only recommend retrieved candidates —
  the standard guardrail against hallucinated remediation steps.
- **Honest escalation.** Below a confidence threshold the agent says it doesn't
  know and routes to a human, instead of returning a low-confidence guess.
- **Fails visibly, degrades gracefully.** Every request is logged; backend
  failures fall back instead of 500-ing; bad input is rejected at the schema.
- **Monitored coverage.** A retrieval agent's quiet failure mode is the world
  drifting away from the knowledge base. `no_match_rate` and out-of-vocabulary
  rate make that visible before users feel it.

## Run it

```bash
cd troubleshooting-agent-service
pip install -r requirements.txt
uvicorn app.main:app --reload
```

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/diagnose \
  -H "content-type: application/json" \
  -d '{"query": "my wifi keeps disconnecting every few minutes"}'
```

Enable an LLM backend (optional):

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-...
export TROUBLESHOOTER_LLM_BACKEND=anthropic
uvicorn app.main:app
```

### Docker

```bash
docker build -t troubleshooting-agent .
docker run -p 8000:8000 troubleshooting-agent
```

## Test & evaluate

```bash
pytest -q                              # unit + API tests
python eval/evaluate.py --min-top1 0.8 # retrieval quality, gates CI
```

CI (`.github/workflows/ci.yml`) runs both on every push. The evaluation gate
fails the build if top-1 retrieval accuracy drops below 80%, so a change that
quietly degrades retrieval is caught automatically.

Current evaluation: **top-1 90%, top-3 100%** on the labeled set in
`eval/eval_set.json`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `TROUBLESHOOTER_LLM_BACKEND` | `template` | `template` \| `anthropic` \| `transformers` |
| `TROUBLESHOOTER_ANTHROPIC_MODEL` | `claude-opus-4-8` | Claude model id |
| `TROUBLESHOOTER_HF_MODEL` | `microsoft/Phi-4-mini-instruct` | local model id |
| `TROUBLESHOOTER_ESCALATION_THRESHOLD` | `0.15` | min confidence before escalating |
| `TROUBLESHOOTER_LOG_LEVEL` | `INFO` | log level |

## Layout

```
troubleshooting-agent-service/
├── app/
│   ├── main.py             FastAPI service (endpoints, logging, error handling)
│   ├── retrieval.py        RAG retrieval over the knowledge base
│   ├── agent.py            grounded generation, swappable LLM backend
│   ├── schemas.py          request/response models
│   ├── logging_config.py   structured JSON logging
│   └── knowledge_base.json the solutions the agent is grounded on
├── monitoring/drift.py     rolling coverage-drift monitor
├── eval/                   labeled eval set + scoring harness (CI gate)
├── tests/                  unit + API tests
├── Dockerfile
└── .github/workflows/ci.yml
```

> Note: this folder is structured to stand alone as its own repository — when
> published, it becomes the repo root and the CI workflow runs from there.
