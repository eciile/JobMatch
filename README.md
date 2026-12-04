# JobMatch — Modular AI Job Search Assistant

[![CI](https://github.com/eciile/JobMatch/actions/workflows/ci.yml/badge.svg)](https://github.com/eciile/JobMatch/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent_Orchestration-1C3C3C)
![LiteLLM](https://img.shields.io/badge/LiteLLM-LLM_Gateway-7952B3)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB)
![NVIDIA](https://img.shields.io/badge/NVIDIA-GPU-76B900)

JobMatch is a personal project I built to automate parts of my job search: importing job advertisements, extracting requirements, comparing them against my profile and tracking applications.

The project has evolved into a full-stack AI application with a modular inference layer, a LangGraph-based assistant and a LiteLLM Gateway supporting multi-model routing and automatic fallback.

LLMs handle information extraction, natural-language interaction and tool selection, while matching scores are computed using deterministic Python logic to keep results explainable.

Inference runs locally using containerized Ollama and GPU acceleration, without requiring paid external LLM APIs.

## Technical Highlights

| Capability | Implementation |
|---|---|
| Full-stack application | React, TypeScript, FastAPI and SQLite |
| Intelligent extraction | ATS adapters, JSON-LD and LLM-powered HTML extraction |
| Explainable matching | Deterministic scoring of skills, location and employment preferences |
| Modular inference | Provider-independent protocols, adapters and configurable factories |
| Agentic AI | LangGraph orchestration with five read-only business tools |
| LLM Gateway | LiteLLM with model routing and automatic fallback validated through fault injection |
| Agent evaluation | Automated task completion improved from 80% to 100% on a ten-scenario benchmark using direct Ollama inference |
| GPU inference | 100% GPU offloading and observed generation throughput of 90.84 tokens/s during a single extraction request |
| Software quality | 128 passing backend tests, frontend testing and GitHub Actions CI |
| Deployment | Docker Compose, automated migrations, model provisioning and persistent storage |

## Application Preview

### Dashboard

Overview of saved jobs, application statuses, follow-ups and recent activity.

![JobMatch dashboard](docs/images/dashboard.png)

### Explainable Job Matching

Comparison of extracted job requirements against a candidate profile, highlighting matching skills, missing requirements and the overall compatibility score.

![JobMatch matching results](docs/images/job-matching.png)

*Screenshots use a fictional candidate profile, publicly available job advertisements and simulated application statuses. JobMatch is not affiliated with the companies shown.*

## Features

- **Intelligent job extraction:** Greenhouse, Lever, JSON-LD and generic HTML extraction with LLM-powered normalization.
- **Explainable matching:** deterministic scoring of skills, location and employment preferences.
- **Candidate profile management:** skills, languages, geographic preferences and commute constraints.
- **Application tracking:** application statuses, follow-ups, employer responses, event history and possible ghosting assessment.
- **Agentic AI assistant:** natural-language interaction with saved jobs, candidate profiles, matching scores and application tracking through the REST API.
- **Controlled tool execution:** dynamic tool selection, argument validation, identifier checks and bounded agent workflows.
- **LLM Gateway:** OpenAI-compatible inference API with model routing, authentication, automatic fallback and response metadata.
- **Local GPU inference:** structured and conversational LLM generation through containerized Ollama.
- **Reproducible deployment:** Docker Compose orchestration with automated migrations and primary-model provisioning.

## Quick Start

### Prerequisites

- Docker and Docker Compose.
- Compatible NVIDIA GPU and drivers.
- GPU-enabled Docker environment.
- On Windows: Docker Desktop with WSL2.

### Standard Deployment

```bash
git clone https://github.com/eciile/JobMatch.git
cd JobMatch
docker compose up -d --build
```

The deployment automatically initializes the database and provisions the configured primary LLM.

The first startup may require downloading the model.

| Service | Address |
|---|---|
| Web application | http://localhost:8080 |
| REST API | http://localhost:8001 |
| Swagger documentation | http://localhost:8001/docs |
| Health endpoint | http://localhost:8080/api/health |

The conversational assistant uses the direct Ollama provider by default.

### Optional LLM Gateway

Generate a local authentication key:

```bash
export LITELLM_MASTER_KEY="sk-$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
```

With the standard deployment running, download the fallback model:

```bash
docker compose exec ollama ollama pull qwen2.5:3b
```

Enable the gateway:

```bash
docker compose \
    -f compose.yaml \
    -f compose.gateway.yaml \
    up -d --build
```

Verify gateway availability:

```bash
curl -fsS http://localhost:4000/health/liveliness
```

The gateway is available at `http://localhost:4000`.

This configuration routes conversational inference through LiteLLM while preserving the original structured extraction pipeline.

Keep the authentication key private and do not commit it to version control.

### Try the AI Assistant

The assistant is available through Swagger or the REST API at `POST /assistant/chat`.

```bash
curl -X POST http://localhost:8001/assistant/chat \
    -H "Content-Type: application/json" \
    -d '{"message": "List my saved jobs."}'
```

Example requests:

- `List my saved jobs.`
- `What technical skills are listed in my profile?`
- `Calculate my matching score for job 1.`
- `Which applications require a follow-up?`

A selected job can also be supplied explicitly:

```json
{
  "message": "Am I a good match for this job?",
  "selected_job_id": 1,
  "required_match": true
}
```

Matching requests require a stored candidate profile and an existing job.

The API returns generated explanations separately from authoritative business results. Successful matching calculations remain available even if the agent reaches its execution limit.

### Stop the Application

For the standard deployment:

```bash
docker compose down
```

For the gateway-enabled deployment:

```bash
docker compose \
    -f compose.yaml \
    -f compose.gateway.yaml \
    down
```

Persistent database and model volumes are preserved.

See the [Deployment Guide](docs/deployment.md) for additional configuration, verification and storage management.

## Architecture

```mermaid
flowchart TD
    U[Browser] --> F[React / Nginx]
    F -->|REST API| B[FastAPI Backend]
    C[API Client / Swagger] --> B

    B --> E[Job Extraction]
    B --> J[Deterministic Matching]
    B --> T[Application Tracking]
    B --> A[LangGraph Agent]

    A --> S[Read-only Business Tools]
    S --> J
    S --> T
    S --> D[(SQLite Volume)]

    A --> CP[Conversational Provider Interface]
    CP --> GW[LiteLLM Gateway]
    CP --> OC[Ollama Chat Adapter]

    GW -->|Primary or Fallback| L[Ollama Inference Server]
    OC --> L

    E --> P[Structured Provider Interface]
    P --> O[Ollama Extraction Adapter]
    O --> L

    L --> G[NVIDIA GPU]
    L --> M[(Model Volume)]

    E --> D
    J --> D
    T --> D

    AM[Alembic Migration Service] --> D
    I[Model Initialization Service] --> L
```

The application is organized into independently managed services. The backend, gateway and inference server communicate through an internal Docker network.

### Agent Orchestration

The LangGraph assistant coordinates model inference, tool selection, validation, business operations and response generation.

It exposes five read-only tools that reuse existing application logic.

| Tool | Purpose |
|---|---|
| `get_candidate_profile` | Retrieve candidate skills and preferences |
| `list_saved_jobs` | Discover saved job opportunities |
| `get_job_details` | Retrieve structured job requirements |
| `calculate_match` | Execute the deterministic matching algorithm |
| `get_due_followups` | Identify applications requiring follow-up |

Execution safeguards include:

- An explicit tool allowlist and strict argument validation.
- Job identifier provenance checks and duplicate-call prevention.
- A maximum of five model calls and eight tool calls per request.
- Bounded corrective execution when required matching operations are missing.
- Preservation of successful business results when execution limits are reached.

The LLM selects and invokes tools but does not calculate matching scores itself.

### Modular Inference

The inference layer separates structured generation from conversational inference through provider-independent Python protocols, dependency injection, adapter implementations and configuration-based factories.

| Inference Provider | Structured Extraction | Conversational Inference |
|---|---|---|
| Direct Ollama | Implemented and GPU-validated | Implemented and GPU-validated |
| LiteLLM Gateway | Not integrated | Implemented and validated with local models |
| Standalone llama.cpp | Planned | Not implemented |
| vLLM | Planned | Not implemented |

This separation enables the assistant to use direct local inference or gateway-based inference without changing the agent orchestration or business logic.

See [Inference Architecture](docs/inference-architecture.md) for the original structured inference design.

### LLM Gateway

LiteLLM runs as an optional independent service exposing an OpenAI-compatible inference API.

| Model Alias | Model | Role |
|---|---|---|
| `jobmatch-primary` | Qwen3 4B Instruct Q4_K_M | Primary |
| `jobmatch-fallback` | Qwen2.5 3B | Fallback |

The gateway supports logical model aliases, authentication, automatic fallback and inference metadata, including serving-model identifiers, token usage and response duration.

## Technology Stack

| Layer | Technologies |
|---|---|
| Backend | Python, FastAPI, Pydantic |
| Frontend | React, TypeScript, Vite |
| Agent orchestration | LangGraph |
| LLM Gateway | LiteLLM, OpenAI-compatible API |
| AI inference | Ollama, Qwen3, Qwen2.5 |
| Database | SQLite, SQLAlchemy, Alembic |
| Infrastructure | Docker, Docker Compose, Nginx, Linux, WSL2 |
| GPU | NVIDIA GPU acceleration |
| Web extraction | HTTPX, Beautiful Soup, Trafilatura |
| Testing | pytest, Vitest |
| Code quality | Ruff, ESLint |
| CI | GitHub Actions |

## Evaluation and Performance

JobMatch includes separate evaluation workflows for structured LLM extraction and agentic task execution.

### Structured LLM Extraction

The extraction evaluation framework measures:

- Micro-averaged precision, recall and F1-score.
- Per-category extraction performance.
- Extraction success and exact match rates.
- End-to-end latency.

#### Validated GPU Configuration

| Parameter | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 — 8 GB |
| Model | Qwen3 4B Instruct Q4_K_M |
| Context window | 8192 tokens |
| GPU offloading | 100% |
| Reported loaded model size | 3.9 GB |
| Observed generation throughput | 90.84 tokens/s |

Throughput was measured during a single containerized extraction inference request and does not constitute a controlled comparative benchmark.

See [LLM Evaluation](evaluation/README.md) for methodology, results and limitations.

### Agentic AI Evaluation

The assistant was evaluated on ten scenarios covering profile retrieval, explicit matching, French-language requests, job discovery, job comparison, application follow-ups, multiple objectives, ambiguous requests, nonexistent jobs and selected-job context.

| Configuration | Automated Task Completion | Mean Latency |
|---|---:|---:|
| Qwen3 4B — Initial agent | 8/10 (80%) | 3.97 s |
| Qwen3 4B — Corrective agent | 10/10 (100%) | 6.11 s |
| Qwen3 4B — LiteLLM Gateway | 9/10 (90%) | 5.45 s |
| Qwen2.5 3B — LiteLLM Gateway | 9/10 (90%) | 3.44 s |

Introducing bounded corrective execution improved automated task completion from 80% to 100% in the direct Ollama configuration.

Both models demonstrated structured tool-calling capabilities through the LiteLLM Gateway.

The gateway evaluations identified two failure cases:

- Qwen3 reached the execution limit after calculating a valid matching score but before generating its final explanation.
- Qwen2.5 attempted to use an unverified job identifier during an ambiguous request. The identifier-provenance safeguard rejected the operation.

These results represent individual evaluation runs on a small synthetic dataset. Automated task completion measures workflow execution, not general-purpose factual accuracy. Differences in inference settings and model-loading state limit direct performance comparisons.

Evaluation scripts and reports are available in the [evaluation directory](evaluation/).

### Gateway Resilience

Automatic fallback was tested through fault injection by deliberately configuring an unavailable primary-model endpoint.

| Metric | Observed Result |
|---|---|
| Requested model | `jobmatch-primary` |
| Serving deployment | `qwen25-fallback` |
| HTTP status | 200 OK |
| Automatic fallback attempts | 1 |
| Retry attempts | 0 |
| Response duration | 6.84 s |

The serving-model identity and fallback attempt count were verified using LiteLLM response headers.

The experiment validates automatic model fallback for text generation.

## Testing and Software Quality

The project includes backend and frontend automated tests, static analysis and continuous integration.

### Backend

The backend test suite grew from 81 to 128 passing tests during the agentic extension.

| Development Stage | Cumulative Tests |
|---|---:|
| Original backend | 81 |
| Read-only business tools | 95 |
| LangGraph orchestration | 108 |
| LiteLLM adapter | 113 |
| Assistant API integration | 128 |

Tests cover extraction, URL security, deterministic matching, profile management, application tracking, tool validation, agent orchestration, provider failures and API integration.

Automated agent tests use mocked inference. Live model evaluation is performed separately.

```bash
python -m pytest -q
python -m ruff check app tests evaluation
python -m ruff format --check app tests evaluation
```

### Frontend

```bash
cd frontend
npm run lint
npm run test
npm run build
```

GitHub Actions provides continuous integration for application changes.

## Project Structure

```text
JobMatch/
├── app/
│   ├── agents/           # Agent graph, state, prompts and tools
│   ├── inference/        # Provider protocols, adapters and factories
│   ├── services/         # Extraction and business logic
│   ├── assistant_api.py  # Conversational assistant endpoint
│   ├── config.py
│   ├── database.py
│   ├── main.py
│   ├── models.py
│   └── schemas.py
├── gateway/              # LiteLLM configuration
├── frontend/             # React application and Nginx
├── migrations/           # Alembic database migrations
├── evaluation/           # Evaluation scripts and results
├── tests/                # Backend regression and integration tests
├── docs/                 # Technical documentation
├── .github/workflows/    # Continuous integration
├── .dockerignore
├── Dockerfile
├── compose.yaml
├── compose.gateway.yaml  # Optional LLM Gateway deployment
├── .env.example
└── README.md
```

## Design Principles

- **Separation of concerns:** business logic remains independent of inference infrastructure.
- **Explainable decisions:** matching scores are computed by deterministic Python logic, with explicit scoring breakdowns.
- **Controlled autonomy:** agent actions are restricted to validated, read-only tools and bounded execution.
- **Local-first AI:** inference does not require paid external LLM APIs.
- **Security:** URL validation, non-root backend execution, restricted build contexts, gateway authentication and loopback-only published application ports.
- **Evidence before inference:** application events remain objective; possible ghosting is computed separately.

Missing job information is excluded from scoring rather than automatically penalizing the candidate.

## Current Limitations

- Extraction quality depends on model capabilities and available source-page content, particularly for JavaScript-rendered advertisements.
- Skill and employment-type matching rely on normalization and explicit comparison rules rather than semantic understanding.
- Evaluation datasets are small, and successful tool execution does not guarantee factual accuracy in generated explanations.
- The conversational assistant is stateless, read-only and currently accessible through the REST API.
- The deployment targets local, single-user operation. Both models share one inference server and GPU, and automatic fallback has only been validated for text generation.

## Roadmap

- Frontend conversational assistant interface.
- Expanded agent evaluation and factual consistency checks.
- Unified gateway integration for structured and conversational inference.
- Additional inference providers, including llama.cpp and vLLM.
- Hugging Face model provisioning and comparative inference benchmarking.
- Semantic skill matching and application-history analytics.
- Automated container validation and maintenance.

## Documentation

- [Containerized Deployment](docs/deployment.md)
- [Modular Inference Architecture](docs/inference-architecture.md)
- [LLM Evaluation](evaluation/README.md)
- [Agent Evaluation Scripts and Results](evaluation/)
- [Native Development](docs/development.md)
- [API Reference](docs/api.md)

## Author

[GitHub](https://github.com/eciile)