# JobMatch — Modular AI Job Search Assistant

[![CI](https://github.com/eciile/JobMatch/actions/workflows/ci.yml/badge.svg)](https://github.com/eciile/JobMatch/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB)
![NVIDIA](https://img.shields.io/badge/NVIDIA-GPU-76B900)

JobMatch is a personal project I built to automate parts of my job search: importing job advertisements, extracting requirements, comparing them against my profile and tracking applications.

LLMs handle information extraction, while the matching score is computed using deterministic Python logic so that results remain explainable.

The project has evolved into a full-stack application with a modular inference layer, Docker Compose deployment and local GPU-accelerated inference.

## Application preview

### Dashboard

Overview of saved jobs, application statuses, follow-ups and recent activity.

![JobMatch dashboard](docs/images/dashboard.png)

### Explainable job matching

Comparison of extracted job requirements against a candidate profile, highlighting matching skills, missing requirements and the overall compatibility score.

![JobMatch matching results](docs/images/job-matching.png)

*Screenshots use a fictional candidate profile, publicly available job advertisements and simulated application statuses. JobMatch is not affiliated with the companies shown.*

## Features

- **Intelligent job extraction:** Greenhouse, Lever, JSON-LD and generic HTML extraction with LLM-powered normalization.
- **Explainable matching:** deterministic scoring of skills, location and employment preferences.
- **Candidate profile management:** skills, languages, geographic preferences and commute constraints.
- **Application tracking:** application statuses, follow-ups, employer responses and event history.
- **Local GPU inference:** structured LLM generation through containerized Ollama.
- **Reproducible deployment:** Docker Compose orchestration with automated migrations and model provisioning.

## Quick Start

### Prerequisites

- Docker and Docker Compose.
- Compatible NVIDIA GPU and drivers.
- GPU-enabled Docker environment.
- On Windows: Docker Desktop with WSL2.

### Deployment

```bash
git clone https://github.com/eciile/JobMatch.git
cd JobMatch
docker compose up -d --build
```

The deployment automatically initializes the database and provisions the configured LLM.

The first startup may require downloading the model.

| Service | Address |
|---|---|
| Web application | http://localhost:8080 |
| REST API | http://localhost:8001 |
| Swagger documentation | http://localhost:8001/docs |
| Health endpoint | http://localhost:8080/api/health |

Stop the application while preserving persistent data:

```bash
docker compose down
```

See the [Deployment Guide](docs/deployment.md) for configuration, verification and storage management.

## Architecture

```mermaid
flowchart TD
    U[Browser] --> F[React / Nginx]

    F -->|REST API| B[FastAPI Backend]

    B --> E[Job Extraction]
    B --> J[Deterministic Matching]
    B --> T[Application Tracking]

    E --> P[LLM Provider Interface]
    P --> O[Ollama Adapter]
    O -->|HTTP| L[Ollama Inference Server]

    L --> G[NVIDIA GPU]
    L --> M[(Model Volume)]

    E --> D[(SQLite Volume)]
    J --> D
    T --> D

    A[Alembic Migration Service] --> D
    I[Model Initialization Service] --> L
```

The application is organized into independently managed services. The inference server communicates with the backend through an internal Docker network.

### Modular Inference

The inference layer uses a provider-independent Python Protocol, dependency injection, adapter implementations and a configuration-based provider factory.

Currently implemented:

| Provider | Status |
|---|---|
| Ollama | Implemented and GPU-validated |
| Standalone llama.cpp | Planned |
| vLLM | Planned |

See [Inference Architecture](docs/inference-architecture.md) for implementation details.

## Technology Stack

| Layer | Technologies |
|---|---|
| Backend | Python, FastAPI, Pydantic |
| Frontend | React, TypeScript, Vite |
| AI inference | Ollama, Qwen3, structured generation |
| Database | SQLite, SQLAlchemy, Alembic |
| Infrastructure | Docker, Docker Compose, Nginx, Linux, WSL2 |
| GPU | NVIDIA GPU acceleration |
| Web extraction | HTTPX, Beautiful Soup, Trafilatura |
| Testing | pytest, Vitest |
| Code quality | Ruff, ESLint |
| CI | GitHub Actions |

## Evaluation and Performance

JobMatch includes an independent evaluation framework for structured LLM requirements extraction.

Metrics include:

- Micro-averaged precision, recall and F1-score.
- Per-category extraction performance.
- Extraction success and exact match rates.
- End-to-end latency.

### Validated GPU Configuration

| Parameter | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 — 8 GB |
| Model | Qwen3 4B Instruct Q4_K_M |
| Context window | 8192 tokens |
| GPU offloading | 100% |
| Reported loaded model size | 3.9 GB |
| Observed generation throughput | 90.84 tokens/s |

Throughput was measured during a single containerized inference request and does not constitute a controlled comparative benchmark.

See [LLM Evaluation](evaluation/README.md) for methodology, results and limitations.

## Testing and Software Quality

The project includes backend and frontend automated tests, static analysis and continuous integration.

### Backend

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
│   ├── inference/       # Provider contract, adapters and factory
│   ├── services/        # Extraction and business logic
│   ├── config.py
│   ├── database.py
│   ├── main.py
│   ├── models.py
│   └── schemas.py
├── frontend/            # React application and Nginx
├── migrations/          # Alembic database migrations
├── evaluation/          # Datasets, evaluation runner and results
├── tests/               # Backend regression tests
├── docs/                # Technical documentation
├── .github/workflows/   # Continuous integration
├── .dockerignore
├── Dockerfile
├── compose.yaml
├── .env.example
└── README.md
```

## Design Principles

- **Separation of concerns:** application logic is independent of inference infrastructure.
- **Deterministic decisions:** LLMs extract requirements; Python logic computes match scores.
- **Explainability:** matching results expose the evidence behind each score.
- **Local-first AI:** inference does not require a paid external LLM API.
- **Security:** URL validation, non-root backend execution, restricted build contexts and loopback-only published application ports.
- **Evidence before inference:** application events remain objective; possible ghosting is computed separately.

Missing job information is excluded from scoring rather than automatically penalizing the candidate.

## Current Limitations

- Extraction accuracy depends on model capabilities and source-page quality.
- JavaScript-rendered advertisements may expose incomplete server-side HTML. Browser-based retrieval remains deferred pending appropriate network isolation.
- Skill matching relies on normalized exact matches and explicit aliases.
- The evaluation dataset is small and synthetic.
- The current deployment targets a local, single-user environment.
- Production authentication and high availability are outside the current scope.

## Roadmap

- Standalone llama.cpp and vLLM inference providers.
- Hugging Face model provisioning.
- Comparative inference benchmarking and GPU resource analysis.
- Automated container validation and maintenance.
- Semantic skill matching and application-history analytics.

## Documentation

- [Containerized Deployment](docs/deployment.md)
- [Modular Inference Architecture](docs/inference-architecture.md)
- [LLM Evaluation](evaluation/README.md)
- [Native Development](docs/development.md)
- [API Reference](docs/api.md)

## Author

Created by [eciile](https://github.com/eciile).