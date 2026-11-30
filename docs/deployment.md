# Containerized Deployment

## Overview

JobMatch provides a containerized full-stack AI application orchestrated with Docker Compose.

The deployment separates the web client, application backend and LLM inference infrastructure into independently managed services.

## Architecture

```mermaid
flowchart TD
    U[Browser] --> F[React / Nginx]
    F -->|REST API| B[FastAPI Backend]
    B --> D[(SQLite Volume)]
    B --> P[LLM Provider Interface]
    P --> O[Ollama Inference Server]
    O --> G[NVIDIA GPU]
    O --> M[(Model Volume)]
    A[Alembic Migration Service] --> D
    I[Model Initialization Service] --> O
```

## Services

| Service | Responsibility |
|---|---|
| frontend | React application and Nginx reverse proxy |
| backend | FastAPI, extraction, matching and application tracking |
| ollama | GPU-accelerated LLM inference |
| migrate | Database schema initialization and upgrades |
| model-init | Automatic model provisioning |

## Prerequisites

- Docker with Docker Compose.
- Compatible NVIDIA GPU and drivers.
- GPU-enabled Docker environment.
- On Windows, Docker Desktop with the WSL2 backend.

## Deployment

From the repository root:

```bash
docker compose up -d --build
```

Configuration defaults are defined in `compose.yaml`. Optional environment overrides are documented in `.env.example`.

The initial deployment may require downloading the configured LLM.

## Access

- Web application: `http://localhost:8080`
- Backend API documentation: `http://localhost:8001/docs`
- Health endpoint: `http://localhost:8080/api/health`

The inference server communicates with the backend through the internal Docker network and is not published externally.

## Persistent Storage

- `jobmatch-data`: SQLite database.
- `jobmatch-models`: downloaded LLM weights.

Both volumes persist across container replacement.

Stop the deployment without deleting persistent data:

```bash
docker compose down
```

Avoid `docker compose down -v` unless permanent deletion of the database and model volumes is intended.

## Verification

```bash
docker compose ps -a
docker compose logs migrate model-init
docker compose exec backend python -m alembic current
curl http://localhost:8080/api/health
```

After executing an extraction request:

```bash
docker compose exec ollama ollama ps
```

The initialization services are expected to exit with code 0.

## Security and Deployment Decisions

- Non-root backend execution.
- Explicit build-context exclusions.
- Multi-stage frontend image build.
- Loopback-only published application ports.
- Internal inference server networking.
- Automated health checks and startup dependencies.
- Environment-based runtime configuration.
- Persistent database and model storage.

## Validated Environment

- Windows with Ubuntu 24.04 under WSL2.
- Docker Desktop 4.100.1.
- Docker Engine 29.9.3.
- Docker Compose 5.7.1.
- NVIDIA GeForce RTX 5060, 8 GB VRAM.
- Qwen3 4B Instruct Q4_K_M.
- Context window: 8192 tokens.
- Reported GPU offloading: 100%.
- Reported loaded model size: 3.9 GB.

A single inference request during manual container deployment achieved approximately 90.84 generated tokens per second. This observation is not a controlled performance benchmark.

- Ollama 0.40.19 (Docker image pinned by SHA-256 digest).
- NVIDIA driver: 572.97.
- Reported CUDA driver compatibility: 12.8.
- Validation date: 2026-11-30.

## Limitations

The current deployment targets a local, single-user environment with one NVIDIA GPU. Production authentication, distributed inference, monitoring and high availability are outside the scope.

See [Inference Architecture](inference-architecture.md) for provider implementation details.