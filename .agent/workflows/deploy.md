---
description: Build, deploy, and verify the SentinAI container infrastructure
---

This workflow guides you through running the SentinAI application (both FastAPI backend and Next.js operations console) in a production-ready containerized environment using Docker and Docker Compose.

> [!IMPORTANT]
> **Preservation Rule**: Dockerization is strictly additive. The local non-Docker development flow (e.g. running `uvicorn` and npm dev servers locally) remains fully functional and unchanged.

## 📋 Prerequisites

- **Docker**: Install Docker Desktop (Windows/macOS) or Docker Engine (Linux).
- **Docker Compose**: Included with Docker Desktop, or install it separately.

## 🚀 Steps to Deploy

### 1. Build the Images
Run from the repository root:
// turbo
```bash
docker compose build
```

This compiles:
- The `sentinai-api` image (caching pipeline requirements and system dependencies).
- The `sentinai-dashboard` image (multi-stage standalone Next.js build).

### 2. Launch the Services
Start the containers in detached (background) mode:
// turbo
```bash
docker compose up -d
```

Docker Compose ensures:
1. The API container starts first.
2. The API healthcheck verifies loading of large ML model components.
3. Once the API reports a `healthy` state, the dashboard container is automatically started.

### 3. Check Container Status
Verify the operating status:
```bash
docker compose ps
```

You should see both services marked as running, and `sentinai-api` should show up as `healthy`.

### 4. Running the Smoke Test
Verify the complete end-to-end risk detection and AI investigation path behaves successfully inside the containers:
```bash
python scripts/docker_smoke_test.py
```

This script:
1. Queries the `/api/v1/health` status.
2. Ingests a mock event payload to calculate risk.
3. Triggers the LangGraph agent investigation flow against the generated ID to confirm AI explanation works.
4. Exits with a zero code on success.

## 🛠️ Troubleshooting

### API Unavailable / Connection Refused
- Inspect raw backend logs:
  ```bash
  docker compose logs api
  ```
- Ensure port `8000` or `3000` is not being occupied by local background processes. If they are, terminate the local uvicorn/node services and try again.

### Model Weights Missing
- Check that `ml/models/lightgbm_model.pkl` and `ml/models/isolation_forest.pkl` exist in their local directories. If missing, container initialization will fail.
