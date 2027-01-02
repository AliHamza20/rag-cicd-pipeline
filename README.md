# RAG CI/CD Pipeline

[![CI](https://github.com/AliHamza20/rag-cicd-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/AliHamza20/rag-cicd-pipeline/actions/workflows/ci.yml)
[![Docker Build & Publish](https://github.com/AliHamza20/rag-cicd-pipeline/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/AliHamza20/rag-cicd-pipeline/actions/workflows/docker-publish.yml)

Automated testing, coverage gating, containerization, and GitHub Container Registry (ghcr.io) publishing for the offline RAG core (src/rag.py).

## Pipeline Overview

- **CI (ci.yml)**: Runs pytest with a **70% minimum coverage gate** on pushes and pull requests to main.
- **Docker Build & Publish (docker-publish.yml)**: Builds the slim Python 3.12 container image on pull requests (verification only) and pushes it to ghcr.io/alihamza20/rag-cicd-pipeline:latest on merges to main.

## Pull & Run from ghcr.io

docker pull ghcr.io/alihamza20/rag-cicd-pipeline:latest
docker run --rm ghcr.io/alihamza20/rag-cicd-pipeline:latest

## Run Tests Locally

pytest --cov=src --cov-fail-under=70

## Verified Results

- **Tests:** 11 passed (tests/test_rag.py)
- **Coverage:** 100.00% (73/73 statements in src/rag.py)
- **Container Image:** ghcr.io/alihamza20/rag-cicd-pipeline:latest
