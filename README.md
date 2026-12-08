# llm-powered-knowledge-api

[![CI](https://github.com/felzov/llm-powered-knowledge-api/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/felzov/llm-powered-knowledge-api/actions/workflows/ci.yml)

A document-grounded knowledge API: tenants upload Markdown documents, and the API answers questions
only from documents the caller is allowed to read, with citations the server has verified against
the retrieved text, or abstains when the documents do not contain the answer. Retrieval and answer
quality are measured against a versioned golden set.

> **Status: phase 2 of 8 (tenants, API keys, document upload) is in progress. So far the API
> serves only `/health` and `/ready`, plus FastAPI's generated documentation (`/docs`, `/redoc`,
> `/openapi.json`); no endpoint described above exists yet.** A portfolio project, not a
> production service. The goal is explicit, tested behaviour on the risky paths (access control
> before retrieval, prompt injection from documents, citation correctness, provider failures,
> cost limits), not feature breadth. It will not claim that hallucinations or prompt injection
> are eliminated.

**Stack:** Python 3.12+, Pydantic v2, SQLAlchemy 2 (async, asyncpg), PostgreSQL with pgvector,
FastAPI, Alembic, Docker Compose, pytest, Ruff, mypy, uv, GitHub Actions. A local embedding model
and the Anthropic SDK arrive in the phases that need them. Why these, and what a spike measured
before choosing: [ADR 0001](docs/adr/0001-retrieval-storage-providers-chunking.md). Who may read
what, how API keys are stored and why errors never quote the request:
[ADR 0002](docs/adr/0002-access-control-and-api-keys.md).

## Getting started

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12) and GNU Make.

```bash
make install   # uv sync
make check     # lint, format check, mypy --strict, unit tests, as CI runs them
```

The integration tests need Docker. They run against a real PostgreSQL and touch only the
`knowledge_api_test` database:

```bash
make up                # PostgreSQL (pgvector image) on 127.0.0.1:5435
make test-integration
make down              # stops it; the data volume stays
```

To run the API against that database:

```bash
make db-migrate        # Alembic: upgrade to the latest revision
make run               # http://127.0.0.1:8000
curl http://127.0.0.1:8000/health   # 200 while the process serves HTTP
curl http://127.0.0.1:8000/ready    # 200 once the database is reachable and migrated, else 503
```

`/ready` also compares the database's migration revision with the one the code expects, so it
answers 503 until `make db-migrate` has run, and again after a deploy whose code expects a newer
revision than the database has.

Settings come from environment variables or a local `.env`; `.env.example` lists them with their
defaults. No setting is needed for the commands above.

## License

[MIT](LICENSE)
