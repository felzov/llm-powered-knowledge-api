# llm-powered-knowledge-api

[![CI](https://github.com/felzov/llm-powered-knowledge-api/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/felzov/llm-powered-knowledge-api/actions/workflows/ci.yml)

A document-grounded knowledge API: tenants upload Markdown documents, and the API answers questions
only from documents the caller is allowed to read, with citations the server has verified against
the retrieved text, or abstains when the documents do not contain the answer. Retrieval and answer
quality are measured against a versioned golden set.

> **Status: phase 1 of 8 (contracts and skeleton) is in progress. Nothing described above is
> implemented yet.** A portfolio project, not a production service. The goal is explicit, tested
> behaviour on the risky paths (access control before retrieval, prompt injection from documents,
> citation correctness, provider failures, cost limits), not feature breadth. It will not claim
> that hallucinations or prompt injection are eliminated.

**Stack:** Python 3.12+, Pydantic v2, pytest, Ruff, mypy, uv, GitHub Actions. FastAPI,
PostgreSQL, SQLAlchemy 2 and the Anthropic SDK arrive in the phases that need them; vector storage
and the embedding source are still to be decided by a spike.

## Getting started

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12) and GNU Make.

```bash
make install   # uv sync
make check     # lint, format check, mypy --strict, unit tests, as CI runs them
```

## License

[MIT](LICENSE)
