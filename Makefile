.RECIPEPREFIX = >

.PHONY: install lint format typecheck test test-integration check check-all up down

# The test database from `make up` (created by docker/postgres-init). Test code refuses a database
# whose name does not end in `_test`; a direct `pytest -m integration` run without this variable
# fails instead of skipping. The password is compose.yaml's local-development value.
TEST_DATABASE_URL ?= postgresql+asyncpg://knowledge_api:knowledge_api_local@127.0.0.1:5435/knowledge_api_test
export TEST_DATABASE_URL

install:
> uv sync

lint:
> uv run --locked ruff check .
> uv run --locked ruff format --check .

format:
> uv run --locked ruff format .
> uv run --locked ruff check --fix .

typecheck:
> uv run --locked mypy

# Unit tests; no database and no real provider needed.
test:
> uv run --locked pytest -m "not integration"

# Needs `make up`. Uses only the `_test` database.
test-integration:
> uv run --locked pytest -m integration

# What CI runs on each Python version (CI also scans git history for secrets).
check: lint typecheck test

check-all: check test-integration

# Starts PostgreSQL and waits until it is healthy.
up:
> docker compose up -d --wait

# Stops the container and keeps the data volume. Deleting it (`down -v`) is a manual decision.
down:
> docker compose down
