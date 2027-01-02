.RECIPEPREFIX = >

.PHONY: install lint format typecheck test test-integration check check-all up down run \
	db-migrate db-revision seed budget model chunk-tokens ask-smoke \
	eval-corpus eval-db eval-load eval-retrieval eval reindex measure measure-paid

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

# The API on 127.0.0.1:8000. It starts without a database; /ready answers 200 once PostgreSQL is
# up (`make up`) and at the revision the code expects (`make db-migrate`).
# Uvicorn's access log is off: it prints the full path of every request, and the application
# writes its own line with the route template instead.
run:
> uv run --locked uvicorn knowledge_api.main:create_app_from_settings --factory --host 127.0.0.1 --port 8000 --no-access-log

# Migrates the database in DATABASE_URL (default: the local development database) to the latest
# revision.
db-migrate:
> uv run --locked alembic upgrade head

# A new, empty migration to write by hand, e.g. `make db-revision ID=0002 NAME="add an index"`.
# Then update EXPECTED_REVISION in src/knowledge_api/data/revision.py.
db-revision:
> @test -n "$(ID)" && test -n "$(NAME)" || { echo 'usage: make db-revision ID=0002 NAME="what it does"' >&2; exit 2; }
> uv run --locked alembic revision --rev-id "$(ID)" -m "$(NAME)"

# Downloads the local embedding model (about 134 MB) into MODEL_CACHE_DIR, once. The app uses it
# with EMBEDDER=local; tests and CI never do.
model:
> uv run --locked python -m scripts.download_model

# Counts the tokens of every chunk of the repositories' Markdown with the local model (after
# `make model`): `make chunk-tokens REPOS="../repo-a ../repo-b"`. Prints numbers, never text.
# The script exits 0 (under the limit), 3 (findings: see the verdict lines) or 2 (cannot run);
# make reports 3 and 2 as `Error 3` / `Error 2` and itself exits 2 for both.
chunk-tokens:
> @test -n "$(REPOS)" || { echo 'usage: make chunk-tokens REPOS="../repo-a ../repo-b"' >&2; exit 2; }
> uv run --locked python -m scripts.check_chunk_tokens $(REPOS)

# One real call to the answer model (about 0.02 USD), run by Max, never by tests or CI.
# Credentials: `ant auth login` or ANTHROPIC_API_KEY. Exit 0 (answered, citations verified),
# 3 (another reply) or 2 (the call failed). Record, keeping the exit code:
# `set -o pipefail; make -s ask-smoke | tee docs/measurements/ask-smoke.txt`.
ask-smoke:
> uv run --locked python -m scripts.ask_smoke

# Copies the eval corpus from its repositories at the commits pinned in eval/corpus/sources.json
# and rewrites eval/corpus/manifest.jsonl: `make eval-corpus REPOS_DIR=..` (the folder holding the
# repositories). Exit 0 (written and checked) or 2 (cannot run: the message says why).
eval-corpus:
> @test -n "$(REPOS_DIR)" || { echo 'usage: make eval-corpus REPOS_DIR=..' >&2; exit 2; }
> uv run --locked python -m scripts.import_corpus --repos-dir "$(REPOS_DIR)"

# Creates the eval database (knowledge_api_eval, on DATABASE_URL's server) if it is missing and
# migrates it. Never drops it: to start over, drop it by hand (the loader prints the command when
# it refuses the database) and run this again.
eval-db:
> uv run --locked python -m scripts.eval_db

# Loads eval/corpus into the eval database with the local model (`make model`, `make eval-db`
# first). Loading again stores nothing; a database loaded with other settings is refused.
eval-load:
> uv run --locked python -m scripts.load_corpus

# Runs the golden set on the loaded eval database (`make eval-load` first) and writes a record to
# eval/runs/. `eval-retrieval`: retrieval only, no model call, free. `eval`: the answer run, paid
# (credentials: `ant auth login` or ANTHROPIC_API_KEY), within EVAL_MAX_COST, EVAL_REPEATS times
# per case. Exit 0 (complete), 3 (a leak or an unreadable chunk), 4 (incomplete) or 2 (cannot run).
eval-retrieval:
> uv run --locked python -m scripts.run_eval retrieval

eval:
> uv run --locked python -m scripts.run_eval answer

# Times /search and /ask for the golden questions, one request at a time, in-process (no HTTP
# server, no network between client and app), on the loaded eval database (`make eval-load` first).
# `measure` is free: /ask answers with the abstaining fake. `measure-paid` calls the real model
# (credentials as for `eval`), with CAP_USD shared out as this month's budgets of the eval tenants:
# `make measure-paid CAP_USD=2`.
# Prints case ids and numbers. Exit 0 (complete), 4 (a request failed, or the run or its cost check
# did; the lines say which) or 2 (cannot run, nothing spent).
measure:
> uv run --locked python -m scripts.measure free

measure-paid:
> @test -n "$(CAP_USD)" || { echo 'usage: make measure-paid CAP_USD=2' >&2; exit 2; }
> uv run --locked python -m scripts.measure paid --cap-usd "$(CAP_USD)"

# Gives every chunk in DATABASE_URL's database, of every tenant, a vector for the model EMBEDDER
# names, next to its other models' vectors: `EMBEDDER=local make reindex`. Embeds only what is
# missing, so it can be repeated. Prints counts. Exit 0 (complete), 1 (stopped; it says why),
# 2 (cannot run: no model, a bad setting) or 3 (incomplete: some left out; run again).
# PRUNE=<model-id> embeds nothing and deletes that model's vectors instead; it refuses the model
# EMBEDDER names, and any other while a chunk has no vector for the one EMBEDDER names. An empty
# PRUNE= is refused, not taken for a re-index.
reindex:
> uv run --locked python -m scripts.reindex $(if $(filter undefined,$(origin PRUNE)),,--prune "$(PRUNE)")

# Issues an API key in DATABASE_URL's database and prints it once; only its hash is stored.
# Creates the tenant, groups and principal if missing: `make -s seed TENANT=acme PRINCIPAL=alice
# GROUPS=staff,board` (GROUPS is optional; every principal joins the tenant's `all` group).
seed:
> @test -n "$(TENANT)" && test -n "$(PRINCIPAL)" || { echo 'usage: make seed TENANT=acme PRINCIPAL=alice [GROUPS=staff,board]' >&2; exit 2; }
> @uv run --locked python -m scripts.seed --tenant "$(TENANT)" --principal "$(PRINCIPAL)" --groups "$(GROUPS)"

# Sets a tenant's limit for the current month (UTC) in DATABASE_URL's database and prints the
# row; spent is kept: `make budget TENANT=acme LIMIT_USD=5`. Each month needs its own row (none
# means 429). RELEASE=1 also sets reserved to 0 after a crash; only while the API is stopped.
budget:
> @test -n "$(TENANT)" && test -n "$(LIMIT_USD)" || { echo 'usage: make budget TENANT=acme LIMIT_USD=5 [RELEASE=1]' >&2; exit 2; }
> @uv run --locked python -m scripts.set_budget --tenant "$(TENANT)" --limit-usd "$(LIMIT_USD)" $(if $(filter 1,$(RELEASE)),--release,)
