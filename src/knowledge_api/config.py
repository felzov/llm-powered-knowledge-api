"""Settings from environment variables, or from a local `.env` file.

All limits and timeouts are explicit here. The defaults are placeholders for the local PostgreSQL
from `compose.yaml`, not measured values.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from knowledge_api.domain.ask import K_MAX as ASK_K_MAX
from knowledge_api.domain.chunking import CHUNK_MAX_CHARS

# The SQLAlchemy dialect and driver every DATABASE_URL must name. Named explicitly rather than left
# to SQLAlchemy's default for `postgresql://`, which is a synchronous driver: the engine is async.
DATABASE_DRIVER = "postgresql+asyncpg"


class Settings(BaseSettings):
    # Unknown keys in `.env` are ignored. Validation errors would otherwise print the values read,
    # so they are hidden: DATABASE_URL contains the database password.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    # The default is the local-development database of compose.yaml; its password is not a secret.
    # SecretStr keeps any real URL out of `repr(settings)` and tracebacks.
    database_url: SecretStr = SecretStr(
        "postgresql+asyncpg://knowledge_api:knowledge_api_local@127.0.0.1:5435/knowledge_api"
    )
    db_connect_timeout_s: float = Field(default=5.0, gt=0)
    db_statement_timeout_ms: int = Field(default=5000, gt=0)
    db_pool_timeout_s: float = Field(default=5.0, gt=0)
    # The whole database check behind `/ready` (connect, wait for the pool, two statements) is
    # given up after this long, so a probe answers in bounded time.
    ready_timeout_s: float = Field(default=2.0, gt=0)

    # The largest document an upload may carry, in bytes of the request body: 1 MiB. An
    # assumption until a real corpus has been loaded, not a measured value.
    max_document_bytes: int = Field(default=1_048_576, gt=0)
    # A chunk's longest text, in characters: kept below the embedding model's 512-token input
    # limit. The default is the chunker's, measured with the model's tokenizer (ADR 0001).
    chunk_max_chars: int = Field(default=CHUNK_MAX_CHARS, gt=0)
    # The most chunks one document may have. Every chunk is embedded during the upload, so
    # this bounds the work one request can cause; over it the upload gets 413.
    max_chunks_per_document: int = Field(default=200, gt=0)

    # Which embedder the app uses: `fake` (the default: no model needed, but its vectors mean
    # nothing, so search ranks by nothing) or `local` (the model from `make model`).
    embedder: Literal["fake", "local"] = "fake"
    # Which model answers `/ask`: `fake` (the default: always abstains, costs nothing, no
    # budget) or `anthropic`: the real model, behind retries and each tenant's budget (ADR
    # 0005). `anthropic` needs credentials (`ANTHROPIC_API_KEY` or `ant auth login`) and a
    # budget row per tenant and month (`make budget`); without one, `/ask` answers 429.
    answer_model: Literal["fake", "anthropic"] = "fake"
    # Where `make model` puts the local model, and where the app loads it from.
    model_cache_dir: Path = Path(".model-cache")
    # One embedding call, waiting included: the most chunks of one upload take some seconds on a
    # CPU (an assumption from the P1 spike, about 0.1 s per chunk), a query a fraction of one.
    embed_timeout_s: float = Field(default=30.0, gt=0)

    # `/ask`: the best passage must score at least this (cosine similarity, 1 for the same
    # direction) or the answer is `insufficient_evidence` without asking the model. An assumption
    # the first eval runs gave no reason to change (ADR 0003 rule 2, ADR 0004).
    ask_min_score: float = Field(default=0.5, ge=-1.0, le=1.0)
    # How many passages the model sees when a request does not say (at most 10).
    ask_top_k: int = Field(default=5, ge=1, le=ASK_K_MAX)
    # One answer, every attempt and wait included (ADR 0005, rule 2). An assumption: the eval's
    # longest question took 6.2 s, one attempt may take up to 30 s. It must be at least one
    # attempt's time (the adapter's 30 s plus the budget's 5 s database margin), which is
    # checked at startup when `ANSWER_MODEL=anthropic` (`retrying.check_limits`).
    ask_deadline_s: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    # Attempts per answer, the first included; only a provider that is unavailable is retried.
    # Each attempt reserves budget of its own (phase 6).
    ask_max_attempts: int = Field(default=3, ge=1)

    # `make eval` (a paid answer run): the most it may spend, in USD at list prices. The run
    # refuses to start when its worst case is over this, and stops before a call that could
    # pass it (ADR 0004, rule 7). 8 USD covers the golden set's worst case (about 6) at N = 3.
    # Finite: `inf` would switch the cap off.
    eval_max_cost: float = Field(default=8.0, ge=0, allow_inf_nan=False)
    # How many times an answer run asks each case: replies vary, so one is not enough.
    eval_repeats: int = Field(default=3, ge=1)

    # For this application's own loggers (`knowledge_api.*`).
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("database_url")
    @classmethod
    def _names_the_async_driver(cls, value: SecretStr) -> SecretStr:
        try:
            url = make_url(value.get_secret_value())
        except (ArgumentError, ValueError):
            # A ValueError's text can quote part of the URL (a bad port); this message never does.
            raise ValueError("DATABASE_URL is not a valid database URL") from None
        if url.drivername != DATABASE_DRIVER:
            raise ValueError(f"DATABASE_URL must use the {DATABASE_DRIVER} driver")
        return value
