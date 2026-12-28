"""Settings: explicit limits, and a database URL that cannot leak or name the wrong driver."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from knowledge_api.config import DATABASE_DRIVER, Settings

PASSWORD = "canary-password-9d41"  # gitleaks:allow


def settings(**values: object) -> Settings:
    # `_env_file=None`: a developer's local `.env` must not change what the tests see.
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def test_defaults_point_at_the_local_compose_database() -> None:
    loaded = settings()

    assert loaded.database_url.get_secret_value().startswith(f"{DATABASE_DRIVER}://")
    assert "127.0.0.1:5435" in loaded.database_url.get_secret_value()
    assert loaded.db_connect_timeout_s == 5.0
    assert loaded.db_statement_timeout_ms == 5000
    assert loaded.db_pool_timeout_s == 5.0
    assert loaded.ready_timeout_s == 2.0
    assert loaded.max_document_bytes == 1024 * 1024
    assert loaded.log_level == "INFO"
    # Tests and CI never need the model: the fake is what an unconfigured app embeds with.
    assert loaded.embedder == "fake"
    assert loaded.model_cache_dir == Path(".model-cache")
    assert loaded.embed_timeout_s == 30.0
    # Measured with `make chunk-tokens` (ADR 0001, update 2026-12-13): at 1200 a chunk reached
    # the model's 512-token limit. Change it only with a new measurement.
    assert loaded.chunk_max_chars == 1000
    assert loaded.max_chunks_per_document == 200
    # Assumptions (ADR 0005): one answer within 60 s, at most 3 attempts.
    assert loaded.ask_deadline_s == 60.0
    assert loaded.ask_max_attempts == 3


def test_values_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", f"postgresql+asyncpg://app:{PASSWORD}@db.internal/app")
    monkeypatch.setenv("DB_STATEMENT_TIMEOUT_MS", "250")
    monkeypatch.setenv("MAX_DOCUMENT_BYTES", "2048")

    loaded = settings()

    assert loaded.database_url.get_secret_value().endswith("@db.internal/app")
    assert loaded.db_statement_timeout_ms == 250
    assert loaded.max_document_bytes == 2048


def test_the_database_url_is_not_shown_by_repr_or_str() -> None:
    loaded = settings(database_url=f"postgresql+asyncpg://app:{PASSWORD}@db.internal/app")

    assert PASSWORD not in repr(loaded)
    assert PASSWORD not in str(loaded)
    assert PASSWORD not in loaded.model_dump_json()


@pytest.mark.parametrize(
    "url",
    [
        f"postgresql://app:{PASSWORD}@db.internal/app",
        f"postgresql+psycopg://app:{PASSWORD}@db.internal/app",
        f"sqlite+aiosqlite:///{PASSWORD}.db",
    ],
)
def test_a_url_for_another_driver_is_refused_without_quoting_it(url: str) -> None:
    with pytest.raises(ValidationError) as caught:
        settings(database_url=url)

    assert DATABASE_DRIVER in str(caught.value)
    assert PASSWORD not in str(caught.value)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a url",
        # A port that is not a number: SQLAlchemy's own error would quote it.
        f"postgresql+asyncpg://app:x@db.internal:{PASSWORD}/app",
    ],
)
def test_a_malformed_url_is_refused_without_quoting_it(url: str) -> None:
    with pytest.raises(ValidationError) as caught:
        settings(database_url=url)

    assert "not a valid database URL" in str(caught.value)
    assert PASSWORD not in str(caught.value)


@pytest.mark.parametrize(
    "field",
    [
        "db_connect_timeout_s",
        "db_statement_timeout_ms",
        "db_pool_timeout_s",
        "ready_timeout_s",
        "max_document_bytes",
        "chunk_max_chars",
        "max_chunks_per_document",
        "embed_timeout_s",
        "ask_deadline_s",
        "ask_max_attempts",
    ],
)
@pytest.mark.parametrize("value", [0, -1])
def test_a_timeout_or_limit_must_be_positive(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        settings(**{field: value})


@pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
def test_the_ask_deadline_must_be_finite(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # `inf` would switch the deadline off. The error names the setting, not what was given.
    monkeypatch.setenv("ASK_DEADLINE_S", value)

    with pytest.raises(ValidationError) as caught:
        settings()

    assert "ask_deadline_s" in str(caught.value)
    assert f"input_value='{value}'" not in str(caught.value)


def test_the_retry_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASK_DEADLINE_S", "45.5")
    monkeypatch.setenv("ASK_MAX_ATTEMPTS", "1")

    loaded = settings()

    assert (loaded.ask_deadline_s, loaded.ask_max_attempts) == (45.5, 1)


def test_a_local_env_file_is_read_and_its_unknown_keys_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `extra="ignore"` matters only for keys in the file (unknown environment variables are
    # never read), so both settings are proven here: the file is used and a stray key is no error.
    (tmp_path / ".env").write_text("SOMETHING_ELSE=1\nDB_STATEMENT_TIMEOUT_MS=250\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DB_STATEMENT_TIMEOUT_MS", raising=False)

    assert Settings().db_statement_timeout_ms == 250


@pytest.mark.parametrize("level", ["info", "TRACE", ""])
def test_an_unknown_log_level_is_refused(level: str) -> None:
    with pytest.raises(ValidationError):
        settings(log_level=level)


@pytest.mark.parametrize("name", ["Local", "fastembed", "real", ""])
def test_an_unknown_embedder_is_refused(name: str) -> None:
    with pytest.raises(ValidationError):
        settings(embedder=name)


def test_the_embedder_is_chosen_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDER", "local")
    monkeypatch.setenv("MODEL_CACHE_DIR", "/models")

    loaded = settings()

    assert (loaded.embedder, loaded.model_cache_dir) == ("local", Path("/models"))


def test_ask_defaults_are_the_planned_assumptions() -> None:
    loaded = settings()

    # The values the recorded eval runs used (ADR 0004); 0.5 was kept after the first of them.
    assert (loaded.ask_min_score, loaded.ask_top_k) == (0.5, 5)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ask_min_score", 1.01),
        ("ask_min_score", -1.01),
        ("ask_top_k", 0),
        ("ask_top_k", 11),
    ],
)
def test_ask_settings_outside_their_range_are_refused(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        settings(**{field: value})
