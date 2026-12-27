"""The re-index script's paths that need no database: settings, a missing model, an outage."""

from pathlib import Path
from typing import Literal

import pytest
from sqlalchemy.exc import DBAPIError

from knowledge_api.config import Settings
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.providers.local_embedder import MODEL_NAME
from knowledge_api.services import reindex as service
from scripts import reindex
from tests.api.helpers import NO_DATABASE

CANARY = "CANARY-reindex-setting-5e20"


class ClosingEmbedder(FakeEmbedder):
    closed = 0

    def close(self) -> None:
        self.closed += 1


def test_a_database_out_of_reach_stops_the_run_and_closes_the_embedder(
    capsys: pytest.CaptureFixture[str],
) -> None:
    embedder = ClosingEmbedder()

    exit_code = reindex.main([], Settings(_env_file=None, database_url=NO_DATABASE), embedder)
    printed = capsys.readouterr()

    assert exit_code == reindex.EXIT_STOPPED
    assert printed.out == ""
    assert "stopped: database failure (" in printed.err
    assert "embedded 0 | stored 0; run it again" in printed.err
    assert NO_DATABASE.get_secret_value() not in printed.err
    assert embedder.closed == 1


@pytest.mark.parametrize(
    ("sqlstate", "retryable"),
    [
        ("57P03", True),  # the server is starting
        ("40P01", True),  # a deadlock
        ("40001", True),  # a serialization failure
        ("28P01", False),  # a wrong password
        ("42P01", False),  # no such table: not migrated
        ("57014", False),  # a statement timeout: the same query again
    ],
)
def test_only_a_database_failure_that_can_pass_is_worth_a_rerun(
    sqlstate: str, retryable: bool
) -> None:
    class DriverError(Exception):
        pass

    original = DriverError()
    original.sqlstate = sqlstate  # type: ignore[attr-defined]

    step = service._database_failure(DBAPIError("SELECT 1", None, original))

    assert step.retryable is retryable


def test_a_missing_model_cannot_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    settings = Settings(
        _env_file=None, database_url=NO_DATABASE, embedder="local", model_cache_dir=tmp_path
    )

    exit_code = reindex.main([], settings)
    printed = capsys.readouterr()

    assert exit_code == reindex.EXIT_CANNOT_RUN
    assert printed.out == ""
    # The last line: fastembed logs lines of its own before it.
    last = printed.err.splitlines()[-1]
    assert last.startswith("cannot re-index: ")
    assert "make model" in last


@pytest.mark.parametrize(
    ("embedder", "model_id"), [("local", MODEL_NAME), ("fake", FakeEmbedder().model_id)]
)
def test_a_prune_of_the_configured_model_is_refused_without_loading_it(
    embedder: Literal["local", "fake"],
    model_id: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(reindex, "make_embedder", lambda settings: pytest.fail("model loaded"))
    settings = Settings(_env_file=None, database_url=NO_DATABASE, embedder=embedder)

    # Refused before the database, which is out of reach, is asked.
    exit_code = reindex.main(["--prune", model_id], settings)
    printed = capsys.readouterr()

    assert exit_code == reindex.EXIT_CANNOT_RUN
    assert printed.out == ""
    assert printed.err == (
        f"cannot prune: {model_id} is the model EMBEDDER names; nothing was deleted\n"
    )


def test_a_prune_without_a_database_is_stopped(capsys: pytest.CaptureFixture[str]) -> None:
    settings = Settings(_env_file=None, database_url=NO_DATABASE)

    exit_code = reindex.main(["--prune", "old-model"], settings)
    printed = capsys.readouterr()

    assert exit_code == reindex.EXIT_STOPPED
    assert printed.out == ""
    assert "model old-model | deleted 0; run it again" in printed.err


@pytest.mark.parametrize("value", ["", "  "])
def test_a_prune_needs_a_model_id(value: str) -> None:
    with pytest.raises(SystemExit) as refused:
        reindex.main(["--prune", value], Settings(_env_file=None, database_url=NO_DATABASE))
    assert refused.value.code == 2


def test_a_setting_that_is_not_valid_is_named_without_its_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # no `.env` here
    monkeypatch.setenv("EMBEDDER", CANARY)

    exit_code = reindex.main([])
    printed = capsys.readouterr()

    assert exit_code == reindex.EXIT_CANNOT_RUN
    assert printed.err == "cannot run: settings not valid (embedder)\n"
