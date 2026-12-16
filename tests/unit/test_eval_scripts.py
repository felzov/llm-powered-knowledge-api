"""The eval loader's service steps without a database, and the scripts' exits (P5 S2)."""

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from alembic.util.exc import CommandError
from pydantic import SecretStr
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine

from knowledge_api.config import Settings
from knowledge_api.eval import corpus as corpus_module
from knowledge_api.eval.loading import LoadError
from knowledge_api.eval.schema import parse_golden_set
from knowledge_api.services import eval_load
from knowledge_api.services.eval_load import prepare_corpus
from knowledge_api.services.provisioning import InvalidNameError, provision_principal
from scripts import eval_db, load_corpus

COMMIT = "0842c5e8c83ccfb27dc18392acfbc46a45029bed"  # gitleaks:allow (a commit id)
BODY = b"# Guide\n\nText.\n"
GOLDEN = parse_golden_set(
    '{"dataset_version": 1}\n'
    '{"id": "unans-x", "category": "unanswerable", "caller": {"tenant": "banking", '
    '"groups": ["all"]}, "question": "Q?"}\n'
)
PASSWORD = "pw-never-printed-6c1a"


def tiny_corpus(root: Path) -> Path:
    (root / "repo-a" / "docs").mkdir(parents=True)
    (root / "repo-a" / "docs" / "x.md").write_bytes(BODY)
    entry = {
        "path": "repo-a/docs/x.md",
        "tenant": "banking",
        "groups": ["all"],
        "repo": "repo-a",
        "commit": COMMIT,
        "sha256": hashlib.sha256(BODY).hexdigest(),
        "synthetic": False,
    }
    (root / "manifest.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    return root


def test_a_checked_corpus_is_prepared_as_uploads_and_callers(tmp_path: Path) -> None:
    prepared = prepare_corpus(tiny_corpus(tmp_path), GOLDEN)

    assert list(prepared.uploads) == ["repo-a/docs/x.md"]
    assert prepared.callers == (("banking", ("all",)),)


def test_a_corpus_that_fails_its_check_is_not_prepared(tmp_path: Path) -> None:
    with pytest.raises(LoadError, match=r"the corpus fails its check: no manifest\.jsonl"):
        prepare_corpus(tmp_path, GOLDEN)


def test_a_file_changed_after_the_check_is_refused_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tiny_corpus(tmp_path)

    def check_then_edit(corpus_root: Path) -> corpus_module.Manifest:
        manifest = corpus_module.check_corpus(corpus_root)
        (corpus_root / "repo-a" / "docs" / "x.md").write_bytes(BODY + b"Edited.\n")
        return manifest

    monkeypatch.setattr(eval_load, "check_corpus", check_then_edit)

    with pytest.raises(LoadError, match=r"x\.md: changed since the corpus was checked"):
        prepare_corpus(root, GOLDEN)


def never_connects() -> object:
    # Creating an engine does not connect: these calls must fail before using it.
    return create_async_engine("postgresql+asyncpg://nobody@127.0.0.1:1/none")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tenant": "acme", "principal": "bob", "groups": []}, "at least one group"),
        ({"tenant": "Acme", "principal": "bob", "groups": ["all"]}, "lower-case letters"),
        ({"tenant": "acme", "principal": "bob", "groups": ["no spaces"]}, "lower-case letters"),
    ],
    ids=["no-group", "tenant-not-slug", "group-not-slug"],
)
def test_provisioning_refuses_invalid_input_before_any_query(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(InvalidNameError, match=message):
        asyncio.run(provision_principal(never_connects(), **kwargs))  # type: ignore[arg-type]


def settings_for(url: str) -> Settings:
    return Settings(_env_file=None, database_url=SecretStr(url), db_connect_timeout_s=1.0)


def test_the_eval_settings_name_the_eval_database_and_change_nothing_else() -> None:
    settings = Settings(_env_file=None, chunk_max_chars=700)

    derived = eval_db.eval_settings(settings)

    assert derived.database_url.get_secret_value().endswith("/knowledge_api_eval")
    assert derived.model_dump(exclude={"database_url"}) == settings.model_dump(
        exclude={"database_url"}
    )


def test_an_unreachable_server_fails_the_create_step_without_printing_the_password(
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = f"postgresql+asyncpg://someone:{PASSWORD}@127.0.0.1:1/knowledge_api"

    assert eval_db.main(settings_for(url)) == eval_db.EXIT_CANNOT_RUN

    printed = capsys.readouterr()
    assert printed.err.startswith("cannot create knowledge_api_eval: ")
    assert PASSWORD not in printed.out + printed.err


class _ServerError(Exception):
    def __init__(self, sqlstate: str) -> None:
        super().__init__("server text that must not be printed")
        self.sqlstate = sqlstate


def db_error(sqlstate: str) -> DBAPIError:
    return DBAPIError("CREATE DATABASE x", None, _ServerError(sqlstate))


def test_a_missing_right_names_the_step_and_the_right() -> None:
    message = eval_db.failure_message(eval_db.StepError("create", db_error("42501")))

    assert message.endswith("lacks the right to create it")
    assert "server text" not in message


def test_an_unknown_revision_says_to_drop_the_database_and_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def exists(settings: Settings, name: str) -> bool:
        return False

    async def unknown_revision(settings: Settings) -> None:
        raise CommandError("Can't locate revision identified by '0099'")

    monkeypatch.setattr(eval_db, "ensure_database", exists)
    monkeypatch.setattr(eval_db, "migrate_to_head", unknown_revision)

    assert eval_db.main(Settings(_env_file=None)) == eval_db.EXIT_CANNOT_RUN

    error = capsys.readouterr().err
    assert "cannot migrate knowledge_api_eval: Can't locate revision identified by '0099'" in error
    assert "dropdb -U knowledge_api knowledge_api_eval" in error


def test_the_loader_exits_2_with_the_reason_it_cannot_load(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def refuse(settings: Settings) -> object:
        raise LoadError("repo-a/docs/x.md: stored twice")

    monkeypatch.setattr(load_corpus, "_load", refuse)

    assert load_corpus.main(Settings(_env_file=None)) == load_corpus.EXIT_CANNOT_RUN
    assert capsys.readouterr().err == "cannot load the corpus: repo-a/docs/x.md: stored twice\n"


def test_a_missing_eval_database_says_to_run_make_eval_db() -> None:
    message = load_corpus.database_failure(db_error("3D000"))

    assert message.endswith("knowledge_api_eval does not exist: run `make eval-db`")
    assert "server text" not in message


class _StopHereError(Exception):
    pass


def test_the_loader_connects_to_the_eval_database_not_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    class _Embedder:
        def close(self) -> None:
            pass

    def capture(settings: Settings) -> object:
        seen.append(settings.database_url.get_secret_value())
        raise _StopHereError

    monkeypatch.setattr(load_corpus, "prepare_corpus", lambda root, golden: object())
    monkeypatch.setattr(load_corpus, "load_local_embedder", lambda path, timeout_s: _Embedder())
    monkeypatch.setattr(load_corpus, "make_engine", capture)
    dev = "postgresql+asyncpg://u:p@127.0.0.1:5435/knowledge_api"

    with pytest.raises(_StopHereError):
        asyncio.run(load_corpus._load(settings_for(dev)))

    assert seen == ["postgresql+asyncpg://u:p@127.0.0.1:5435/knowledge_api_eval"]
