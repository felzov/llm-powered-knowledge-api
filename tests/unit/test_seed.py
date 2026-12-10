"""The seed script's failure paths that need no database."""

import pytest

from knowledge_api.config import Settings
from scripts import seed
from tests.api.helpers import NO_DATABASE

SETTINGS = Settings(_env_file=None, database_url=NO_DATABASE)
ARGUMENTS = ["--tenant", "acme", "--principal", "alice"]
KEY = "kapi_0123456789abcdef_" + "5e" * 32  # gitleaks:allow


def test_an_unreachable_database_is_reported_in_one_line_without_details(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = seed.main(ARGUMENTS, SETTINGS)
    printed = capsys.readouterr()

    assert exit_code == 1
    assert printed.out == ""
    assert printed.err.startswith("error: database failure (")
    assert printed.err.endswith("; no key issued\n")
    assert printed.err.count("\n") == 1
    # Not the message, which names the host, the port and the user.
    for detail in ("Traceback", "127.0.0.1", "nobody", "no_database_test"):
        assert detail not in printed.err


def test_a_key_that_cannot_be_printed_is_named_by_its_public_id(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def issued(*args: object, **kwargs: object) -> str:
        return KEY

    def closed_pipe(*args: object, file: object = None, **kwargs: object) -> None:
        if file is None:
            raise BrokenPipeError
        real_print(*args, file=file, **kwargs)  # type: ignore[call-overload]

    real_print = print
    monkeypatch.setattr(seed, "_issue", issued)
    monkeypatch.setattr("builtins.print", closed_pipe)

    exit_code = seed.main(ARGUMENTS, SETTINGS)
    monkeypatch.undo()
    printed = capsys.readouterr()

    assert exit_code == 1
    assert printed.out == ""
    assert printed.err == (
        "error: key 0123456789abcdef was stored but could not be printed; revoke it\n"
    )
    assert "5e" * 32 not in printed.err


def test_a_failure_to_close_the_database_does_not_lose_the_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Engine:
        async def dispose(self) -> None:
            raise OSError("connection reset by CANARY")

    async def issued(engine: object, **kwargs: object) -> str:
        return KEY

    monkeypatch.setattr(seed, "make_engine", lambda settings: Engine())
    monkeypatch.setattr(seed, "issue_key", issued)

    exit_code = seed.main(ARGUMENTS, SETTINGS)
    printed = capsys.readouterr()

    assert exit_code == 0
    assert printed.out == KEY + "\n"
    assert printed.err == "warning: closing the database failed (OSError)\n"


def test_the_database_is_closed_when_issuing_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    closed: list[bool] = []

    class Engine:
        async def dispose(self) -> None:
            closed.append(True)

    async def fails(engine: object, **kwargs: object) -> str:
        raise ConnectionResetError("CANARY")

    monkeypatch.setattr(seed, "make_engine", lambda settings: Engine())
    monkeypatch.setattr(seed, "issue_key", fails)

    exit_code = seed.main(ARGUMENTS, SETTINGS)
    printed = capsys.readouterr()

    assert exit_code == 1
    assert closed == [True]
    assert printed.out == ""
    assert printed.err == "error: database failure (ConnectionResetError); no key issued\n"
