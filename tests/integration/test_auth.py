"""API-key authentication through HTTP, against a real PostgreSQL."""

import hashlib
import re
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.api.dependencies import CurrentPrincipal
from knowledge_api.config import Settings
from knowledge_api.domain.api_keys import generate_key
from knowledge_api.domain.errors import MESSAGES, ErrorCode
from knowledge_api.services.provisioning import InvalidNameError, issue_key
from scripts import seed
from tests.integration.api_helpers import bearer, captured_log_text, capturing_all_logs, run_api
from tests.integration.conftest import run_with_engine
from tests.migration_helpers import migrate

WHOAMI = "/probe/whoami"
UNAUTHORIZED_BODY = {"error": {"code": "unauthorized", "message": MESSAGES[ErrorCode.UNAUTHORIZED]}}
KEY_SHAPE = r"kapi_[0-9a-f]{16}_[0-9a-f]{64}"


def add_whoami(app: FastAPI) -> None:
    """A route that needs a principal and only says who it got."""

    async def whoami(principal: CurrentPrincipal) -> dict[str, Any]:
        return {
            "id": str(principal.id),
            "tenant_id": str(principal.tenant_id),
            "group_ids": sorted(str(group_id) for group_id in principal.group_ids),
        }

    app.add_api_route(WHOAMI, whoami, methods=["GET"])


def with_another_secret(key: str) -> str:
    prefix, public_id, secret = key.split("_")
    other = "0" * 64 if secret != "0" * 64 else "1" * 64
    return f"{prefix}_{public_id}_{other}"


def test_a_valid_key_authenticates_as_its_principal_with_its_groups(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, dict[str, Any]]:
        add_whoami(app)
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await issue_key(engine, tenant="other", principal="alice", groups=["staff", "board"])
        async with engine.connect() as connection:
            row = await connection.execute(
                text(
                    "SELECT p.id, p.tenant_id, array_agg(g.slug ORDER BY g.slug) AS slugs, "
                    "array_agg(CAST(g.id AS text) ORDER BY CAST(g.id AS text)) AS group_ids "
                    "FROM principals p JOIN tenants t ON t.id = p.tenant_id "
                    "JOIN principal_groups pg ON pg.principal_id = p.id "
                    "JOIN groups g ON g.id = pg.group_id "
                    "WHERE t.slug = 'acme' GROUP BY p.id"
                )
            )
            expected = dict(row.mappings().one())
        return await client.get(WHOAMI, headers=bearer(key)), expected

    response, expected = run_api(db_settings_for(), scenario)

    assert response.status_code == 200
    # The seed puts every principal in the tenant's `all` group as well.
    assert expected["slugs"] == ["all", "staff"]
    assert response.json() == {
        "id": str(expected["id"]),
        "tenant_id": str(expected["tenant_id"]),
        "group_ids": expected["group_ids"],
    }


def test_every_authentication_failure_is_the_same_401(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> dict[str, httpx.Response]:
        add_whoami(app)
        key = await issue_key(engine, tenant="acme", principal="alice", groups=[])
        revoked = await issue_key(engine, tenant="acme", principal="bob", groups=[])
        async with engine.begin() as connection:
            await connection.execute(
                text("UPDATE api_keys SET revoked_at = now() WHERE public_id = :public_id"),
                {"public_id": revoked.split("_")[1]},
            )
        attempts: dict[str, dict[str, str]] = {
            "no header": {},
            "empty header": {"Authorization": ""},
            "another scheme": {"Authorization": f"Basic {key}"},
            "not a key": bearer("not-a-key"),
            "a key cut short": bearer(key[:-1]),
            "unknown key id": bearer(generate_key().plaintext),
            "wrong secret": bearer(with_another_secret(key)),
            "revoked key": bearer(revoked),
        }
        responses = {
            name: await client.get(WHOAMI, headers=headers) for name, headers in attempts.items()
        }
        # The cases above mean something only if the keys work when used correctly.
        assert (await client.get(WHOAMI, headers=bearer(key))).status_code == 200
        return responses

    responses = run_api(db_settings_for(), scenario)

    for name, response in responses.items():
        assert response.status_code == 401, name
        assert response.json() == UNAUTHORIZED_BODY, name
        assert response.headers["www-authenticate"] == "Bearer", name
    # Byte for byte, headers included: nothing tells one failure from another.
    assert len({response.content for response in responses.values()}) == 1
    assert len({tuple(sorted(response.headers.items())) for response in responses.values()}) == 1


def test_a_revoked_key_worked_until_it_was_revoked(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, int, int]:
        add_whoami(app)
        key = await issue_key(engine, tenant="acme", principal="alice", groups=[])
        other_key = await issue_key(engine, tenant="acme", principal="alice", groups=[])
        before = await client.get(WHOAMI, headers=bearer(key))
        async with engine.begin() as connection:
            await connection.execute(
                text("UPDATE api_keys SET revoked_at = now() WHERE public_id = :public_id"),
                {"public_id": key.split("_")[1]},
            )
        after = await client.get(WHOAMI, headers=bearer(key))
        # Revoking one key leaves the principal's other key valid.
        other = await client.get(WHOAMI, headers=bearer(other_key))
        return before.status_code, after.status_code, other.status_code

    assert run_api(db_settings_for(), scenario) == (200, 401, 200)


def test_a_principal_without_groups_authenticates_with_an_empty_group_set(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> httpx.Response:
        add_whoami(app)
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        async with engine.begin() as connection:
            await connection.execute(text("DELETE FROM principal_groups"))
        return await client.get(WHOAMI, headers=bearer(key))

    response = run_api(db_settings_for(), scenario)

    assert response.status_code == 200
    assert response.json()["group_ids"] == []


def test_only_the_hash_of_a_key_is_stored(db_settings_for: Callable[..., Settings]) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[str, list[str]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        async with engine.connect() as connection:
            rows = await connection.execute(text("SELECT CAST(k AS text) FROM api_keys AS k"))
            return key, [str(row) for row in rows.scalars()]

    key, rows = run_api(db_settings_for(), scenario)

    _, public_id, secret = key.split("_")
    (row,) = rows
    assert secret not in row
    assert key not in row
    assert public_id in row
    assert hashlib.sha256(secret.encode()).hexdigest() in row


def test_a_key_never_appears_in_the_logs(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> list[str]:
        add_whoami(app)
        key = await issue_key(engine, tenant="acme", principal="alice", groups=[])
        wrong = with_another_secret(key)
        unknown = generate_key().plaintext
        assert (await client.get(WHOAMI, headers=bearer(key))).status_code == 200
        assert (await client.get(WHOAMI, headers=bearer(wrong))).status_code == 401
        assert (await client.get(WHOAMI, headers=bearer(unknown))).status_code == 401
        return [key, wrong, unknown]

    with capturing_all_logs(caplog) as rows:
        keys = run_api(db_settings_for(), scenario)

    # SQLAlchemy did try to log the stored hash, in the row that looking up a key returns.
    first_hash = hashlib.sha256(keys[0].split("_")[2].encode()).hexdigest()
    assert any(first_hash in row for row in rows)
    logged = captured_log_text(caplog)
    # The statements and the access lines are in the captured text, so it could have held a key.
    assert "INSERT INTO api_keys" in logged
    assert "FROM api_keys" in logged
    assert "GET /probe/whoami 200" in logged
    assert "GET /probe/whoami 401" in logged
    for key in keys:
        _, public_id, secret = key.split("_")
        assert secret not in logged
        assert hashlib.sha256(secret.encode()).hexdigest() not in logged
        assert public_id not in logged


def test_issuing_again_adds_a_key_and_no_duplicate_rows(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[bool, tuple[int, ...]]:
        first = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        second = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        async with engine.connect() as connection:
            counts = await connection.execute(
                text(
                    "SELECT (SELECT count(*) FROM tenants), (SELECT count(*) FROM groups), "
                    "(SELECT count(*) FROM principals), (SELECT count(*) FROM principal_groups), "
                    "(SELECT count(*) FROM api_keys)"
                )
            )
            return first != second, tuple(int(count) for count in counts.one())

    assert run_api(db_settings_for(), scenario) == (True, (1, 2, 1, 2, 2))


@pytest.mark.parametrize(
    ("tenant", "principal", "groups"),
    [
        ("Acme-CANARY", "alice", []),
        ("acme", "alice canary", []),
        ("acme", "alice", ["staff,canary"]),
        ("", "alice", []),
    ],
)
def test_a_name_that_is_not_a_slug_is_refused_and_nothing_is_stored(
    tenant: str, principal: str, groups: list[str], db_settings_for: Callable[..., Settings]
) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> int:
        with pytest.raises(InvalidNameError) as caught:
            await issue_key(engine, tenant=tenant, principal=principal, groups=groups)
        assert "canary" not in str(caught.value).lower()
        async with engine.connect() as connection:
            return int(
                (await connection.execute(text("SELECT count(*) FROM tenants"))).scalar_one()
            )

    assert run_api(db_settings_for(), scenario) == 0


async def nothing(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> None:
    return None


@pytest.mark.parametrize(
    ("groups_argument", "expected_groups"),
    [
        (["--groups", "staff, board"], ["all", "board", "staff"]),
        (["--groups", ""], ["all"]),
        (["--groups", "staff,"], ["all", "staff"]),
        ([], ["all"]),
    ],
    ids=["two groups", "empty, as make passes it", "trailing comma", "not given"],
)
def test_the_seed_script_prints_one_working_key_and_nothing_else(
    groups_argument: list[str],
    expected_groups: list[str],
    db_settings_for: Callable[..., Settings],
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = db_settings_for()
    run_api(settings, nothing)  # freshly migrated, empty tables
    capsys.readouterr()  # whatever the migration printed is not the script's output

    exit_code = seed.main(["--tenant", "acme", "--principal", "alice", *groups_argument], settings)
    printed = capsys.readouterr()

    assert exit_code == 0
    assert printed.err == ""
    (key,) = printed.out.splitlines()
    assert re.fullmatch(KEY_SHAPE, key)

    async def use_the_key(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, list[str]]:
        add_whoami(app)
        response = await client.get(WHOAMI, headers=bearer(key))
        async with engine.connect() as connection:
            slugs = await connection.execute(text("SELECT slug FROM groups ORDER BY slug"))
            return response.status_code, [str(slug) for slug in slugs.scalars()]

    assert run_api(settings, use_the_key, fresh=False) == (200, expected_groups)


def test_the_seed_script_refuses_a_bad_name_without_printing_a_key(
    db_settings_for: Callable[..., Settings], capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = seed.main(["--tenant", "Not A Slug", "--principal", "alice"], db_settings_for())
    printed = capsys.readouterr()

    assert exit_code == 2
    assert printed.out == ""
    assert "Not A Slug" not in printed.err
    assert printed.err.startswith("error: ")


def test_the_seed_script_reports_an_unmigrated_database_in_one_line(
    db_settings_for: Callable[..., Settings], capsys: pytest.CaptureFixture[str]
) -> None:
    settings = db_settings_for()

    async def down(engine: AsyncEngine) -> None:
        await migrate(engine, "down", "base")

    run_with_engine(settings, down)
    capsys.readouterr()

    exit_code = seed.main(["--tenant", "acme", "--principal", "alice"], settings)
    printed = capsys.readouterr()

    assert exit_code == 1
    assert printed.out == ""
    # 42P01 is PostgreSQL's undefined_table. One line: no traceback, no statement, no names.
    assert printed.err == (
        "error: database failure (sqlalchemy.exc.ProgrammingError:42P01); no key issued\n"
    )
