"""The key format, its hash, and what counts as a presented key. No database here."""

import hashlib
import re

import pytest

from knowledge_api.domain.api_keys import (
    DUMMY_KEY_HASH,
    NewKey,
    PresentedKey,
    generate_key,
    hash_secret,
    parse_authorization,
    secret_matches,
)

PUBLIC_ID = "0123456789abcdef"
SECRET = "5e" * 32  # gitleaks:allow
KEY = f"kapi_{PUBLIC_ID}_{SECRET}"


def test_a_bearer_header_with_a_well_formed_key_is_parsed() -> None:
    assert parse_authorization(f"Bearer {KEY}") == PresentedKey(PUBLIC_ID, SECRET)


@pytest.mark.parametrize("scheme", ["bearer", "BEARER", "BeArEr"])
def test_the_scheme_is_not_case_sensitive(scheme: str) -> None:
    assert parse_authorization(f"{scheme} {KEY}") == PresentedKey(PUBLIC_ID, SECRET)


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "Bearer",
        "Bearer ",
        KEY,
        f"Basic {KEY}",
        f"Bearer  {KEY}",
        f"Bearer {KEY} ",
        f"Bearer {KEY}\n",
        f"Bearer {KEY}0",
        f"Bearer {KEY[:-1]}",
        f"Bearer {KEY.upper()}",
        f"Bearer kapi_{PUBLIC_ID}",
        f"Bearer kapi_{PUBLIC_ID}_",
        f"Bearer kapi__{SECRET}",
        f"Bearer xapi_{PUBLIC_ID}_{SECRET}",
        f"Bearer kapi_{PUBLIC_ID[:-1]}g_{SECRET}",
        f"Bearer kapi_{PUBLIC_ID}_{SECRET[:-1]}g",
        "Bearer kapi_" + "a" * 100_000,
    ],
)
def test_anything_else_is_not_a_key(header: str | None) -> None:
    assert parse_authorization(header) is None


def test_the_stored_hash_is_the_lower_case_sha256_of_the_secret() -> None:
    assert hash_secret(SECRET) == hashlib.sha256(SECRET.encode()).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{64}", hash_secret(SECRET))


def test_a_secret_matches_only_its_own_hash() -> None:
    assert secret_matches(SECRET, hash_secret(SECRET))
    assert not secret_matches(SECRET, hash_secret("6f" * 32))
    assert not secret_matches(SECRET, DUMMY_KEY_HASH)
    assert not secret_matches(SECRET, "")


def test_a_new_key_has_the_documented_shape_and_256_bits_of_secret() -> None:
    key = generate_key()

    presented = parse_authorization(f"Bearer {key.plaintext}")
    assert presented is not None
    assert presented.public_id == key.public_id
    # 64 hex characters are 32 random bytes.
    assert len(presented.secret) == 64
    assert key.key_hash == hash_secret(presented.secret)


def test_what_is_stored_is_not_the_key() -> None:
    key = generate_key()
    secret = key.plaintext.rsplit("_", 1)[1]

    assert key.key_hash != secret
    assert secret not in key.key_hash
    assert secret not in key.public_id


def test_two_new_keys_differ() -> None:
    first, second = generate_key(), generate_key()

    assert first.public_id != second.public_id
    assert first.key_hash != second.key_hash


def test_a_secret_does_not_show_in_repr() -> None:
    key = generate_key()
    secret = key.plaintext.rsplit("_", 1)[1]

    assert secret not in repr(key)
    assert key.key_hash not in repr(key)
    assert secret not in repr(parse_authorization(f"Bearer {key.plaintext}"))
    assert SECRET not in repr(PresentedKey(PUBLIC_ID, SECRET))
    assert SECRET not in repr(NewKey(PUBLIC_ID, hash_secret(SECRET), KEY))
