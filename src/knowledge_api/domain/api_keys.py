"""API keys: their format, how one is created, and how a presented key is checked.

A key is `kapi_<public id>_<secret>`. The public id selects the stored row and is not secret. The
secret is 32 bytes from the operating system's random source, written as 64 hex characters. Only
its SHA-256 digest is stored: a fast hash is safe here because the secret is long and random, not
something a person chose.

No I/O here. Nothing in this module logs, and the types that hold a secret hide it from `repr`.
"""

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass, field
from typing import Final

_PREFIX: Final = "kapi"
_PUBLIC_ID_BYTES: Final = 8
_SECRET_BYTES: Final = 32
# Exact lengths: anything else is not one of our keys and is refused before any hashing or
# database work, whatever its size.
_KEY: Final = re.compile(
    rf"{_PREFIX}_([0-9a-f]{{{_PUBLIC_ID_BYTES * 2}}})_([0-9a-f]{{{_SECRET_BYTES * 2}}})"
)
_SCHEME: Final = "bearer"

# Compared against when the public id is unknown, so that case costs the same hash and
# comparison as a wrong secret for a known id. No secret hashes to it in practice.
DUMMY_KEY_HASH: Final = "0" * 64


@dataclass(frozen=True)
class PresentedKey:
    """A key as sent by a caller, already known to have the right shape."""

    public_id: str
    secret: str = field(repr=False)


@dataclass(frozen=True)
class NewKey:
    """A freshly created key: `plaintext` is shown once, `key_hash` is what gets stored."""

    public_id: str
    key_hash: str = field(repr=False)
    plaintext: str = field(repr=False)


def parse_authorization(header: str | None) -> PresentedKey | None:
    """The key from an `Authorization: Bearer <key>` header, or None for anything else."""
    if header is None:
        return None
    scheme, _, credentials = header.partition(" ")
    if scheme.lower() != _SCHEME:
        return None
    match = _KEY.fullmatch(credentials)
    if match is None:
        return None
    return PresentedKey(public_id=match.group(1), secret=match.group(2))


def hash_secret(secret: str) -> str:
    """The lower-case hex SHA-256 digest that is stored in place of the secret."""
    return hashlib.sha256(secret.encode("ascii")).hexdigest()


def secret_matches(secret: str, stored_hash: str) -> bool:
    # Constant-time: the comparison does not stop at the first differing character.
    return hmac.compare_digest(hash_secret(secret), stored_hash)


def generate_key() -> NewKey:
    public_id = secrets.token_hex(_PUBLIC_ID_BYTES)
    secret = secrets.token_hex(_SECRET_BYTES)
    return NewKey(
        public_id=public_id,
        key_hash=hash_secret(secret),
        plaintext=f"{_PREFIX}_{public_id}_{secret}",
    )
