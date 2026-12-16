"""Loading the eval corpus: the rules, without I/O (`services/eval_load.py` does the loading).

The corpus is loaded into its own database, `knowledge_api_eval`, on the server DATABASE_URL
names (PLAN P5-D1). Each tenant gets one loader principal in every group its documents need, so
it may upload them, and each distinct golden caller (tenant and groups) gets a principal in
exactly those groups, for the harness to ask as. Principals are named from their groups, so
loading again finds the same ones.

A database loaded once must not be loaded "again" under other settings: the documents would be
found as duplicates and kept, chunked and embedded as before, and a run would measure settings
it does not record. So before anything is stored, what the database holds is compared with what
loading would store now; any difference stops the load, and the database is made anew.
"""

import hashlib
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Final
from uuid import UUID

from sqlalchemy.engine import make_url

from knowledge_api.domain.chunking import chunk_document
from knowledge_api.domain.slugs import EVERYONE_GROUP
from knowledge_api.eval.corpus import Manifest
from knowledge_api.eval.schema import GoldenSet

EVAL_DATABASE: Final = "knowledge_api_eval"
LOADER_PRINCIPAL: Final = "eval-loader"
MEDIA_TYPE: Final = "text/markdown"
# How to start over when the loader refuses the database (nothing in the code drops it).
DROP_COMMAND: Final = f"docker compose exec postgres dropdb -U knowledge_api {EVAL_DATABASE}"

Caller = tuple[str, tuple[str, ...]]  # tenant, sorted groups


class LoadError(Exception):
    """The corpus cannot be loaded as it stands. The message names paths, slugs and settings."""


@dataclass(frozen=True)
class ChunkShape:
    """Where a stored chunk lies in its document, and which models it has a vector from."""

    ordinal: int
    char_start: int
    char_end: int
    heading_path: tuple[str, ...]
    model_ids: frozenset[str]


@dataclass(frozen=True)
class StoredDocumentShape:
    """A stored document without its text: who may read it, and how it is chunked."""

    id: UUID
    tenant: str
    title: str
    checksum_sha256: str
    groups: tuple[str, ...]
    chunks: tuple[ChunkShape, ...]


def eval_database_url(database_url: str) -> str:
    """`database_url` with its database replaced by the eval database: same server, same user."""
    return make_url(database_url).set(database=EVAL_DATABASE).render_as_string(hide_password=False)


def caller_principal_name(groups: Collection[str]) -> str:
    """A principal name for a caller in exactly `groups`, the same each time it is asked.

    A digest, not the group slugs joined: slugs hold hyphens, so `a-b` and `a`,`b` would join
    alike, and a long list would not fit the 64 characters a name may have.
    """
    digest = hashlib.sha256(",".join(sorted(set(groups))).encode("ascii")).hexdigest()
    return f"caller-{digest[:16]}"


def golden_callers(golden: GoldenSet) -> list[Caller]:
    return sorted(
        {(case.caller.tenant, tuple(sorted(case.caller.groups))) for case in golden.cases}
    )


def tenant_groups(manifest: Manifest) -> dict[str, set[str]]:
    """Each tenant's groups: `all`, and whichever groups its documents name."""
    groups: dict[str, set[str]] = {}
    for entry in manifest.entries:
        groups.setdefault(entry.tenant, {EVERYONE_GROUP}).update(entry.groups)
    return groups


def check_callers(callers: Iterable[Caller], manifest: Manifest) -> None:
    """Every caller belongs to a tenant of the manifest and names only groups it has."""
    groups = tenant_groups(manifest)
    for tenant, caller_groups in callers:
        if tenant not in groups:
            raise LoadError(f"a golden caller names tenant {tenant}, which has no documents")
        unknown = sorted(set(caller_groups) - groups[tenant])
        if unknown:
            raise LoadError(f"a golden caller of {tenant} names group {unknown[0]}, unknown there")


def find_inventory_problem(
    inventory: Iterable[StoredDocumentShape],
    manifest: Manifest,
    contents: Mapping[str, str],
    *,
    chunk_max_chars: int,
    model_id: str,
) -> str | None:
    """Why the database does not hold a subset of the manifest as loading now would store it.

    `contents` is each manifest path's text. None when every stored document is a manifest
    entry, once, with its bytes and groups, chunked at `chunk_max_chars` and embedded by
    `model_id`.
    """
    entries = {entry.path: entry for entry in manifest.entries}
    seen: set[str] = set()
    for stored in inventory:
        entry = entries.get(stored.title)
        if entry is None or entry.tenant != stored.tenant:
            return f"{stored.tenant}: a stored document is not in the manifest ({stored.title})"
        if stored.title in seen:
            return f"{stored.title}: stored twice"
        seen.add(stored.title)
        if stored.checksum_sha256 != entry.sha256:
            return f"{stored.title}: stored with other bytes than the manifest's"
        if set(stored.groups) != set(entry.groups):
            return f"{stored.title}: stored for other groups than the manifest's"
        expected = [
            (chunk.ordinal, chunk.char_start, chunk.char_end, chunk.heading_path)
            for chunk in chunk_document(
                contents[stored.title], MEDIA_TYPE, max_chars=chunk_max_chars
            )
        ]
        actual = [
            (chunk.ordinal, chunk.char_start, chunk.char_end, chunk.heading_path)
            for chunk in stored.chunks
        ]
        if actual != expected:
            return (
                f"{stored.title}: stored chunk boundaries differ from chunking at CHUNK_MAX_CHARS="
                f"{chunk_max_chars} (loaded with other chunk settings or another chunker)"
            )
        if any(model_id not in chunk.model_ids for chunk in stored.chunks):
            return f"{stored.title}: stored without vectors from {model_id}"
    return None
