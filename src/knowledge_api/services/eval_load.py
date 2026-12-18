"""Loading the eval corpus into its database, and checking it: `make eval-load`.

The rules are in `eval/loading.py`. Three steps, each its own function:

- `prepare_corpus` (no database): the corpus checks against its manifest, every document passes
  the upload's checks with the bytes the manifest hashed, and every golden caller names a tenant
  and groups the manifest has.
- `load_eval_corpus`: the database must be at the expected migration revision and hold a subset
  of what loading now would store (`find_inventory_problem`: no other document, chunking or
  embedding model); otherwise it stops before any document is stored. Then the loader and
  caller principals are provisioned and each document is uploaded through `DocumentService`, as
  the API would: one transaction per document, and one already there is found and left alone.
  A failure part way leaves the documents stored so far, each of them correct; loading again
  stores the rest. Last, `verify_eval_database`.
- `verify_eval_database`: the database holds exactly the manifest, chunked and embedded as now,
  and each caller principal is in exactly its groups. The harness calls it before every run, so
  a partial load is never measured.

One load at a time: two at once can both store the same document (`DocumentService` does not
lock), and the check then refuses the database.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.data.api_keys import select_named_principal
from knowledge_api.data.inventory import select_document_inventory
from knowledge_api.data.revision import EXPECTED_REVISION, select_migration_revisions
from knowledge_api.domain.documents import NewDocument, new_document, parse_upload_headers
from knowledge_api.domain.errors import DomainError
from knowledge_api.domain.principal import Principal
from knowledge_api.eval.corpus import CorpusError, Manifest, ManifestEntry, check_corpus
from knowledge_api.eval.loading import (
    DROP_COMMAND,
    LOADER_PRINCIPAL,
    MEDIA_TYPE,
    Caller,
    LoadError,
    StoredDocumentShape,
    caller_principal_name,
    check_callers,
    find_inventory_problem,
    golden_callers,
    tenant_groups,
)
from knowledge_api.eval.schema import GoldenSet
from knowledge_api.providers.protocols import Embedder
from knowledge_api.services.documents import DocumentService
from knowledge_api.services.provisioning import provision_principal


@dataclass(frozen=True)
class PreparedCorpus:
    manifest: Manifest
    uploads: Mapping[str, NewDocument]  # by manifest path
    callers: tuple[Caller, ...]


@dataclass(frozen=True)
class LoadReport:
    stored: int  # documents stored by this load
    present: int  # documents found already stored
    callers: int  # caller principals


def prepare_corpus(corpus_root: Path, golden: GoldenSet) -> PreparedCorpus:
    """The checked corpus as uploads, and the golden callers. Reads files, not the database."""
    try:
        manifest = check_corpus(corpus_root)
    except CorpusError as error:
        raise LoadError(f"the corpus fails its check: {error}") from None
    uploads = {entry.path: _upload(corpus_root, entry) for entry in manifest.entries}
    callers = tuple(golden_callers(golden))
    check_callers(callers, manifest)
    return PreparedCorpus(manifest=manifest, uploads=uploads, callers=callers)


async def load_eval_corpus(
    engine: AsyncEngine,
    embedder: Embedder,
    corpus: PreparedCorpus,
    *,
    chunk_max_chars: int,
    max_chunks_per_document: int,
) -> LoadReport:
    async with engine.connect() as connection:
        await _require_revision(connection)
        inventory = await select_document_inventory(connection)
    _refuse(_problem(inventory, corpus, chunk_max_chars, embedder.model_id))

    loaders: dict[str, Principal] = {}
    for tenant, groups in sorted(tenant_groups(corpus.manifest).items()):
        loaders[tenant] = await provision_principal(
            engine, tenant=tenant, principal=LOADER_PRINCIPAL, groups=groups
        )
    for tenant, caller_groups in corpus.callers:
        await provision_principal(
            engine,
            tenant=tenant,
            principal=caller_principal_name(caller_groups),
            groups=caller_groups,
        )

    service = DocumentService(
        engine,
        embedder,
        chunk_max_chars=chunk_max_chars,
        max_chunks_per_document=max_chunks_per_document,
    )
    stored = 0
    for entry in corpus.manifest.entries:
        try:
            result = await service.create(loaders[entry.tenant], corpus.uploads[entry.path])
        except DomainError as error:
            raise LoadError(f"{entry.path}: the upload failed ({error.code.value})") from None
        stored += result.created

    await verify_eval_database(
        engine, corpus, chunk_max_chars=chunk_max_chars, model_id=embedder.model_id
    )
    return LoadReport(
        stored=stored,
        present=len(corpus.manifest.entries) - stored,
        callers=len(corpus.callers),
    )


async def verify_eval_database(
    engine: AsyncEngine, corpus: PreparedCorpus, *, chunk_max_chars: int, model_id: str
) -> dict[Caller, Principal]:
    """Each caller's principal, once the database is checked to hold exactly the corpus.

    Read only. `LoadError` when the database is at another revision, holds anything the manifest
    does not list or lacks anything it does, is chunked or embedded otherwise, or a caller
    principal is missing or in other groups than its own.
    """
    principals: dict[Caller, Principal] = {}
    async with engine.connect() as connection:
        await _require_revision(connection)
        inventory = await select_document_inventory(connection)
        for tenant, caller_groups in corpus.callers:
            name = caller_principal_name(caller_groups)
            found = await select_named_principal(connection, tenant, name)
            if found is None:
                raise LoadError(
                    f"{tenant}: caller principal {name} is missing: run `make eval-load`"
                )
            # As sets: SQL and Python may order hyphenated slugs differently.
            if set(found.group_slugs) != set(caller_groups):
                _refuse(f"{tenant}: caller principal {name} is in other groups than its own")
            principals[(tenant, caller_groups)] = found.principal
    _refuse(_problem(inventory, corpus, chunk_max_chars, model_id))
    stored = {document.title for document in inventory}
    missing = sorted(entry.path for entry in corpus.manifest.entries if entry.path not in stored)
    if missing:
        raise LoadError(
            f"{missing[0]}: not stored ({len(missing)} documents missing): run `make eval-load`"
        )
    return principals


async def _require_revision(connection: AsyncConnection) -> None:
    revisions = await select_migration_revisions(connection)
    if revisions != [EXPECTED_REVISION]:
        raise LoadError(
            f"the eval database is not at revision {EXPECTED_REVISION}: run `make eval-db`"
        )


def _upload(corpus_root: Path, entry: ManifestEntry) -> NewDocument:
    try:
        headers = parse_upload_headers(
            content_type=MEDIA_TYPE, title=entry.path, groups=",".join(entry.groups)
        )
        upload = new_document(headers, (corpus_root / entry.path).read_bytes())
    except DomainError as error:
        raise LoadError(f"{entry.path}: an upload would refuse it ({error.code.value})") from None
    except OSError as error:
        raise LoadError(f"{entry.path}: cannot be read ({type(error).__name__})") from None
    # Read twice (once by the check): a file changed in between would be stored as it is now.
    if upload.checksum_sha256 != entry.sha256:
        raise LoadError(f"{entry.path}: changed since the corpus was checked")
    return upload


def _problem(
    inventory: Sequence[StoredDocumentShape],
    corpus: PreparedCorpus,
    chunk_max_chars: int,
    model_id: str,
) -> str | None:
    return find_inventory_problem(
        inventory,
        corpus.manifest,
        {path: upload.content for path, upload in corpus.uploads.items()},
        chunk_max_chars=chunk_max_chars,
        model_id=model_id,
    )


def _refuse(problem: str | None) -> None:
    if problem is not None:
        raise LoadError(
            f"{problem}; start the eval database over: `{DROP_COMMAND}`, then `make eval-db`"
        )
