"""The eval corpus: Markdown files committed under `eval/corpus/`, listed in `manifest.jsonl`.

Each manifest line is one document: where it is (`path`, relative to the corpus root, which is
also its title when it is loaded), who may read it (`tenant`, `groups`) and where it came from
(`repo` and `commit`, or `synthetic`). `sha256` is the digest of the file's bytes as committed.
The manifest is the eval's answer to "who may read what": the harness checks the API's retrieval
against it, not against the database the API reads (ADR 0004).

`check_corpus` holds the files and the manifest together. A file that changed, went missing or
is not listed fails, so a stray edit or a half-run import cannot change the corpus unnoticed.
A path with a hidden part (an editor's or a tool's folder or file) is never a document: the
manifest refuses one, and the check and the import leave such files alone.

Paths and digests appear in error messages; document text never does.
"""

import hashlib
from pathlib import Path, PurePosixPath
from typing import Annotated, Final, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, model_validator

from knowledge_api.domain.documents import TITLE_MAX_CHARS, new_document, parse_upload_headers
from knowledge_api.domain.errors import DomainError
from knowledge_api.domain.slugs import EVERYONE_GROUP
from knowledge_api.eval.jsonl import describe, parse_line
from knowledge_api.eval.schema import Slug

MANIFEST_NAME: Final = "manifest.jsonl"
# Explains the corpus; the only Markdown file under the root that is not a document.
CORPUS_README: Final = "README.md"
SYNTHETIC_REPO: Final = "synthetic"
_MEDIA_TYPE: Final = "text/markdown"

# Printable ASCII ending in `.md`, at most as long as a title may be: the path is the title.
_PATH = rf"^[ -~]{{1,{TITLE_MAX_CHARS - 3}}}\.md$"
CorpusPath = Annotated[str, Field(pattern=_PATH)]
CommitId = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class CorpusError(ValueError):
    """The corpus or its manifest is not valid. The message names the line or path."""


def is_hidden(path: str) -> bool:
    """Whether a `/`-separated relative path has a part starting with a dot."""
    return any(part.startswith(".") for part in path.split("/"))


class _Schema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class ManifestEntry(_Schema):
    path: CorpusPath
    tenant: Slug
    # One group: the tenant's `all`, or its restricted group and not `all` as well (PLAN P5-D6,
    # chosen by Max 2026-12-15).
    groups: tuple[Slug, ...] = Field(min_length=1, max_length=1)
    repo: Slug
    commit: CommitId | None
    sha256: Digest
    synthetic: StrictBool

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        parts = PurePosixPath(self.path).parts
        if (
            "\\" in self.path
            or self.path.startswith("/")
            or any(part in ("", ".", "..") for part in self.path.split("/"))
        ):
            raise ValueError("path must be relative, with no empty, `.` or `..` part")
        if is_hidden(self.path):
            raise ValueError("path must have no hidden part")
        if self.synthetic:
            if self.repo != SYNTHETIC_REPO or self.commit is not None:
                raise ValueError(f"a synthetic document has repo {SYNTHETIC_REPO!r}, no commit")
            if parts[:2] != (SYNTHETIC_REPO, self.tenant) or len(parts) < 3:
                raise ValueError("a synthetic document lives under synthetic/<tenant>/")
        else:
            if self.repo == SYNTHETIC_REPO or self.commit is None:
                raise ValueError("a copied document names its repository and commit")
            if parts[0] != self.repo or len(parts) < 2:
                raise ValueError("a copied document lives under <repo>/")
        return self


class Manifest(_Schema):
    entries: tuple[ManifestEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _paths_unique_one_tenant_per_repo(self) -> Self:
        paths: set[str] = set()
        tenant_of: dict[str, str] = {}
        restricted_group_of: dict[str, str] = {}
        for entry in self.entries:
            if entry.path in paths:
                raise ValueError(f"{entry.path}: listed twice")
            paths.add(entry.path)
            # Each tenant has one restricted group (PLAN P5-D6) besides `all`.
            (group,) = entry.groups
            if group != EVERYONE_GROUP and (
                restricted_group_of.setdefault(entry.tenant, group) != group
            ):
                raise ValueError(f"{entry.path}: a second restricted group in {entry.tenant}")
            if entry.synthetic:
                continue
            # One repository belongs to one tenant, as in CONTEXT §2 (banking, platform).
            if tenant_of.setdefault(entry.repo, entry.tenant) != entry.tenant:
                raise ValueError(f"{entry.path}: repository {entry.repo} in two tenants")
        return self


def parse_manifest(text: str) -> Manifest:
    entries: list[ManifestEntry] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        try:
            entries.append(ManifestEntry.model_validate(parse_line(line, line_no, CorpusError)))
        except ValidationError as exc:
            raise CorpusError(f"line {line_no}: {describe(exc)}") from None
    try:
        return Manifest(entries=tuple(entries))
    except ValidationError as exc:
        raise CorpusError(f"manifest: {describe(exc)}") from None


def check_corpus(root: Path) -> Manifest:
    """The manifest, after checking that it and the files under `root` agree exactly."""
    try:
        manifest = parse_manifest((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CorpusError(f"no {MANIFEST_NAME} in the corpus") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CorpusError(f"{MANIFEST_NAME}: cannot be read ({type(exc).__name__})") from None
    listed = {entry.path for entry in manifest.entries}
    for entry in manifest.entries:
        try:
            body = (root / entry.path).read_bytes()
        except FileNotFoundError:
            raise CorpusError(f"{entry.path}: listed but missing") from None
        except OSError as exc:
            raise CorpusError(f"{entry.path}: cannot be read ({type(exc).__name__})") from None
        if hashlib.sha256(body).hexdigest() != entry.sha256:
            raise CorpusError(f"{entry.path}: content differs from its sha256 in the manifest")
        try:
            # What an upload checks: the headers the loader will send (the path is the title),
            # then the body (UTF-8, no NUL, not empty). Size and chunk caps are left to the upload.
            headers = parse_upload_headers(
                content_type=_MEDIA_TYPE, title=entry.path, groups=",".join(entry.groups)
            )
            new_document(headers, body)
        except DomainError as error:
            raise CorpusError(
                f"{entry.path}: an upload would refuse it ({error.code.value})"
            ) from None
    for path in sorted(root.rglob("*.md")):
        relative = path.relative_to(root).as_posix()
        if relative != CORPUS_README and not is_hidden(relative) and relative not in listed:
            raise CorpusError(f"{relative}: in the corpus but not in the manifest")
    return manifest
