"""Copy the eval corpus from its repositories and write its manifest: `make eval-corpus`.

`eval/corpus/sources.json` pins what is copied: for each tenant, its repositories and the commit
to read from each, and the one restricted group with the documents only it may read (PLAN
P5-D6). From each repository the script takes `README.md` and `docs/**/*.md` as they are in that
commit, read from git's objects, so uncommitted edits in a working tree never reach the corpus,
and writes them to `eval/corpus/<repo>/<path>`. The synthetic documents written by hand under
`eval/corpus/synthetic/<tenant>/` are listed too. Every document is readable by its tenant's
`all` group unless it is restricted, in which case only the restricted group reads it.

Everything is read and checked in memory first: a missing repository or commit, a pinned id
that is not a commit, a file git stores as a link or a submodule, a repository with no
documents, a restricted path that is not copied, two paths that differ only in case. Only then
are the files written, and the manifest last; the written corpus is checked once more
(`check_corpus`). A file left over from an earlier import that is no longer copied fails that
check, to be removed by hand. A write that fails part way leaves files that no longer match the
old manifest, so the check fails until the import is run again.

A path with a hidden part (`.github/`, an editor's folder) is not a document and is skipped.

`make eval-corpus REPOS_DIR=..` reads the repositories from the folder that holds them.

Prints paths, ids and counts, never document text. Exit 0 when the corpus was written and
checked; 2 when it cannot be. 1 is left to Python.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from knowledge_api.domain.slugs import EVERYONE_GROUP
from knowledge_api.eval.corpus import (
    MANIFEST_NAME,
    SYNTHETIC_REPO,
    CommitId,
    CorpusError,
    Manifest,
    ManifestEntry,
    check_corpus,
    is_hidden,
)
from knowledge_api.eval.jsonl import describe, parse_file
from knowledge_api.eval.schema import Slug

CORPUS_ROOT: Final = Path(__file__).resolve().parents[1] / "eval" / "corpus"
SOURCES_NAME: Final = "sources.json"
EXIT_OK: Final = 0
EXIT_CANNOT_RUN: Final = 2
# A file as git stores it: plain or executable. A link (120000) would be copied as the text of
# its target path, and a submodule (160000) has no text here at all.
_REGULAR_FILE_MODES: Final = frozenset({"100644", "100755"})


class _Schema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class Restricted(_Schema):
    group: Slug
    paths: tuple[str, ...] = Field(min_length=1)

    @field_validator("group")
    @classmethod
    def _not_everyone(cls, group: str) -> str:
        if group == EVERYONE_GROUP:
            raise ValueError(f"the restricted group cannot be {EVERYONE_GROUP!r}")
        return group


class TenantSources(_Schema):
    repositories: dict[Slug, CommitId] = Field(min_length=1)
    restricted: Restricted


class Sources(_Schema):
    tenants: dict[Slug, TenantSources] = Field(min_length=1)


class CannotRunError(Exception):
    """The corpus cannot be written as `sources.json` asks; the message says why, in one line."""


def _git(repository: Path, *arguments: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), *arguments], capture_output=True, check=False
        )
    except FileNotFoundError:
        raise CannotRunError("git not found") from None
    if result.returncode != 0:
        # git's own first line names the object or path it could not use, never file text.
        lines = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        reason = lines[0] if lines else "no message"
        raise CannotRunError(
            f"{repository.name}: git {arguments[0]} failed (exit {result.returncode}: {reason})"
        )
    return result.stdout


def _is_corpus_file(path: str) -> bool:
    # The files the phase 1 spike and `make chunk-tokens` read.
    return not is_hidden(path) and (
        path == "README.md" or (path.startswith("docs/") and path.endswith(".md"))
    )


def _corpus_blobs(repository: Path, repo: str, commit: str) -> list[tuple[str, str]]:
    """`(path, blob id)` of each corpus file in the commit's tree, sorted by path."""
    blobs: list[tuple[str, str]] = []
    for record in _git(repository, "ls-tree", "-r", "-z", commit).split(b"\0"):
        if not record:
            continue
        # `<mode> <type> <id>\t<path>`; with `-z` the path is as stored, never quoted.
        meta, _, raw_path = record.partition(b"\t")
        path = raw_path.decode("utf-8", errors="surrogateescape")
        if not _is_corpus_file(path):
            continue
        if not path.isprintable() or not path.isascii():
            raise CannotRunError(f"{repo}: a corpus file name is not printable ASCII")
        mode, _, blob = meta.decode("ascii").split(" ")
        if mode not in _REGULAR_FILE_MODES:
            raise CannotRunError(f"{repo}/{path}: not a regular file in git (mode {mode})")
        blobs.append((path, blob))
    return sorted(blobs)


def _read(file: Path, corpus_path: str) -> bytes:
    try:
        return file.read_bytes()
    except OSError as exc:
        raise CannotRunError(f"{corpus_path}: cannot be read ({type(exc).__name__})") from None


def _write(target: Path, body: bytes, corpus_path: str) -> None:
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
    except OSError as exc:
        raise CannotRunError(f"{corpus_path}: cannot be written ({type(exc).__name__})") from None


def load_sources(root: Path) -> Sources:
    try:
        text = (root / SOURCES_NAME).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CannotRunError(f"no {SOURCES_NAME} in {root}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CannotRunError(f"{SOURCES_NAME}: cannot be read ({type(exc).__name__})") from None
    try:
        value = parse_file(text, SOURCES_NAME, ValueError)
    except ValueError as exc:
        raise CannotRunError(str(exc)) from None
    try:
        return Sources.model_validate(value)
    except ValidationError as exc:
        raise CannotRunError(f"{SOURCES_NAME}: {describe(exc)}") from None


def import_corpus(root: Path, repos_dir: Path) -> list[ManifestEntry]:
    """Copy the documents, write the manifest and check the corpus. Returns the entries."""
    sources = load_sources(root)
    entries: list[ManifestEntry] = []
    copies: dict[str, bytes] = {}  # corpus path -> bytes, written once all is checked
    for tenant, tenant_sources in sorted(sources.tenants.items()):
        restricted = set(tenant_sources.restricted.paths)
        # This tenant's own copies: a restricted path must be one of them, not another tenant's.
        copied: set[str] = set()
        for repo, commit in sorted(tenant_sources.repositories.items()):
            repository = repos_dir / repo
            if not (repository / ".git").exists():
                raise CannotRunError(f"{repo}: no git repository at {repository}")
            # An annotated tag's id would pass a `^{commit}` lookup, and the manifest would then
            # record the tag as the commit.
            kind = _git(repository, "cat-file", "-t", commit).strip().decode("ascii")
            if kind != "commit":
                raise CannotRunError(f"{repo}: {commit} is a {kind}, not a commit")
            blobs = _corpus_blobs(repository, repo, commit)
            if not blobs:
                raise CannotRunError(f"{repo}: no README.md or docs/**/*.md at {commit}")
            for path, blob in blobs:
                corpus_path = f"{repo}/{path}"
                body = _git(repository, "cat-file", "blob", blob)
                copies[corpus_path] = body
                copied.add(corpus_path)
                groups = (
                    (tenant_sources.restricted.group,)
                    if corpus_path in restricted
                    else (EVERYONE_GROUP,)
                )
                entries.append(_entry(corpus_path, tenant, groups, repo, commit, body))
        missing = sorted(restricted - copied)
        if missing:
            raise CannotRunError(f"{tenant}: restricted path {missing[0]} is not copied")
        for file in sorted((root / SYNTHETIC_REPO / tenant).glob("**/*.md")):
            corpus_path = file.relative_to(root).as_posix()
            if is_hidden(corpus_path):
                continue
            body = _read(file, corpus_path)
            entries.append(
                _entry(corpus_path, tenant, (EVERYONE_GROUP,), SYNTHETIC_REPO, None, body)
            )
    synthetic_root = root / SYNTHETIC_REPO
    if synthetic_root.exists():
        folders = (p for p in synthetic_root.iterdir() if p.is_dir() and not is_hidden(p.name))
        for folder in sorted(folders):
            if folder.name not in sources.tenants:
                raise CannotRunError(f"{SYNTHETIC_REPO}/{folder.name}: not a tenant")

    entries.sort(key=lambda entry: entry.path)
    # On a file system that ignores case (macOS by default) one would overwrite the other.
    seen: dict[str, str] = {}
    for entry in entries:
        other = seen.setdefault(entry.path.lower(), entry.path)
        if other != entry.path:
            raise CannotRunError(f"{entry.path}: differs from {other} only in case")
    try:
        Manifest(entries=tuple(entries))
    except ValidationError as exc:
        raise CannotRunError(f"manifest: {describe(exc)}") from None

    for corpus_path, body in sorted(copies.items()):
        _write(root / corpus_path, body, corpus_path)
    lines = [json.dumps(entry.model_dump(mode="json")) for entry in entries]
    _write(root / MANIFEST_NAME, ("\n".join(lines) + "\n").encode("utf-8"), MANIFEST_NAME)
    try:
        check_corpus(root)
    except CorpusError as error:
        raise CannotRunError(f"the written corpus fails its check: {error}") from None
    return entries


def _entry(
    path: str, tenant: str, groups: tuple[str, ...], repo: str, commit: str | None, body: bytes
) -> ManifestEntry:
    try:
        return ManifestEntry(
            path=path,
            tenant=tenant,
            groups=groups,
            repo=repo,
            commit=commit,
            sha256=hashlib.sha256(body).hexdigest(),
            synthetic=commit is None,
        )
    except ValidationError as exc:
        raise CannotRunError(f"{path}: {describe(exc)}") from None


def summary(entries: Sequence[ManifestEntry]) -> list[str]:
    counts = Counter((entry.tenant, entry.groups, entry.synthetic) for entry in entries)
    lines = [f"documents: {len(entries)}"]
    for (tenant, groups, synthetic), count in sorted(counts.items()):
        kind = "synthetic" if synthetic else "copied"
        lines.append(f"  {tenant} {','.join(groups)} {kind}: {count}")
    return lines


def main(argv: Sequence[str] | None = None, root: Path = CORPUS_ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--repos-dir", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        entries = import_corpus(root, arguments.repos_dir)
    except CannotRunError as error:
        print(f"cannot import the corpus: {error}", file=sys.stderr)
        return EXIT_CANNOT_RUN
    for line in summary(entries):
        print(line)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
