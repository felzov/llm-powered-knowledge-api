"""Measure the chunk cap against the embedding model's token limit: `make chunk-tokens`.

P3-D1 set `CHUNK_MAX_CHARS = 1500` on an assumption: that a chunk of that many characters stays
under the 512 tokens bge-small-en-v1.5 reads. This script showed it did not, and the cap is now
1000 (ADR 0001); it is rerun whenever the cap or the documents change. Past the limit, fastembed
truncates and the end of the chunk is not embedded, so it cannot be found by what it says there.
This checks the assumption on real Markdown files, the way an upload would treat them: the
upload's own rules and limits, the app's chunker and settings. It counts each chunk's tokens with
the model's own tokenizer, and embeds each file's chunks in one call through the app's adapter,
as an upload does, timing it.

Run by Max with the model from `make model`:
`make chunk-tokens REPOS="../banking-ledger-api ../banking-transaction-analytics"`. From each
repository it reads `README.md` and `docs/**/*.md`, the files the phase 1 spike read, and it
names the commit it read (`-dirty` with uncommitted edits, `-untracked` when files
it read are not in the commit).

Prints paths, positions and numbers, never document text.

fastembed counts tokens after its truncation, so a count never exceeds the limit: a chunk at the
limit was cut, or fills it exactly, and is counted as reaching it. The limit itself is measured
on a probe text before anything else, so the verdict cannot rest on a wrong constant.

The verdict on the cap counts only chunks within it: a code block is never cut, so one longer
than the cap is listed as a limitation that no cap changes.

Exit: 0 when every chunk within the cap is under the limit and every embedding call answered;
3 when there are findings (the verdict lines say which); 2 when it cannot run (no model, no such
repository, no files, nothing the upload accepts, a tokenizer with another limit). 1 is left to
Python: an error the script did not expect, with its traceback.
"""

import argparse
import asyncio
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, Final

from knowledge_api.config import Settings
from knowledge_api.domain.chunking import chunk_document
from knowledge_api.domain.documents import NewDocument, UploadHeaders, new_document
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.providers.errors import ProviderError, ProviderTimeoutError
from knowledge_api.providers.local_embedder import (
    MODEL_NAME,
    LocalEmbedder,
    ModelNotAvailableError,
    load_model,
)

EXIT_OK = 0
EXIT_CANNOT_RUN = 2
EXIT_FINDINGS = 3

# bge-small-en-v1.5's input, the special tokens included (fastembed's model description).
TOKEN_LIMIT: Final = 512
# A constant far longer than any limit: its count is the length the tokenizer cuts at.
LIMIT_PROBE: Final = "word " * 4 * TOKEN_LIMIT
LONGEST_SHOWN: Final = 10
NOT_TIMED: Final = "not timed: an earlier call timed out"

# What every measured file is uploaded as; the title and groups do not affect chunking.
_HEADERS: Final = UploadHeaders(
    title="measured", media_type="text/markdown", group_slugs=frozenset()
)
_STATUS: Final = {ErrorCode.INVALID_ENCODING: 422, ErrorCode.EMPTY_DOCUMENT: 422}


class CannotRunError(Exception):
    """The run cannot measure what it was asked to; the message says why, in one line."""


@dataclass(frozen=True)
class SourceFile:
    """A file to measure: its path as printed (repository name first), and its bytes."""

    name: str
    body: bytes


@dataclass(frozen=True)
class ChunkSize:
    file: str
    ordinal: int
    char_start: int
    chars: int
    tokens: int


@dataclass(frozen=True)
class Refused:
    file: str
    reason: str


@dataclass(frozen=True)
class Measured:
    chunks: list[ChunkSize]
    refused: list[Refused]
    # The texts of each accepted file's chunks, in order, for the embedding run; never printed.
    texts_by_file: dict[str, list[str]]


@dataclass(frozen=True)
class Timing:
    file: str
    chunks: int
    seconds: float
    failed: str | None = None


def collect_files(repositories: Sequence[Path]) -> list[SourceFile]:
    """`README.md` and `docs/**/*.md` of each repository, in a stable order.

    Every repository must add a file, and names must differ: the files are printed and keyed
    by repository name.
    """
    files: list[SourceFile] = []
    names: set[str] = set()
    for repository in repositories:
        if not repository.is_dir():
            raise CannotRunError(f"no such repository: {repository}")
        name = repository.resolve().name
        if name in names:
            raise CannotRunError(f"two repositories named {name}")
        names.add(name)
        readme = repository / "README.md"
        paths = [readme] if readme.is_file() else []
        paths += sorted(path for path in (repository / "docs").rglob("*.md") if path.is_file())
        if not paths:
            raise CannotRunError(f"no README.md or docs/**/*.md in {repository}")
        for path in paths:
            relative = path.relative_to(repository).as_posix()
            files.append(SourceFile(f"{name}/{relative}", path.read_bytes()))
    return files


def measure(
    files: Sequence[SourceFile],
    count_tokens: Callable[[str], int],
    settings: Settings,
) -> Measured:
    """Chunk each file as an upload would and count every chunk's tokens."""
    chunks: list[ChunkSize] = []
    refused: list[Refused] = []
    texts_by_file: dict[str, list[str]] = {}
    for file in files:
        accepted = _accept(file.body, settings)
        if isinstance(accepted, str):
            refused.append(Refused(file.name, accepted))
            continue
        pieces = chunk_document(
            accepted.content, accepted.media_type, max_chars=settings.chunk_max_chars
        )
        if len(pieces) > settings.max_chunks_per_document:
            refused.append(Refused(file.name, f"chunk count {len(pieces)} (413 too_many_chunks)"))
            continue
        texts_by_file[file.name] = [piece.text for piece in pieces]
        chunks += [
            ChunkSize(
                file.name,
                piece.ordinal,
                piece.char_start,
                len(piece.text),
                count_tokens(piece.text),
            )
            for piece in pieces
        ]
    return Measured(chunks, refused, texts_by_file)


def _accept(body: bytes, settings: Settings) -> NewDocument | str:
    # The upload's checks: its size cap (enforced while the body streams in), then the domain's
    # own rules, so that only files the API would store are measured.
    if len(body) > settings.max_document_bytes:
        return f"{len(body)} bytes (413 payload_too_large)"
    try:
        return new_document(_HEADERS, body)
    except DomainError as error:
        return f"{_STATUS.get(error.code, 400)} {error.code.value}"


async def time_embedding(
    embedder: LocalEmbedder, texts_by_file: dict[str, list[str]]
) -> list[Timing]:
    """One embedding call per file, through the app's adapter, as an upload makes it.

    After a timeout the model's one thread runs that call on, and a next call would wait behind
    it, measuring the wait: the files after it are listed as not timed.
    """
    timings: list[Timing] = []
    timed_out = False
    for name, texts in texts_by_file.items():
        if timed_out:
            timings.append(Timing(name, len(texts), 0.0, NOT_TIMED))
            continue
        started = time.perf_counter()
        failed: str | None = None
        try:
            await embedder.embed_documents(texts)
        except ProviderError as error:
            failed = type(error).__name__
            timed_out = isinstance(error, ProviderTimeoutError)
        timings.append(Timing(name, len(texts), time.perf_counter() - started, failed))
    return timings


def _within_cap_at_limit(measured: Measured, settings: Settings) -> list[ChunkSize]:
    return [
        chunk
        for chunk in measured.chunks
        if chunk.chars <= settings.chunk_max_chars and chunk.tokens >= TOKEN_LIMIT
    ]


def has_findings(measured: Measured, timings: Sequence[Timing], settings: Settings) -> bool:
    """A chunk the cap allows reaches the limit, or an embedding call failed or was not made."""
    failed = any(timing.failed is not None for timing in timings)
    return failed or bool(_within_cap_at_limit(measured, settings))


def report(
    measured: Measured, timings: Sequence[Timing], settings: Settings, header: Sequence[str]
) -> list[str]:
    """The lines to print: paths, positions and numbers only."""
    cap = settings.chunk_max_chars
    lines = [*header]
    lines.append(
        f"settings: CHUNK_MAX_CHARS={cap} "
        f"MAX_CHUNKS_PER_DOCUMENT={settings.max_chunks_per_document} "
        f"MAX_DOCUMENT_BYTES={settings.max_document_bytes} "
        f"EMBED_TIMEOUT_S={settings.embed_timeout_s:g}"
    )
    lines.append(
        f"files: {len(measured.texts_by_file)} measured, {len(measured.refused)} refused "
        "by the upload rules"
    )
    lines += [f"  refused {refusal.file}: {refusal.reason}" for refusal in measured.refused]
    chunks = measured.chunks
    if not chunks:
        lines.append("chunk count: 0")
        return lines
    within = [chunk for chunk in chunks if chunk.chars <= cap]
    over_cap = [chunk for chunk in chunks if chunk.chars > cap]
    chars = [chunk.chars for chunk in chunks]
    tokens = [chunk.tokens for chunk in chunks]
    lines.append(
        f"chunk count: {len(chunks)}; "
        f"chars median {statistics.median(chars):g}, max {max(chars)}; "
        f"tokens median {statistics.median(tokens):g}, max {max(tokens)}"
    )
    if within:
        most = max(chunk.tokens for chunk in within)
        lines.append(f"most tokens in a chunk within the cap: {most}")
    untruncated = [chunk for chunk in chunks if 0 < chunk.tokens < TOKEN_LIMIT]
    if untruncated:
        fewest = min(chunk.chars / chunk.tokens for chunk in untruncated)
        lines.append(f"fewest characters per token below the limit: {fewest:.2f}")
    lines.append(f"chunk count over CHUNK_MAX_CHARS (a code block, never cut): {len(over_cap)}")
    lines.append(f"longest {LONGEST_SHOWN} by tokens (tokens, chars, file #ordinal @offset):")
    longest = sorted(chunks, key=lambda chunk: (-chunk.tokens, -chunk.chars, chunk.file))
    lines += [_describe(chunk) for chunk in longest[:LONGEST_SHOWN]]
    at_limit = _within_cap_at_limit(measured, settings)
    lines.append(f"chunk count within the cap at the {TOKEN_LIMIT}-token limit: {len(at_limit)}")
    lines += [_describe(chunk) for chunk in at_limit]
    blocks = [chunk for chunk in over_cap if chunk.tokens >= TOKEN_LIMIT]
    lines.append(
        f"code blocks over the cap at the {TOKEN_LIMIT}-token limit "
        f"(their end is not embedded, whatever the cap): {len(blocks)}"
    )
    lines += [_describe(chunk) for chunk in blocks]
    lines += _timing_lines(timings)
    lines += _verdicts(at_limit, timings, cap)
    return lines


def _describe(chunk: ChunkSize) -> str:
    position = f"{chunk.file} #{chunk.ordinal} @{chunk.char_start}"
    return f"  {chunk.tokens:4d} {chunk.chars:6d}  {position}"


def _timing_lines(timings: Sequence[Timing]) -> list[str]:
    if not timings:
        return []
    answered = [timing for timing in timings if timing.failed is None]
    failures = [timing for timing in timings if timing.failed is not None]
    figures = "no call answered"
    if answered:
        slowest = max(answered, key=lambda timing: timing.seconds)
        per_chunk = [timing.seconds / timing.chunks for timing in answered if timing.chunks]
        figures = (
            f"{sum(timing.seconds for timing in answered):.1f} s in all; "
            f"slowest {slowest.seconds:.2f} s for {slowest.chunks} chunk(s) ({slowest.file}); "
            f"median {statistics.median(per_chunk) * 1000:.0f} ms per chunk"
        )
    lines = [f"embedding, one call per file: {figures}; failed or not timed: {len(failures)}"]
    lines += [f"  failed {timing.file}: {timing.failed}" for timing in failures]
    return lines


def _verdicts(at_limit: Sequence[ChunkSize], timings: Sequence[Timing], cap: int) -> list[str]:
    if at_limit:
        verdicts = [
            f"verdict: {len(at_limit)} chunk(s) within the cap reach {TOKEN_LIMIT} tokens; "
            f"CHUNK_MAX_CHARS={cap} is too high for these files"
        ]
    else:
        verdicts = [
            f"verdict: every chunk within CHUNK_MAX_CHARS={cap} is under {TOKEN_LIMIT} tokens"
        ]
    failures = sum(timing.failed is not None for timing in timings)
    if failures:
        verdicts.append(
            f"verdict: {failures} embedding call(s) failed or were not timed; "
            "those uploads would get 503 or 504"
        )
    return verdicts


def _header(repositories: Sequence[Path], files: Sequence[SourceFile]) -> list[str]:
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    read = []
    for repository in repositories:
        name = repository.resolve().name
        count = sum(file.name.startswith(f"{name}/") for file in files)
        read.append(f"{name}@{revision(repository)} ({count} files)")
    return [
        f"check_chunk_tokens {stamp}",
        f"model {MODEL_NAME} | fastembed {version('fastembed')} | "
        f"onnxruntime {version('onnxruntime')} | python {platform.python_version()} | "
        f"{platform.platform()}",
        f"repositories: {' '.join(read)}",
        f"token limit {TOKEN_LIMIT}, measured on a probe text",
    ]


def revision(repository: Path) -> str:
    """The commit read, so that the run can be repeated from it; `unknown` outside git.

    `-dirty` when tracked files hold uncommitted edits; `-untracked` when the files read include
    some that are not in the commit (untracked or ignored, under `docs/` or the README).
    """
    described = _git(repository, "describe", "--always", "--dirty", "--abbrev=12")
    if described is None:
        return "unknown"
    if described.endswith("-dirty"):
        return described
    outside = _git(
        repository,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--ignored",
        "--",
        "README.md",
        "docs",
    )
    return f"{described}-untracked" if outside else described


def _git(repository: Path, *arguments: str) -> str | None:
    """The command's output, stripped; `None` if git is missing or the command fails."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count the tokens of each chunk of Markdown files with the embedding model."
    )
    parser.add_argument("repositories", nargs="+", type=Path, help="repository directories")
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    *,
    load: Callable[[Path], Any] = load_model,
) -> int:
    arguments = _arguments(argv)
    resolved = settings if settings is not None else Settings()
    try:
        files = collect_files(arguments.repositories)
        # Built first: what it asks of the machine (git, package versions) fails before the work.
        header = _header(arguments.repositories, files)
        model = load(resolved.model_cache_dir)
        limit = model.token_count(LIMIT_PROBE)
        if limit != TOKEN_LIMIT:
            raise CannotRunError(f"the tokenizer cuts at {limit} tokens, not {TOKEN_LIMIT}")
    except (CannotRunError, ModelNotAvailableError) as error:
        print(f"check_chunk_tokens: {error}", file=sys.stderr)
        return EXIT_CANNOT_RUN
    measured = measure(files, model.token_count, resolved)
    if not measured.chunks:
        for line in report(measured, [], resolved, header):
            print(line)
        print("check_chunk_tokens: no file passed the upload rules", file=sys.stderr)
        return EXIT_CANNOT_RUN
    embedder = LocalEmbedder(model, timeout_s=resolved.embed_timeout_s)
    try:
        timings = asyncio.run(time_embedding(embedder, measured.texts_by_file))
    finally:
        embedder.close()
    for line in report(measured, timings, resolved, header):
        print(line)
    return EXIT_FINDINGS if has_findings(measured, timings, resolved) else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
