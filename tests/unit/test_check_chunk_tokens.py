"""`make chunk-tokens` with a stub model: no model file, no network."""

import asyncio
import subprocess
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest

from knowledge_api.config import Settings
from knowledge_api.domain.chunking import CHUNK_MAX_CHARS
from knowledge_api.providers.local_embedder import LocalEmbedder, ModelNotAvailableError
from scripts import check_chunk_tokens as script
from scripts.check_chunk_tokens import (
    TOKEN_LIMIT,
    CannotRunError,
    Measured,
    SourceFile,
    Timing,
    collect_files,
    measure,
    report,
    time_embedding,
)
from tests.api.helpers import NO_DATABASE
from tests.unit.test_local_embedder import StubModel

CANARY = "CANARY-chunk-4b1e"
FENCE = "```\n" + "z" * 3000 + "\n```"
EVERY_CHUNK_UNDER = f"verdict: every chunk within CHUNK_MAX_CHARS={CHUNK_MAX_CHARS} is under"


def settings(**values: Any) -> Settings:
    return Settings(_env_file=None, database_url=NO_DATABASE, **values)


def tokens(text: str) -> int:
    # About four characters a token, plus the two special tokens; truncated like fastembed's.
    return min(len(text) // 4 + 2, TOKEN_LIMIT)


class StubTokenModel(StubModel):
    """Counts tokens with `count`, truncated at `limit` as fastembed's tokenizer is."""

    def __init__(
        self, count: Callable[[str], int] = tokens, *, limit: int = TOKEN_LIMIT, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.count = count
        self.limit = limit

    def token_count(self, texts: str, batch_size: int = 1024) -> int:
        # The limit probe is far longer than any limit: it counts as truncated.
        counted = 10**6 if texts == script.LIMIT_PROBE else self.count(texts)
        return min(counted, self.limit)


def markdown(*sections: str) -> bytes:
    return "\n\n".join(sections).encode("utf-8")


def write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)


def measured_with(
    *bodies: bytes, count: Callable[[str], int] = tokens, limits: dict[str, int] | None = None
) -> Measured:
    files = [SourceFile(f"r/docs/{index}.md", body) for index, body in enumerate(bodies)]
    return measure(files, count, settings(**(limits or {})))


# --- collecting files


def test_readme_and_docs_markdown_are_collected_in_order(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    write(repository / "README.md", b"# R\n")
    write(repository / "docs" / "b.md", b"# B\n")
    write(repository / "docs" / "adr" / "0001-a.md", b"# A\n")
    # Not collected: other Markdown at the root (local notes, say) and other file types.
    write(repository / "CLAUDE.md", b"# local\n")
    write(repository / "docs" / "notes.txt", b"text\n")

    files = collect_files([repository])

    assert [file.name for file in files] == [
        "repo/README.md",
        "repo/docs/adr/0001-a.md",
        "repo/docs/b.md",
    ]
    assert files[0].body == b"# R\n"


def test_a_missing_repository_cannot_be_read(tmp_path: Path) -> None:
    with pytest.raises(CannotRunError, match="no such repository"):
        collect_files([tmp_path / "absent"])


def test_a_repository_without_markdown_cannot_be_read(tmp_path: Path) -> None:
    # A path with a typo in it, say: it must not be listed as read while adding nothing.
    write(tmp_path / "full" / "README.md", b"# R\n")
    (tmp_path / "empty" / "src").mkdir(parents=True)

    with pytest.raises(CannotRunError, match=r"no README\.md or docs"):
        collect_files([tmp_path / "full", tmp_path / "empty"])


def test_two_repositories_of_one_name_cannot_be_told_apart(tmp_path: Path) -> None:
    write(tmp_path / "a" / "repo" / "README.md", b"# A\n")
    write(tmp_path / "b" / "repo" / "README.md", b"# B\n")

    with pytest.raises(CannotRunError, match="two repositories named repo"):
        collect_files([tmp_path / "a" / "repo", tmp_path / "b" / "repo"])


# --- the upload's rules


def test_chunks_are_measured_as_an_upload_would_cut_them() -> None:
    body = markdown("# Title", "## One", "a" * 100, "## Two", "b" * 40)

    measured = measure([SourceFile("repo/README.md", body)], tokens, settings())

    assert [(chunk.ordinal, chunk.chars) for chunk in measured.chunks] == [
        (0, len("# Title\n\n")),
        (1, len("## One\n\n" + "a" * 100 + "\n\n")),
        (2, len("## Two\n\n" + "b" * 40)),
    ]
    assert [chunk.tokens for chunk in measured.chunks] == [
        tokens(text) for text in measured.texts_by_file["repo/README.md"]
    ]
    assert measured.refused == []


def test_the_cap_from_settings_is_the_one_applied() -> None:
    measured = measured_with(markdown("# T", "x" * 50, "y" * 50), limits={"chunk_max_chars": 60})

    assert len(measured.chunks) == 2
    assert all(chunk.chars <= 60 for chunk in measured.chunks)


@pytest.mark.parametrize(
    ("body", "limits", "reason"),
    [
        (b"x" * 11, {"max_document_bytes": 10}, "11 bytes (413 payload_too_large)"),
        (b"\xff\xfe", {}, "422 invalid_encoding"),
        (b"# a\x00", {}, "422 invalid_encoding"),
        (b"\xef\xbb\xbf \n", {}, "422 empty_document"),
        (
            markdown("# A", "## B", "## C"),
            {"max_chunks_per_document": 2},
            "chunk count 3 (413 too_many_chunks)",
        ),
    ],
)
def test_files_the_upload_refuses_are_listed_not_measured(
    body: bytes, limits: dict[str, int], reason: str
) -> None:
    measured = measured_with(body, limits=limits)

    assert measured.chunks == []
    assert measured.texts_by_file == {}
    assert [(refused.file, refused.reason) for refused in measured.refused] == [
        ("r/docs/0.md", reason)
    ]


@pytest.mark.parametrize(
    ("body", "limits"),
    [
        (b"# 10 bytes", {"max_document_bytes": 10}),
        (markdown("# A", "## B"), {"max_chunks_per_document": 2}),
    ],
)
def test_files_exactly_at_the_upload_limits_are_measured(
    body: bytes, limits: dict[str, int]
) -> None:
    # The API stores them: leaving them out would measure fewer files than it accepts.
    measured = measured_with(body, limits=limits)

    assert measured.refused == []
    assert measured.chunks != []


# --- the report and its verdict


def test_the_report_holds_numbers_and_paths_never_text() -> None:
    measured = measured_with(markdown("# T", CANARY * 10), markdown("# U", "plain"))

    lines = report(measured, [], settings(), ["header"])

    assert lines[0] == "header"
    assert CANARY not in "\n".join(lines)
    assert any("r/docs/0.md #0 @0" in line for line in lines)
    assert lines[-1] == f"{EVERY_CHUNK_UNDER} {TOKEN_LIMIT} tokens"


@pytest.mark.parametrize(("count", "findings"), [(TOKEN_LIMIT - 1, False), (TOKEN_LIMIT, True)])
def test_a_chunk_within_the_cap_at_the_limit_is_a_finding(count: int, findings: bool) -> None:
    measured = measured_with(markdown("# T", "short"), count=lambda _: count)

    lines = report(measured, [], settings(), [])

    assert script.has_findings(measured, [], settings()) is findings
    assert f"most tokens in a chunk within the cap: {count}" in lines
    if findings:
        assert f"chunk count within the cap at the {TOKEN_LIMIT}-token limit: 1" in lines
        assert lines[-1] == (
            f"verdict: 1 chunk(s) within the cap reach {TOKEN_LIMIT} tokens; "
            f"CHUNK_MAX_CHARS={CHUNK_MAX_CHARS} is too high for these files"
        )
    else:
        assert f"chunk count within the cap at the {TOKEN_LIMIT}-token limit: 0" in lines
        assert lines[-1].startswith(EVERY_CHUNK_UNDER)


def test_a_code_block_over_the_cap_at_the_limit_is_a_limitation_not_a_finding() -> None:
    # The chunker never cuts a code block: no cap would bring this one under the limit.
    measured = measured_with(markdown("# T", "short"), markdown("# F", FENCE))

    lines = report(measured, [], settings(), [])

    assert not script.has_findings(measured, [], settings())
    assert "chunk count over CHUNK_MAX_CHARS (a code block, never cut): 1" in lines
    assert (
        f"code blocks over the cap at the {TOKEN_LIMIT}-token limit "
        "(their end is not embedded, whatever the cap): 1"
    ) in lines
    assert any(line.startswith(f"   {TOKEN_LIMIT}") and "r/docs/1.md #1" in line for line in lines)
    assert lines[-1].startswith(EVERY_CHUNK_UNDER)


def test_the_fewest_characters_per_token_leave_out_truncated_chunks() -> None:
    # A truncated chunk's count is the limit, not its length: 600 characters over 512 counted
    # tokens (1.17) would pass for the densest text measured, and suggest far too low a cap.
    def count(text: str) -> int:
        return TOKEN_LIMIT if "z" in text else tokens(text)

    measured = measured_with(markdown("# T", "a" * 38), markdown("# F", "z" * 600), count=count)
    expected = min(
        chunk.chars / chunk.tokens for chunk in measured.chunks if chunk.tokens < TOKEN_LIMIT
    )

    lines = report(measured, [], settings(), [])

    assert expected > 3
    assert f"fewest characters per token below the limit: {expected:.2f}" in lines


def test_the_longest_ten_are_listed_longest_first() -> None:
    sections = [f"## S{index}\n\n" + "w" * (index * 10) for index in range(1, 13)]
    measured = measured_with(markdown("# T", *sections))

    lines = report(measured, [], settings(), [])

    start = lines.index("longest 10 by tokens (tokens, chars, file #ordinal @offset):") + 1
    listed = lines[start : start + 11]
    assert all(line.startswith("  ") for line in listed[:10])
    assert not listed[10].startswith("  ")
    assert listed[0].endswith(" #12 @" + listed[0].rsplit("@", 1)[1])
    assert " #3 @" in listed[9]


def test_without_chunks_the_report_says_so() -> None:
    measured = measured_with(b"\xff")

    lines = report(measured, [], settings(), [])

    assert lines[-1] == "chunk count: 0"
    assert "  refused r/docs/0.md: 422 invalid_encoding" in lines


# --- the embedding run


class SlowFirstCall(StubTokenModel):
    """Blocks its first embedding call until released; the others answer at once."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def embed(self, documents: Iterable[str]) -> Iterator[Any]:
        if not self.calls:
            self.calls.append(list(documents))
            self.release.wait(timeout=5)
            return
        yield from super().embed(documents)


def test_each_file_is_embedded_in_one_call_through_the_adapter() -> None:
    model = StubModel()
    embedder = LocalEmbedder(model, timeout_s=5)

    timings = asyncio.run(time_embedding(embedder, {"a.md": ["1", "2", "3"], "b.md": ["4"]}))

    embedder.close()
    assert model.calls == [["1", "2", "3"], ["4"]]
    assert [(timing.file, timing.chunks, timing.failed) for timing in timings] == [
        ("a.md", 3, None),
        ("b.md", 1, None),
    ]


def test_after_a_timeout_the_other_files_are_not_timed() -> None:
    # The model's one thread runs the timed-out call on: a next file would wait behind it.
    model = SlowFirstCall()
    embedder = LocalEmbedder(model, timeout_s=0.1)

    timings = asyncio.run(time_embedding(embedder, {"a.md": ["1"], "b.md": ["2"], "c.md": ["3"]}))

    model.release.set()
    embedder.close()
    assert [(timing.file, timing.failed) for timing in timings] == [
        ("a.md", "ProviderTimeoutError"),
        ("b.md", "not timed: an earlier call timed out"),
        ("c.md", "not timed: an earlier call timed out"),
    ]
    assert model.calls == [["1"]]


def test_failed_calls_are_a_finding_and_left_out_of_the_figures() -> None:
    measured = measured_with(markdown("# T", "x"))
    timings = [
        Timing("r/docs/0.md", 2, 0.5),
        Timing("r/docs/1.md", 9, 30.0, "ProviderTimeoutError"),
        Timing("r/docs/2.md", 1, 0.0, "not timed: an earlier call timed out"),
    ]

    lines = report(measured, timings, settings(), [])

    assert script.has_findings(measured, timings, settings())
    assert (
        "embedding, one call per file: 0.5 s in all; slowest 0.50 s for 2 chunk(s) "
        "(r/docs/0.md); median 250 ms per chunk; failed or not timed: 2"
    ) in lines
    assert "  failed r/docs/1.md: ProviderTimeoutError" in lines
    assert "  failed r/docs/2.md: not timed: an earlier call timed out" in lines
    assert lines[-1] == (
        "verdict: 2 embedding call(s) failed or were not timed; those uploads would get 503 or 504"
    )


# --- the whole run


def repository_with(tmp_path: Path, *sections: str) -> Path:
    repository = tmp_path / "repo"
    write(repository / "README.md", markdown(*sections))
    return repository


def test_a_run_under_the_limit_exits_0(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repository = repository_with(tmp_path, "# T", CANARY)
    loaded: list[Path] = []
    model = StubTokenModel()

    def load(cache_dir: Path) -> StubTokenModel:
        loaded.append(cache_dir)
        return model

    exit_code = script.main([str(repository)], settings(model_cache_dir=tmp_path), load=load)
    printed = capsys.readouterr()

    assert exit_code == 0
    assert loaded == [tmp_path]
    assert printed.out.startswith("check_chunk_tokens ")
    assert "repositories: repo@unknown (1 files)" in printed.out
    assert f"token limit {TOKEN_LIMIT}, measured on a probe text" in printed.out
    assert "verdict: every chunk within" in printed.out
    assert CANARY not in printed.out
    assert printed.err == ""
    assert len(model.calls) == 1


def test_the_embedder_gets_the_settings_timeout_and_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[LocalEmbedder] = []

    class Recording(LocalEmbedder):
        def __init__(self, model: Any, *, timeout_s: float) -> None:
            super().__init__(model, timeout_s=timeout_s)
            built.append(self)

    monkeypatch.setattr(script, "LocalEmbedder", Recording)
    repository = repository_with(tmp_path, "# T", "x")

    script.main([str(repository)], settings(embed_timeout_s=7), load=lambda _: StubTokenModel())

    [embedder] = built
    assert embedder._timeout_s == 7
    with pytest.raises(RuntimeError):
        embedder._executor.submit(print)


def test_a_run_with_a_chunk_within_the_cap_at_the_limit_exits_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repository = repository_with(tmp_path, "# T", "x")
    model = StubTokenModel(lambda _: TOKEN_LIMIT)

    exit_code = script.main([str(repository)], settings(), load=lambda _: model)

    assert exit_code == 3
    assert "is too high for these files" in capsys.readouterr().out


def test_a_run_whose_embedding_times_out_exits_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repository = repository_with(tmp_path, "# T", "x")
    model = SlowFirstCall()

    exit_code = script.main([str(repository)], settings(embed_timeout_s=0.1), load=lambda _: model)
    model.release.set()

    assert exit_code == 3
    assert "those uploads would get 503 or 504" in capsys.readouterr().out


def test_a_tokenizer_with_another_limit_cannot_be_used(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Cut at 256, no chunk could ever reach 512: every verdict would read "under".
    repository = repository_with(tmp_path, "# T", "x")

    exit_code = script.main([str(repository)], settings(), load=lambda _: StubTokenModel(limit=256))
    printed = capsys.readouterr()

    assert exit_code == 2
    assert printed.out == ""
    assert printed.err == (
        f"check_chunk_tokens: the tokenizer cuts at 256 tokens, not {TOKEN_LIMIT}\n"
    )


def test_a_run_that_measures_nothing_cannot_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repository = tmp_path / "repo"
    write(repository / "README.md", b"\xff")

    exit_code = script.main([str(repository)], settings(), load=lambda _: StubTokenModel())
    printed = capsys.readouterr()

    assert exit_code == 2
    assert "  refused repo/README.md: 422 invalid_encoding" in printed.out
    assert printed.err == "check_chunk_tokens: no file passed the upload rules\n"


def test_without_the_model_it_cannot_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repository = repository_with(tmp_path, "# T", "x")

    def missing(cache_dir: Path) -> Any:
        raise ModelNotAvailableError("not in the cache: run `make model`")

    exit_code = script.main([str(repository)], settings(), load=missing)
    printed = capsys.readouterr()

    assert exit_code == 2
    assert printed.out == ""
    assert printed.err == "check_chunk_tokens: not in the cache: run `make model`\n"


@pytest.mark.parametrize("layout", ["absent", "empty"])
def test_without_files_it_cannot_run(
    layout: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repository = tmp_path / "repo"
    if layout == "empty":
        repository.mkdir()

    def never(cache_dir: Path) -> Any:
        raise AssertionError("the model was loaded without files to measure")

    exit_code = script.main([str(repository)], settings(), load=never)
    printed = capsys.readouterr()

    assert exit_code == 2
    assert printed.out == ""
    assert printed.err.startswith("check_chunk_tokens: ")
    assert printed.err.count("\n") == 1


# --- which commit was read


def git(repository: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(repository), *arguments], check=True, capture_output=True)


def test_the_revision_names_the_commit_and_uncommitted_edits(tmp_path: Path) -> None:
    repository = repository_with(tmp_path, "# T", "x")
    git(repository, "init", "-q")
    git(repository, "add", "README.md")
    git(
        repository,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "t",
    )

    clean = script.revision(repository)
    # Read from disk but not in the commit: an untracked or ignored file under docs/.
    write(repository / ".gitignore", b"docs/ignored.md\n")
    git(repository, "add", ".gitignore")
    git(
        repository,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "ignore",
    )
    committed = script.revision(repository)
    write(repository / "docs" / "ignored.md", b"# I\n")
    ignored = script.revision(repository)
    write(repository / "docs" / "draft.md", b"# D\n")
    untracked = script.revision(repository)
    write(repository / "README.md", markdown("# T", "edited"))
    dirty = script.revision(repository)

    assert len(clean) >= 7
    assert "unknown" not in clean
    assert "-" not in committed
    assert ignored == f"{committed}-untracked"
    assert untracked == f"{committed}-untracked"
    assert dirty == f"{committed}-dirty"


def test_the_revision_is_unknown_outside_git_or_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = repository_with(tmp_path, "# T", "x")

    assert script.revision(repository) == "unknown"

    def no_git(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert script.revision(repository) == "unknown"
