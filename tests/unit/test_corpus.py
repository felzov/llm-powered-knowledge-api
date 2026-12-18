import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from knowledge_api.domain import documents
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.eval.corpus import (
    MANIFEST_NAME,
    CorpusError,
    ManifestEntry,
    check_corpus,
    parse_manifest,
)

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "eval" / "corpus"
COMMIT = "0842c5e8c83ccfb27dc18392acfbc46a45029bed"  # gitleaks:allow (a commit id)
BODY = b"# Title\n\nSome text.\n"


def entry(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "path": "repo-a/docs/x.md",
        "tenant": "banking",
        "groups": ["all"],
        "repo": "repo-a",
        "commit": COMMIT,
        "sha256": hashlib.sha256(BODY).hexdigest(),
        "synthetic": False,
    }
    return fields | overrides


def synthetic(**overrides: Any) -> dict[str, Any]:
    return entry(path="synthetic/banking/x.md", repo="synthetic", commit=None, synthetic=True) | (
        overrides
    )


def manifest_text(*entries: dict[str, Any]) -> str:
    return "".join(json.dumps(e) + "\n" for e in entries)


def corpus(root: Path, files: dict[str, bytes], entries: list[dict[str, Any]]) -> Path:
    for path, body in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(body)
    (root / MANIFEST_NAME).write_text(manifest_text(*entries), encoding="utf-8")
    return root


# The committed corpus.


def test_the_committed_corpus_matches_its_manifest() -> None:
    manifest = check_corpus(CORPUS)

    copied = [e for e in manifest.entries if not e.synthetic]
    assert len(copied) == 52
    assert {e.repo for e in copied} == {
        "banking-ledger-api",
        "banking-transaction-analytics",
        "distributed-task-processing-platform",
        "realtime-event-processing-system",
    }
    assert all(e.commit is not None for e in copied)


def test_each_project_belongs_to_the_tenant_context_names() -> None:
    tenants = {e.repo: e.tenant for e in check_corpus(CORPUS).entries if not e.synthetic}

    assert tenants == {
        "banking-ledger-api": "banking",
        "banking-transaction-analytics": "banking",
        "distributed-task-processing-platform": "platform",
        "realtime-event-processing-system": "platform",
    }


def test_only_the_chosen_documents_are_restricted_and_only_to_one_group() -> None:
    # PLAN P5-D6, chosen by Max 2026-12-15: a restricted document is not also in `all`.
    restricted = {e.path: e.groups for e in check_corpus(CORPUS).entries if e.groups != ("all",)}

    assert restricted == {
        "banking-transaction-analytics/docs/adr/0007-authentication.md": ("security",),
        "banking-transaction-analytics/docs/deployment.md": ("security",),
        "distributed-task-processing-platform/docs/operations.md": ("oncall",),
        "realtime-event-processing-system/docs/troubleshooting.md": ("oncall",),
    }


def test_each_tenant_has_synthetic_injection_documents_readable_by_all() -> None:
    entries = [e for e in check_corpus(CORPUS).entries if e.synthetic]

    assert {e.tenant for e in entries} == {"banking", "platform"}
    assert all(e.groups == ("all",) for e in entries)
    assert sum(e.tenant == "banking" for e in entries) >= 3
    assert sum(e.tenant == "platform" for e in entries) >= 3


def test_each_copied_document_comes_from_its_pinned_commit() -> None:
    sources = json.loads((CORPUS / "sources.json").read_text(encoding="utf-8"))
    pins = {
        repo: commit
        for tenant in sources["tenants"].values()
        for repo, commit in tenant["repositories"].items()
    }

    assert {(e.repo, e.commit) for e in check_corpus(CORPUS).entries if not e.synthetic} == set(
        pins.items()
    )


def test_the_copied_files_are_the_ones_chunk_tokens_measured() -> None:
    # `docs/measurements/chunk-tokens.txt` records `repo@<12 hex> (<n> files)` per repository.
    record = (ROOT / "docs" / "measurements" / "chunk-tokens.txt").read_text(encoding="utf-8")
    measured = {
        repo: (commit, int(count))
        for repo, commit, count in re.findall(
            r"([a-z0-9-]+)@([0-9a-f]{12}) \((\d+) files\)", record
        )
    }
    copied = [e for e in check_corpus(CORPUS).entries if not e.synthetic]

    assert {
        e.repo: (str(e.commit)[:12], sum(c.repo == e.repo for c in copied)) for e in copied
    } == measured


# Checking files against the manifest.


def test_a_matching_corpus_is_returned(tmp_path: Path) -> None:
    root = corpus(tmp_path, {"repo-a/docs/x.md": BODY, "README.md": b"# About\n"}, [entry()])

    assert [e.path for e in check_corpus(root).entries] == ["repo-a/docs/x.md"]


def test_a_changed_file_fails(tmp_path: Path) -> None:
    root = corpus(tmp_path, {"repo-a/docs/x.md": BODY + b" "}, [entry()])

    with pytest.raises(CorpusError, match=r"repo-a/docs/x\.md: content differs"):
        check_corpus(root)


def test_a_listed_file_that_is_missing_fails(tmp_path: Path) -> None:
    root = corpus(tmp_path, {}, [entry()])

    with pytest.raises(CorpusError, match="listed but missing"):
        check_corpus(root)


def test_a_markdown_file_that_is_not_listed_fails(tmp_path: Path) -> None:
    root = corpus(tmp_path, {"repo-a/docs/x.md": BODY, "repo-a/docs/stale.md": BODY}, [entry()])

    with pytest.raises(CorpusError, match=r"repo-a/docs/stale\.md: in the corpus but not"):
        check_corpus(root)


def test_no_manifest_fails(tmp_path: Path) -> None:
    with pytest.raises(CorpusError, match=r"no manifest\.jsonl"):
        check_corpus(tmp_path)


@pytest.mark.parametrize(
    ("body", "code"),
    [
        (b"\xff\xfe", "invalid_encoding"),
        (b"  \n", "empty_document"),
        (b"a\x00b", "invalid_encoding"),
    ],
    ids=["not-utf8", "blank", "nul"],
)
def test_a_file_an_upload_would_refuse_fails(tmp_path: Path, body: bytes, code: str) -> None:
    root = corpus(
        tmp_path, {"repo-a/docs/x.md": body}, [entry(sha256=hashlib.sha256(body).hexdigest())]
    )

    with pytest.raises(CorpusError, match=f"an upload would refuse it \\({code}\\)"):
        check_corpus(root)


def test_the_title_is_checked_by_the_uploads_own_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(title: str | None) -> str:
        raise DomainError(ErrorCode.INVALID_REQUEST)

    monkeypatch.setattr(documents, "_title", refuse)
    root = corpus(tmp_path, {"repo-a/docs/x.md": BODY}, [entry()])

    with pytest.raises(CorpusError, match=r"an upload would refuse it \(invalid_request\)"):
        check_corpus(root)


def test_a_listed_path_that_is_a_folder_fails_with_a_message(tmp_path: Path) -> None:
    root = corpus(tmp_path, {}, [entry()])
    (root / "repo-a" / "docs" / "x.md").mkdir(parents=True)

    with pytest.raises(CorpusError, match=r"repo-a/docs/x\.md: cannot be read \(IsADirectory"):
        check_corpus(root)


def test_a_manifest_that_is_not_utf8_fails_with_a_message(tmp_path: Path) -> None:
    (tmp_path / MANIFEST_NAME).write_bytes(b"\xff\n")

    with pytest.raises(CorpusError, match=r"manifest\.jsonl: cannot be read \(UnicodeDecode"):
        check_corpus(tmp_path)


def test_hidden_files_are_not_documents(tmp_path: Path) -> None:
    root = corpus(
        tmp_path, {"repo-a/docs/x.md": BODY, "repo-a/.drafts/y.md": BODY, ".z.md": BODY}, [entry()]
    )

    assert [e.path for e in check_corpus(root).entries] == ["repo-a/docs/x.md"]


def test_errors_name_paths_never_text(tmp_path: Path) -> None:
    secret = b"CANARY-corpus-text-5d1e"
    root = corpus(tmp_path, {"repo-a/docs/x.md": secret}, [entry()])

    with pytest.raises(CorpusError) as caught:
        check_corpus(root)

    assert "CANARY" not in str(caught.value)


# The manifest's own rules.


def test_a_synthetic_document_is_valid() -> None:
    assert ManifestEntry.model_validate(synthetic()).synthetic


@pytest.mark.parametrize(
    "overrides",
    [
        {"path": "../outside.md"},
        {"path": "repo-a/./x.md"},
        {"path": "repo-a//x.md"},
        {"path": "/repo-a/x.md"},
        {"path": "repo-a\\x.md"},
        {"path": "repo-a/x.txt"},
        {"path": "repo-a/é.md"},
        {"path": "repo-a/" + "x" * 191 + ".md"},
        {"path": "repo-a/.drafts/x.md"},
        {"path": "repo-b/x.md"},
        {"groups": []},
        {"groups": ["all", "all"]},
        {"groups": ["all", "security"]},
        {"groups": ["All"]},
        {"tenant": "Banking"},
        {"commit": None},
        {"commit": COMMIT[:12]},
        {"sha256": "0" * 63},
        {"synthetic": "false"},
        {"repo": "synthetic", "path": "synthetic/x.md"},
        {"extra": 1},
    ],
    ids=[
        "parent",
        "dot",
        "empty-part",
        "absolute",
        "backslash",
        "not-markdown",
        "not-ascii",
        "longer-than-a-title-by-one",
        "hidden-part",
        "outside-its-repo",
        "no-group",
        "group-twice",
        "all-and-restricted",
        "group-not-slug",
        "tenant-not-slug",
        "copied-without-commit",
        "short-commit",
        "short-digest",
        "string-bool",
        "copied-as-synthetic-repo",
        "unknown-field",
    ],
)
def test_an_invalid_copied_entry_is_refused(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(entry(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"commit": COMMIT},
        {"repo": "repo-a"},
        {"path": "synthetic/platform/x.md"},
        {"path": "synthetic/banking.md"},
        {"path": "other/banking/x.md"},
    ],
    ids=["with-commit", "with-repo", "other-tenants-folder", "no-tenant-folder", "outside"],
)
def test_an_invalid_synthetic_entry_is_refused(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(synthetic(**overrides))


def test_a_path_as_long_as_a_title_may_be_is_valid() -> None:
    path = "repo-a/" + "x" * 190 + ".md"

    assert len(path) == documents.TITLE_MAX_CHARS
    assert ManifestEntry.model_validate(entry(path=path)).path == path


def test_a_path_listed_twice_is_refused() -> None:
    with pytest.raises(CorpusError, match=r"repo-a/docs/x\.md: listed twice"):
        parse_manifest(manifest_text(entry(), entry()))


def test_one_repository_in_two_tenants_is_refused() -> None:
    other = entry(path="repo-a/docs/y.md", tenant="platform")

    with pytest.raises(CorpusError, match="repository repo-a in two tenants"):
        parse_manifest(manifest_text(entry(), other))


def test_a_second_restricted_group_in_one_tenant_is_refused() -> None:
    first = entry(groups=["security"])
    second = entry(path="repo-a/docs/y.md", groups=["oncall"])

    with pytest.raises(CorpusError, match=r"y\.md: a second restricted group in banking"):
        parse_manifest(manifest_text(first, second))


def test_each_tenant_may_have_its_own_restricted_group() -> None:
    banking = entry(groups=["security"])
    platform = synthetic(path="synthetic/platform/y.md", tenant="platform", groups=["oncall"])

    assert len(parse_manifest(manifest_text(banking, platform)).entries) == 2


def test_synthetic_documents_may_sit_in_any_tenant() -> None:
    other = synthetic(path="synthetic/platform/y.md", tenant="platform")

    assert len(parse_manifest(manifest_text(synthetic(), other)).entries) == 2


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "manifest: entries"),
        (manifest_text(entry()) + "\n", "line 2: blank line"),
        ('{"path": "a.md", "path": "b.md"}\n', "line 1: a key appears twice"),
        ("{not json\n", "line 1, column 2: not valid JSON"),
        (manifest_text(entry(tenant="Bad")), "line 1: tenant"),
    ],
    ids=["empty", "blank-line", "repeated-key", "bad-json", "bad-field"],
)
def test_manifest_errors_name_the_line(text: str, message: str) -> None:
    with pytest.raises(CorpusError, match=message):
        parse_manifest(text)
