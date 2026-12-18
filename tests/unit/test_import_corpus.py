import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from knowledge_api.eval.corpus import check_corpus
from scripts.import_corpus import EXIT_CANNOT_RUN, EXIT_OK, main

# A test repository's identity, so commits work where git has no user configured (CI).
_GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
TEXT_CANARY = "CANARY-import-text-77c2"


def git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        [*_GIT, "-C", str(repository), *arguments], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def repository(root: Path, name: str, files: dict[str, str]) -> str:
    """A git repository at `root/name` with `files` in one commit; returns the commit id."""
    path = root / name
    path.mkdir(parents=True)
    git(path, "init", "-q")
    for relative, text in files.items():
        (path / relative).parent.mkdir(parents=True, exist_ok=True)
        (path / relative).write_text(text, encoding="utf-8")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "files")
    return git(path, "rev-parse", "HEAD")


def add_to_commit(repository: Path, mode: str, path: str, text: str) -> str:
    """Adds `path` to a new commit with `mode`, without touching the working tree (so a link, a
    submodule or a name that differs only in case works on any file system). Returns the id."""
    blob = subprocess.run(
        [*_GIT, "-C", str(repository), "hash-object", "-w", "--stdin"],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if mode == "160000":
        blob = git(repository, "rev-parse", "HEAD")
    git(repository, "update-index", "--add", "--cacheinfo", f"{mode},{blob},{path}")
    git(repository, "commit", "-q", "-m", f"add {path}")
    return git(repository, "rev-parse", "HEAD")


def pin(corpus: Path, repo: str, commit: str) -> None:
    text = (corpus / "sources.json").read_text(encoding="utf-8")
    data = json.loads(text)
    data["tenants"]["banking"]["repositories"][repo] = commit
    (corpus / "sources.json").write_text(json.dumps(data), encoding="utf-8")


def sources(corpus: Path, tenants: dict[str, Any]) -> None:
    corpus.mkdir(parents=True, exist_ok=True)
    (corpus / "sources.json").write_text(json.dumps({"tenants": tenants}), encoding="utf-8")


@pytest.fixture
def repos(tmp_path: Path) -> Path:
    return tmp_path / "repos"


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    return tmp_path / "corpus"


def one_tenant(
    repos: Path, corpus: Path, restricted: tuple[str, ...] = ("repo-a/README.md",)
) -> str:
    commit = repository(
        repos,
        "repo-a",
        {
            "README.md": "# A\n\nReadme.\n",
            "docs/guide.md": "# Guide\n\nText.\n",
            "docs/adr/0001-x.md": "# ADR 0001\n\nDecision.\n",
            "docs/notes.txt": "not markdown\n",
            "src/inside.md": "# Not under docs\n",
        },
    )
    sources(
        corpus,
        {
            "banking": {
                "repositories": {"repo-a": commit},
                "restricted": {"group": "security", "paths": list(restricted)},
            }
        },
    )
    return commit


def test_readme_and_docs_markdown_are_copied_with_a_manifest_that_checks(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    commit = one_tenant(repos, corpus)

    assert main(["--repos-dir", str(repos)], root=corpus) == EXIT_OK

    manifest = check_corpus(corpus)
    assert [(e.path, e.groups) for e in manifest.entries] == [
        ("repo-a/README.md", ("security",)),
        ("repo-a/docs/adr/0001-x.md", ("all",)),
        ("repo-a/docs/guide.md", ("all",)),
    ]
    assert {(e.tenant, e.repo, e.commit, e.synthetic) for e in manifest.entries} == {
        ("banking", "repo-a", commit, False)
    }
    assert capsys.readouterr().out.splitlines() == [
        "documents: 3",
        "  banking all copied: 2",
        "  banking security copied: 1",
    ]


def test_the_pinned_commit_is_copied_not_the_working_tree_or_a_later_commit(
    repos: Path, corpus: Path
) -> None:
    one_tenant(repos, corpus)
    guide = repos / "repo-a" / "docs" / "guide.md"
    guide.write_text("# Guide\n\nLater, committed.\n", encoding="utf-8")
    git(repos / "repo-a", "commit", "-q", "-am", "later")
    guide.write_text("# Guide\n\nUncommitted.\n", encoding="utf-8")

    assert main(["--repos-dir", str(repos)], root=corpus) == EXIT_OK

    assert (corpus / "repo-a/docs/guide.md").read_text(encoding="utf-8") == "# Guide\n\nText.\n"


def test_synthetic_documents_are_listed_for_their_tenants_all_group(
    repos: Path, corpus: Path
) -> None:
    one_tenant(repos, corpus)
    (corpus / "synthetic" / "banking").mkdir(parents=True)
    (corpus / "synthetic" / "banking" / "inject.md").write_text("# Runbook\n\nText.\n")
    # A tool's hidden folder is not a tenant and holds no documents.
    (corpus / "synthetic" / ".cache").mkdir()

    assert main(["--repos-dir", str(repos)], root=corpus) == EXIT_OK

    (entry,) = [e for e in check_corpus(corpus).entries if e.synthetic]
    assert (entry.path, entry.tenant, entry.groups, entry.repo, entry.commit) == (
        "synthetic/banking/inject.md",
        "banking",
        ("all",),
        "synthetic",
        None,
    )


def test_hidden_paths_are_not_documents(repos: Path, corpus: Path) -> None:
    one_tenant(repos, corpus)
    pin(corpus, "repo-a", add_to_commit(repos / "repo-a", "100644", "docs/.drafts/x.md", "# X\n"))
    (corpus / "synthetic" / "banking" / ".drafts").mkdir(parents=True)
    (corpus / "synthetic" / "banking" / ".drafts" / "y.md").write_text("# Y\n")

    assert main(["--repos-dir", str(repos)], root=corpus) == EXIT_OK

    assert not any("/." in e.path for e in check_corpus(corpus).entries)
    assert not (corpus / "repo-a" / "docs" / ".drafts").exists()


def test_the_corpus_readme_is_not_a_document(repos: Path, corpus: Path) -> None:
    one_tenant(repos, corpus)
    (corpus / "README.md").write_text("# Eval corpus\n", encoding="utf-8")

    assert main(["--repos-dir", str(repos)], root=corpus) == EXIT_OK
    assert "README.md" not in {e.path for e in check_corpus(corpus).entries}


def cannot_run(repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]) -> str:
    assert main(["--repos-dir", str(repos)], root=corpus) == EXIT_CANNOT_RUN
    return capsys.readouterr().err


def test_a_missing_repository_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources(
        corpus,
        {
            "banking": {
                "repositories": {"repo-a": "a" * 40},
                "restricted": {"group": "security", "paths": ["repo-a/README.md"]},
            }
        },
    )

    assert "repo-a: no git repository" in cannot_run(repos, corpus, capsys)


def test_a_commit_the_clone_does_not_have_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one_tenant(repos, corpus)
    text = (
        (corpus / "sources.json")
        .read_text()
        .replace(git(repos / "repo-a", "rev-parse", "HEAD"), "b" * 40)
    )
    (corpus / "sources.json").write_text(text)

    error = cannot_run(repos, corpus, capsys)

    # git's exit code and the first line it wrote, not one message for every failure.
    assert re.search(r"repo-a: git cat-file failed \(exit \d+: fatal: \S", error)
    assert not (corpus / "manifest.jsonl").exists()


def test_an_annotated_tag_is_not_taken_for_its_commit(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one_tenant(repos, corpus)
    git(repos / "repo-a", "tag", "-a", "v1", "-m", "release")
    pin(corpus, "repo-a", git(repos / "repo-a", "rev-parse", "v1"))

    assert "is a tag, not a commit" in cannot_run(repos, corpus, capsys)


@pytest.mark.parametrize(("mode", "kind"), [("120000", "link"), ("160000", "submodule")])
def test_a_file_git_does_not_store_as_a_regular_file_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str], mode: str, kind: str
) -> None:
    one_tenant(repos, corpus)
    # A link's text is its target's path, which would be copied as the document.
    pin(corpus, "repo-a", add_to_commit(repos / "repo-a", mode, "docs/linked.md", "../README.md"))

    error = cannot_run(repos, corpus, capsys)

    assert f"repo-a/docs/linked.md: not a regular file in git (mode {mode})" in error
    # Nothing is written before everything is checked.
    assert not (corpus / "repo-a").exists()
    assert not (corpus / "manifest.jsonl").exists()


def test_paths_that_differ_only_in_case_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one_tenant(repos, corpus)
    pin(corpus, "repo-a", add_to_commit(repos / "repo-a", "100644", "docs/Guide.md", "# G\n"))

    assert "repo-a/docs/guide.md: differs from repo-a/docs/Guide.md only in case" in cannot_run(
        repos, corpus, capsys
    )
    assert not (corpus / "repo-a").exists()


def test_a_repository_with_no_documents_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one_tenant(repos, corpus)
    pin(corpus, "repo-b", repository(repos, "repo-b", {"src/main.py": "pass\n"}))

    assert "repo-b: no README.md or docs/**/*.md at" in cannot_run(repos, corpus, capsys)
    assert not (corpus / "repo-a").exists()


def test_without_git_it_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one_tenant(repos, corpus)
    monkeypatch.setenv("PATH", str(repos / "no-such-folder"))

    assert "git not found" in cannot_run(repos, corpus, capsys)


def test_a_restricted_path_that_is_not_copied_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one_tenant(repos, corpus, restricted=("repo-a/docs/typo.md",))

    assert "restricted path repo-a/docs/typo.md is not copied" in cannot_run(repos, corpus, capsys)


def test_a_restricted_path_of_another_tenant_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one_tenant(repos, corpus)
    platform = repository(repos, "repo-p", {"README.md": "# P\n"})
    data = json.loads((corpus / "sources.json").read_text(encoding="utf-8"))
    # A copy-paste slip: platform names banking's restricted file as its own.
    data["tenants"]["platform"] = {
        "repositories": {"repo-p": platform},
        "restricted": {"group": "oncall", "paths": ["repo-a/README.md"]},
    }
    (corpus / "sources.json").write_text(json.dumps(data), encoding="utf-8")
    error = cannot_run(repos, corpus, capsys)

    assert "platform: restricted path repo-a/README.md is not copied" in error


def test_synthetic_documents_of_an_unknown_tenant_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one_tenant(repos, corpus)
    (corpus / "synthetic" / "nobody").mkdir(parents=True)

    assert "synthetic/nobody: not a tenant" in cannot_run(repos, corpus, capsys)


def test_a_stale_file_from_an_earlier_import_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one_tenant(repos, corpus)
    (corpus / "repo-a" / "docs").mkdir(parents=True)
    (corpus / "repo-a" / "docs" / "removed.md").write_text("# Gone upstream\n")

    error = cannot_run(repos, corpus, capsys)

    assert "repo-a/docs/removed.md: in the corpus but not in the manifest" in error


def test_invalid_sources_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources(corpus, {"banking": {"repositories": {"repo-a": "short"}, "restricted": {}}})

    assert "sources.json: " in cannot_run(repos, corpus, capsys)


def test_a_key_twice_in_sources_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    commit = one_tenant(repos, corpus)
    # `json.loads` would keep the second pin without a word.
    text = (corpus / "sources.json").read_text(encoding="utf-8")
    pinned = f'"repo-a": "{commit}"'
    (corpus / "sources.json").write_text(text.replace(pinned, f'{pinned}, "repo-a": "{"c" * 40}"'))

    assert "sources.json: a key appears twice in one object" in cannot_run(repos, corpus, capsys)


def test_a_restricted_group_named_all_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources(
        corpus,
        {
            "banking": {
                "repositories": {"repo-a": "a" * 40},
                "restricted": {"group": "all", "paths": ["repo-a/README.md"]},
            }
        },
    )

    assert "restricted group cannot be 'all'" in cannot_run(repos, corpus, capsys)


def test_sources_that_are_not_utf8_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus.mkdir()
    (corpus / "sources.json").write_bytes(b"\xff")

    assert "sources.json: cannot be read (UnicodeDecodeError)" in cannot_run(repos, corpus, capsys)


def test_an_unreadable_synthetic_document_cannot_run(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one_tenant(repos, corpus)
    (corpus / "synthetic" / "banking" / "folder.md").mkdir(parents=True)

    error = cannot_run(repos, corpus, capsys)

    assert "synthetic/banking/folder.md: cannot be read (IsADirectoryError)" in error


def test_nothing_printed_holds_document_text(
    repos: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    commit = repository(repos, "repo-a", {"README.md": f"# A\n\n{TEXT_CANARY}\n"})
    sources(
        corpus,
        {
            "banking": {
                "repositories": {"repo-a": commit},
                "restricted": {"group": "security", "paths": ["repo-a/README.md"]},
            }
        },
    )

    assert main(["--repos-dir", str(repos)], root=corpus) == EXIT_OK

    printed = capsys.readouterr()
    assert TEXT_CANARY not in printed.out + printed.err
