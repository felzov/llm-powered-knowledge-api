"""`make model` with the download and the load stubbed: no network, no model file."""

from pathlib import Path

import pytest

from knowledge_api.config import Settings
from knowledge_api.providers.local_embedder import LocalEmbedder, ModelNotAvailableError
from scripts import download_model as script
from tests.api.helpers import NO_DATABASE
from tests.unit.test_local_embedder import StubModel


def settings(cache_dir: Path) -> Settings:
    return Settings(_env_file=None, database_url=NO_DATABASE, model_cache_dir=cache_dir)


def test_a_model_that_loads_is_reported_and_its_thread_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    downloaded: list[Path] = []
    loaded: list[LocalEmbedder] = []

    def load(cache_dir: Path, *, timeout_s: float) -> LocalEmbedder:
        embedder = LocalEmbedder(StubModel(), timeout_s=timeout_s)
        loaded.append(embedder)
        return embedder

    monkeypatch.setattr(script, "download_model", downloaded.append)
    monkeypatch.setattr(script, "load_local_embedder", load)

    exit_code = script.main(settings(tmp_path))
    printed = capsys.readouterr()

    assert exit_code == 0
    assert downloaded == [tmp_path]
    assert (
        printed.out
        == f"BAAI/bge-small-en-v1.5 is in {tmp_path}; start the app with EMBEDDER=local\n"
    )
    assert printed.err == ""
    # Closed: the executor refuses work.
    with pytest.raises(RuntimeError):
        loaded[0]._executor.submit(print)


@pytest.mark.parametrize(
    "error",
    [
        # fastembed's, once every source failed.
        ValueError("Could not load model from any source."),
        # onnxruntime's: the download keeps a damaged copy it finds, then fails to load it.
        RuntimeError("Could not load model from any source."),
    ],
)
def test_a_failed_download_is_one_line_with_its_cause(
    error: Exception,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unreachable(cache_dir: Path) -> None:
        raise error

    def never(cache_dir: Path, *, timeout_s: float) -> LocalEmbedder:
        raise AssertionError("loaded after a failed download")

    monkeypatch.setattr(script, "download_model", unreachable)
    monkeypatch.setattr(script, "load_local_embedder", never)

    exit_code = script.main(settings(tmp_path))
    printed = capsys.readouterr()

    assert exit_code == 1
    assert printed.out == ""
    assert printed.err.startswith("download_model: could not download")
    assert "(Could not load model from any source.)" in printed.err
    assert printed.err.endswith(
        f"check the network, or delete {tmp_path} if it holds a damaged copy, and run it again\n"
    )
    assert printed.err.count("\n") == 1


def test_a_model_that_is_there_but_does_not_load_says_to_delete_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def damaged(cache_dir: Path, *, timeout_s: float) -> LocalEmbedder:
        try:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        except ValueError as error:
            raise ModelNotAvailableError("could not be loaded") from error

    monkeypatch.setattr(script, "download_model", lambda cache_dir: None)
    monkeypatch.setattr(script, "load_local_embedder", damaged)

    exit_code = script.main(settings(tmp_path))
    printed = capsys.readouterr()

    assert exit_code == 1
    assert printed.out == ""
    assert "(Expecting value: line 1 column 1 (char 0))" in printed.err
    assert printed.err.endswith(f"delete {tmp_path} and run it again\n")
    # Not the advice to run the command that just ran.
    assert "make model" not in printed.err
    assert printed.err.count("\n") == 1
