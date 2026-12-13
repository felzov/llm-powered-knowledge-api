"""The local embedder with a stub in place of the model: no network, no model file.

What the real model returns is not tested here (that is the eval's job, phase 5). Here: that its
output becomes plain Python floats, that it runs off the event loop one call at a time, and that
a slow or failing model becomes a provider error without its message.
"""

import asyncio
import logging
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from knowledge_api.data.vectors import vector_literal
from knowledge_api.providers import local_embedder as module
from knowledge_api.providers.errors import ProviderTimeoutError, ProviderUnavailableError
from knowledge_api.providers.local_embedder import (
    DIMENSION,
    MODEL_NAME,
    LocalEmbedder,
    ModelNotAvailableError,
    load_local_embedder,
)

CANARY = "CANARY-embed-6a3f"


class StubModel:
    """Yields one float32 vector per text, lazily, as fastembed does; records where it ran."""

    def __init__(
        self,
        *,
        gate: threading.Event | None = None,
        fails: bool = False,
        extra_vectors: int = 0,
        size: int = DIMENSION,
    ) -> None:
        self.gate = gate
        self.fails = fails
        self.extra_vectors = extra_vectors
        self.size = size
        self.started = threading.Event()
        self.calls: list[list[str]] = []
        self.threads: list[str] = []

    def embed(self, documents: Iterable[str]) -> Iterator[Any]:
        texts = list(documents)
        self.calls.append(texts)
        self.threads.append(threading.current_thread().name)
        self.started.set()
        if self.gate is not None:
            self.gate.wait(timeout=5)
        if self.fails:
            raise RuntimeError(f"tokenizer choked on {CANARY}")
        for index in range(max(len(texts) + self.extra_vectors, 0)):
            vector = np.zeros(self.size, dtype=np.float32)
            vector[index % self.size] = 1.0
            yield vector


def test_vectors_are_python_floats_in_input_order_and_storable() -> None:
    model = StubModel()
    embedder = LocalEmbedder(model, timeout_s=5)

    vectors: list[list[float]] = asyncio.run(embedder.embed_documents(["a", "b", "c"]))

    assert [vector.index(1.0) for vector in vectors] == [0, 1, 2]
    assert all(len(vector) == DIMENSION for vector in vectors)
    # numpy's float32 is not a float: `vector_literal` would refuse it.
    assert all(type(value) is float for vector in vectors for value in vector)
    for vector in vectors:
        vector_literal(vector)
    embedder.close()


def test_the_model_runs_in_the_embedders_own_thread() -> None:
    model = StubModel()
    embedder = LocalEmbedder(model, timeout_s=5)

    asyncio.run(embedder.embed_documents(["a"]))
    asyncio.run(embedder.embed_query("q"))

    assert model.threads[0].startswith("embedder")
    assert model.threads[0] == model.threads[1] != threading.current_thread().name
    embedder.close()


def test_a_query_is_embedded_like_a_text() -> None:
    model = StubModel()
    embedder = LocalEmbedder(model, timeout_s=5)

    vector: list[float] = asyncio.run(embedder.embed_query("restart"))

    assert model.calls == [["restart"]]
    assert len(vector) == DIMENSION
    embedder.close()


def test_it_names_its_model_and_dimension() -> None:
    embedder = LocalEmbedder(StubModel(), timeout_s=5)

    assert (embedder.model_id, embedder.dimension) == (MODEL_NAME, DIMENSION)
    embedder.close()


@pytest.mark.parametrize("timeout_s", [0, -1.0])
def test_a_timeout_must_be_positive(timeout_s: float) -> None:
    with pytest.raises(ValueError):
        LocalEmbedder(StubModel(), timeout_s=timeout_s)


def test_a_slow_model_is_a_provider_timeout(caplog: pytest.LogCaptureFixture) -> None:
    gate = threading.Event()
    embedder = LocalEmbedder(StubModel(gate=gate), timeout_s=0.05)

    with caplog.at_level(logging.DEBUG), pytest.raises(ProviderTimeoutError) as caught:
        asyncio.run(embedder.embed_documents([CANARY]))

    gate.set()
    embedder.close()
    assert caught.value.__suppress_context__
    assert "did not answer in 0.1s" in caplog.text
    assert CANARY not in caplog.text


def test_a_call_still_waiting_for_the_thread_times_out_and_never_runs() -> None:
    # One thread: the second call waits behind the first, and its deadline counts the waiting.
    gate = threading.Event()
    model = StubModel(gate=gate)
    embedder = LocalEmbedder(model, timeout_s=0.5)

    async def scenario() -> tuple[BaseException | list[list[float]], ...]:
        first = asyncio.ensure_future(embedder.embed_documents(["first"]))
        # The first call holds the thread before the second is submitted.
        assert await asyncio.to_thread(model.started.wait, 5)
        second = asyncio.ensure_future(embedder.embed_documents(["second"]))
        return tuple(await asyncio.gather(first, second, return_exceptions=True))

    results = asyncio.run(scenario())
    gate.set()
    embedder.close()

    assert all(isinstance(result, ProviderTimeoutError) for result in results)
    assert model.calls == [["first"]]


def test_a_failing_model_is_unavailable_without_its_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    embedder = LocalEmbedder(StubModel(fails=True), timeout_s=5)

    with caplog.at_level(logging.DEBUG), pytest.raises(ProviderUnavailableError) as caught:
        asyncio.run(embedder.embed_documents([CANARY]))

    embedder.close()
    assert caught.value.__suppress_context__
    assert "the local embedding model failed (RuntimeError)" in caplog.text
    assert CANARY not in caplog.text
    assert CANARY not in str(caught.value)


@pytest.mark.parametrize("extra_vectors", [-1, 1])
def test_a_query_given_other_than_one_vector_is_unavailable(
    extra_vectors: int, caplog: pytest.LogCaptureFixture
) -> None:
    # A plain ValueError from unpacking would reach the client as 500, not 503.
    embedder = LocalEmbedder(StubModel(extra_vectors=extra_vectors), timeout_s=5)

    with caplog.at_level(logging.DEBUG), pytest.raises(ProviderUnavailableError) as caught:
        asyncio.run(embedder.embed_query(CANARY))

    embedder.close()
    assert caught.value.__suppress_context__
    assert f"{1 + extra_vectors} vectors for one query" in caplog.text
    assert CANARY not in caplog.text


def test_after_close_a_call_is_unavailable_not_a_crash() -> None:
    embedder = LocalEmbedder(StubModel(), timeout_s=5)
    embedder.close()

    with pytest.raises(ProviderUnavailableError):
        asyncio.run(embedder.embed_documents(["a"]))


class StubTextEmbedding(StubModel):
    """Stands in for fastembed's class: records how it was built; embeds like `StubModel`."""

    built: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        StubTextEmbedding.built.append({"model_name": model_name, **kwargs})
        super().__init__()
        # What fastembed reports: its list of models, not the loaded file. Never checked.
        self.embedding_size = DIMENSION


def test_the_model_is_loaded_from_the_cache_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import fastembed

    StubTextEmbedding.built = []
    monkeypatch.setattr(fastembed, "TextEmbedding", StubTextEmbedding)

    embedder = load_local_embedder(tmp_path, timeout_s=7)

    assert StubTextEmbedding.built == [
        {"model_name": MODEL_NAME, "cache_dir": str(tmp_path), "local_files_only": True}
    ]
    assert embedder.model_id == MODEL_NAME
    embedder.close()


def test_a_missing_model_stops_the_load_with_what_to_run(tmp_path: Path) -> None:
    # The real fastembed, over an empty cache: it looks there only, finds nothing, downloads
    # nothing.
    with pytest.raises(ModelNotAvailableError) as caught:
        load_local_embedder(tmp_path, timeout_s=5)

    assert "make model" in str(caught.value)
    assert str(tmp_path) in str(caught.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("size", [DIMENSION * 2, DIMENSION - 1])
def test_a_model_whose_vectors_have_another_size_is_refused(
    size: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The size is measured on one embedding: fastembed's `embedding_size` would say 384 anyway.
    import fastembed

    class WrongSize(StubTextEmbedding):
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            super().__init__(model_name, **kwargs)
            self.size = size

    monkeypatch.setattr(fastembed, "TextEmbedding", WrongSize)

    with pytest.raises(ModelNotAvailableError) as caught:
        load_local_embedder(tmp_path, timeout_s=5)

    assert f"{size} dimensions" in str(caught.value)


def test_a_model_that_cannot_embed_the_probe_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import fastembed

    class Broken(StubTextEmbedding):
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            super().__init__(model_name, **kwargs)
            self.fails = True

    monkeypatch.setattr(fastembed, "TextEmbedding", Broken)

    with pytest.raises(ModelNotAvailableError) as caught:
        load_local_embedder(tmp_path, timeout_s=5)

    assert isinstance(caught.value.__cause__, RuntimeError)


class InvalidProtobufError(Exception):
    """Like onnxruntime's error for a damaged model file: an `Exception`, not a `ValueError`."""


@pytest.mark.parametrize(
    "error",
    [
        # fastembed's, for a missing model and for a damaged tokenizer config alike.
        ValueError("Expecting value: line 1 column 1 (char 0)"),
        # onnxruntime's, for a damaged `model.onnx` whose size matches the download.
        InvalidProtobufError("Load model failed: protobuf parsing failed"),
    ],
)
def test_a_damaged_model_says_to_delete_the_cache_and_keeps_the_cause(
    error: Exception, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # `make model` alone does not repair damaged files: it finds them there and keeps them.
    import fastembed

    class Damaged(StubTextEmbedding):
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            raise error

    monkeypatch.setattr(fastembed, "TextEmbedding", Damaged)

    with pytest.raises(ModelNotAvailableError) as caught:
        load_local_embedder(tmp_path, timeout_s=5)

    message = str(caught.value)
    assert "run `make model`" in message
    assert f"delete {tmp_path}" in message
    # The type says what failed: onnxruntime's messages often do not.
    assert f"({type(error).__name__}: {error})" in message
    assert caught.value.__cause__ is error


def test_telemetry_is_switched_off_before_the_model_loads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import fastembed
    import onnxruntime

    events: list[str] = []
    monkeypatch.setattr(onnxruntime, "disable_telemetry_events", lambda: events.append("off"))

    class Recording(StubTextEmbedding):
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            events.append("load")
            super().__init__(model_name, **kwargs)

    monkeypatch.setattr(fastembed, "TextEmbedding", Recording)

    load_local_embedder(tmp_path, timeout_s=5).close()

    assert events == ["off", "load"]


def test_the_module_imports_without_loading_the_model_libraries() -> None:
    # fastembed and onnxruntime are imported by the loader only: the app with the fake embedder
    # does not pay for them. (They may already be imported by other tests in this process.)
    source = Path(module.__file__).read_text(encoding="utf-8")
    top_level = source.split("\ndef ", 1)[0].split("\nclass ", 1)[0]
    assert "fastembed" not in top_level.split('"""', 2)[2]
    assert "onnxruntime" not in top_level.split('"""', 2)[2]
