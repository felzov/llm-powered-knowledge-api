"""The real embedder: `BAAI/bge-small-en-v1.5` run in this process by fastembed (ADR 0001 B2).

The model is a file on disk, not a service. `make model` downloads it once into the cache
directory; the app loads it from there and never downloads (`local_files_only`), so a missing
model stops the app at startup instead of at the first upload (P3-D7).

The model is CPU work, so it runs in a thread: on the event loop it would stall every other
request. The thread is the embedder's own, and there is one: embeddings run one at a time, so
they never use more than one thread's CPU, and chunking, which runs in the default pool, is not
kept waiting behind them. A call waits for the thread and for the model within one deadline,
and past it fails as `ProviderTimeoutError`. A call that was still waiting is dropped; one the
model had started cannot be stopped, and the thread finishes it before taking the next: a
limitation of running the model in-process.

Failures are raised as the provider errors of `errors.py`, `from None`, and are logged by type
only: the model's input is document or query text, and an exception's message can quote it.
"""

import asyncio
import logging
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final, Protocol

from knowledge_api.providers.errors import ProviderTimeoutError, ProviderUnavailableError

logger = logging.getLogger(__name__)

MODEL_NAME: Final = "BAAI/bge-small-en-v1.5"
DIMENSION: Final = 384


class ModelNotAvailableError(Exception):
    """The model is not in the cache directory. Raised at startup; `make model` fixes it."""


class TextModel(Protocol):
    """What the adapter uses of fastembed's `TextEmbedding`, so tests can pass a stub."""

    def embed(self, documents: Iterable[str]) -> Iterable[Any]:
        """One numpy vector per text, in order; lazily, as fastembed returns them."""
        ...


class LocalEmbedder:
    def __init__(self, model: TextModel, *, timeout_s: float) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._model = model
        self._timeout_s = timeout_s
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="embedder")

    @property
    def model_id(self) -> str:
        return MODEL_NAME

    @property
    def dimension(self) -> int:
        return DIMENSION

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            # Inside the `try`: once the embedder is closed, submitting fails too.
            future = asyncio.get_running_loop().run_in_executor(
                self._executor, self._embed, list(texts)
            )
            return await asyncio.wait_for(future, self._timeout_s)
        except TimeoutError:
            logger.warning("the local embedding model did not answer in %.1fs", self._timeout_s)
            raise ProviderTimeoutError() from None
        except Exception as error:
            logger.error("the local embedding model failed (%s)", type(error).__name__)
            raise ProviderUnavailableError() from None

    async def embed_query(self, text: str) -> list[float]:
        # bge-small through fastembed takes no query prefix: a query is embedded like a text.
        vectors = await self.embed_documents([text])
        if len(vectors) != 1:
            # Checked here: an unpacking error would reach the client as 500, not 503.
            logger.error("the local embedding model gave %d vectors for one query", len(vectors))
            raise ProviderUnavailableError() from None
        return vectors[0]

    def close(self) -> None:
        """Stop the thread once it is idle; calls still waiting are dropped."""
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        # In the embedder's thread. fastembed yields lazily, so the model runs while this list
        # is built: built here, it runs off the event loop. `tolist()` gives Python floats;
        # numpy's own float32 values are not floats, and the vector checks refuse them.
        return [vector.tolist() for vector in self._model.embed(texts)]


def load_local_embedder(cache_dir: Path, *, timeout_s: float) -> LocalEmbedder:
    """The embedder over the model in `cache_dir`, or `ModelNotAvailableError` if it cannot run."""
    return LocalEmbedder(load_model(cache_dir), timeout_s=timeout_s)


def load_model(cache_dir: Path) -> Any:
    """fastembed's `TextEmbedding` from `cache_dir`, checked on a probe text; never downloads.

    Or `ModelNotAvailableError`. fastembed and onnxruntime are imported here, not at the top:
    they take a second or two to import and are not needed while the app embeds with the fake.

    Unlike a request's errors, these keep their cause: at startup there is no document or query
    text, only the cache path and the model name.
    """
    from fastembed import TextEmbedding

    _disable_telemetry()
    try:
        model = TextEmbedding(MODEL_NAME, cache_dir=str(cache_dir), local_files_only=True)
    except Exception as error:
        # A missing model and damaged files alike: fastembed raises ValueError for both (a
        # truncated tokenizer config, say), onnxruntime its own errors for a damaged model file
        # whose size matches the download. `make model` alone repairs only the first.
        raise ModelNotAvailableError(
            f"the embedding model {MODEL_NAME} could not be loaded from {cache_dir} "
            f"({type(error).__name__}: {error}): run `make model`; if it is there already and "
            f"the cause names a damaged model or tokenizer file, delete {cache_dir} and run it "
            "again"
        ) from error
    _check_dimension(model)
    return model


# A constant, never user text: the load measures the model on it.
_PROBE_TEXT: Final = "probe"


def _check_dimension(model: TextModel) -> None:
    # fastembed's `embedding_size` comes from its list of models, not from the file it loaded:
    # only an embedding shows what the file gives.
    try:
        [vector] = list(model.embed([_PROBE_TEXT]))
        size = len(vector)
    except Exception as error:
        raise ModelNotAvailableError(f"{MODEL_NAME} could not embed a probe text") from error
    if size != DIMENSION:
        raise ModelNotAvailableError(
            f"{MODEL_NAME} gives vectors of {size} dimensions, not {DIMENSION}"
        )


def download_model(cache_dir: Path) -> None:
    """Download the model into `cache_dir` once; a model already there is kept."""
    from fastembed import TextEmbedding

    _disable_telemetry()
    TextEmbedding(MODEL_NAME, cache_dir=str(cache_dir))


def _disable_telemetry() -> None:
    # Usage events, which some onnxruntime builds collect, are not this app's to send.
    import onnxruntime

    onnxruntime.disable_telemetry_events()
