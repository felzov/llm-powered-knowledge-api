"""Deterministic fakes for the provider Protocols: no network, no randomness.

The tests use both. `FakeEmbedder` is also what the app embeds with until a real embedder is
configured, so an upload runs end to end on a machine without the model.

`FakeEmbedder` derives each vector from a hash of the text, so the same text always gets the same
vector, in any process. Similar texts do *not* get similar vectors: the fake proves the pipeline
(storage, filtering, ordering), never retrieval quality. Tests with fakes prove the pipeline,
not the model.

Both fakes record their calls and replay scripted failures, so a test can assert "the model was
called 0 times" or "the second call timed out".
"""

import hashlib
import math
import struct
from collections import deque
from collections.abc import Iterable, Sequence

from knowledge_api.providers.errors import ProviderError
from knowledge_api.providers.protocols import (
    AnswerRequest,
    ModelOutput,
    ModelReply,
    StopReason,
    Usage,
)


class FakeEmbedder:
    def __init__(
        self,
        *,
        dimension: int = 8,
        model_id: str = "fake-embedder-v1",
        faults: Iterable[ProviderError] = (),
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be at least 1")
        self._dimension = dimension
        self._model_id = model_id
        # Raised one per call, in order, before any vector is computed; then calls succeed.
        self._faults = deque(faults)
        self.calls = 0
        self.texts_embedded = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self._start_call()
        self.texts_embedded += len(texts)
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        self._start_call()
        self.texts_embedded += 1
        return self._vector(text)

    def _start_call(self) -> None:
        self.calls += 1
        if self._faults:
            raise self._faults.popleft()

    def _vector(self, text: str) -> list[float]:
        # Expand SHA-256 with a counter until there are enough bytes, map each 4-byte word to
        # [-1, 1), then scale to unit length so cosine distance behaves as with real models.
        needed = self._dimension * 4
        stream = b""
        counter = 0
        while len(stream) < needed:
            stream += hashlib.sha256(counter.to_bytes(4, "big") + text.encode()).digest()
            counter += 1
        words = struct.unpack(f">{self._dimension}I", stream[:needed])
        raw = [word / 2**31 - 1.0 for word in words]
        norm = math.sqrt(sum(x * x for x in raw))
        # A zero vector needs all words equal to 2**31: not reachable from a hash in practice.
        return [x / norm for x in raw]


class FakeAnswerModel:
    """Replays a script: each call takes the next item, returning a reply or raising an error."""

    def __init__(
        self,
        script: Iterable[ModelReply | ProviderError],
        *,
        model_id: str = "fake-answer-model-v1",
    ) -> None:
        self._script = deque(script)
        self._model_id = model_id
        # Every request as received, so a test can check what the model was shown.
        self.requests: list[AnswerRequest] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def calls(self) -> int:
        return len(self.requests)

    async def answer(self, request: AnswerRequest) -> ModelReply:
        self.requests.append(request)
        if not self._script:
            # A test that calls the model more often than it scripted has a bug: fail loudly.
            raise AssertionError(f"FakeAnswerModel called {self.calls} times, script exhausted")
        step = self._script.popleft()
        if isinstance(step, ProviderError):
            raise step
        return step


class AbstainingAnswerModel:
    """What the app answers with until a real model is wired in with budgets (PLAN P4-D5, P6).

    Every question gets `insufficient_evidence`, with no tokens used: `/ask` runs end to end
    (retrieval, threshold, the log row) without a paid call, and never claims an answer.
    """

    model_id = "fake-abstaining-model-v1"

    async def answer(self, request: AnswerRequest) -> ModelReply:
        return ModelReply(
            stop_reason=StopReason.END_TURN,
            usage=Usage(input_tokens=0, output_tokens=0),
            output=ModelOutput(status="insufficient_evidence", answer="", citations=()),
        )
