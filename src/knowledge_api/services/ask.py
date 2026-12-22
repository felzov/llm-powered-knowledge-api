"""Ask: a question answered only from chunks the caller may read, with verified citations.

The steps, each of which can end the request:

1. embed the question (a failure is a 503 / 504, as for search);
2. retrieve the nearest readable passages; none, or a best score below `min_score`, is
   `insufficient_evidence` without asking the model (ADR 0003, rule 2);
3. ask the model, which sees the passages as `S1`…`Sk` (rule 4); a provider failure is a 503
   (unavailable), 504 (timeout) or 502 (the provider refused the request, or its reply could
   not be read; ADR 0005), a reply outside the schema `invalid_model_output`, and a tenant
   budget that does not allow the call a 429 `budget_exceeded` (the model is not called);
4. read the stop reason: `max_tokens` is `truncated`, `refusal` is `refused` (rule 7);
5. keep the citations the server can verify, each once; none left is `no_verified_citation`
   (rule 1); a reply whose status is `insufficient_evidence` abstains whatever it cites;
6. escape link markup, and replace bare addresses that no cited chunk contains (rule 8);
7. record the request in `query_log`, ids and counts only (rule 9). The row is written in its
   own transaction after the answer is decided; if the write fails, it is logged and the answer
   is still returned (PLAN P4-D7). Provider failures (502, 503, 504) and a refused budget
   (429) are recorded too (P4-D8), each under its error code.

The model is built for each request by `model_for(principal)`, so that a budget wrapper can
charge the caller's tenant (`services/budget.py`); the app composes it in `main.py`.

What is not recorded: a request that fails on the database before the answer (retrieval), which
goes up as a 500 with its SQLSTATE in the request log, and could not have written a row either;
a request cancelled before its row is written (the client went away); and a row that breaks the
log's own rules (`QueryLogEntry`), which is a bug in this module and also a 500.

No connection is held while the embedder or the model works. Nothing the caller or a document
wrote (question, passages, answer, quotes) reaches a log line: only counts, codes and types.
"""

import logging
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.errors import describe_error
from knowledge_api.data.query_log import insert_query_log
from knowledge_api.data.retrieval import retrieve_visible_passages
from knowledge_api.domain.answers import (
    Abstained,
    Answered,
    Citation,
    ReasonCode,
    SourceRef,
)
from knowledge_api.domain.citations import CitedQuote, verify_quotes
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.links import neutralise_links
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.prompt import PROMPT_VERSION, source_id
from knowledge_api.domain.query_log import ANSWERED, OUTCOMES, QueryLogEntry
from knowledge_api.domain.retrieval import RetrievedPassage
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderError,
    ProviderRejectedError,
    ProviderReplyError,
    ProviderTimeoutError,
)
from knowledge_api.providers.protocols import (
    AnswerModel,
    AnswerRequest,
    Embedder,
    ModelReply,
    SourceChunk,
    StopReason,
    Usage,
)
from knowledge_api.services.budget import BudgetExceededError
from knowledge_api.services.search import checked_query_vector

logger = logging.getLogger(__name__)

# The error codes a request ends with that are recorded in `query_log`: a provider failure, or
# a budget that did not allow the call.
_RECORDED_CODES = frozenset(
    {
        ErrorCode.PROVIDER_UNAVAILABLE,
        ErrorCode.PROVIDER_TIMEOUT,
        ErrorCode.PROVIDER_ERROR,
        ErrorCode.BUDGET_EXCEEDED,
    }
)


@dataclass
class _Record:
    """What `query_log` will say about this request, filled in as the steps run."""

    retrieved: tuple[UUID, ...] = ()
    cited: tuple[UUID, ...] = ()
    rejected: int = 0
    asked_model: bool = False
    usage: Usage | None = None
    rejections: Counter[str] = field(default_factory=Counter)
    links_removed: int = 0


class AskService:
    def __init__(
        self,
        engine: AsyncEngine,
        embedder: Embedder,
        model_for: Callable[[Principal], AnswerModel],
        *,
        min_score: float,
    ) -> None:
        self._engine = engine
        self._embedder = embedder
        self._model_for = model_for
        self._min_score = min_score

    async def ask(self, principal: Principal, question: str, k: int) -> Answered | Abstained:
        """An answer or an abstention; `DomainError` with a provider code if a provider failed."""
        started = time.perf_counter()
        record = _Record()
        model = self._model_for(principal)
        try:
            result = await self._answer(principal, model, question, k, record)
        except DomainError as error:
            # Provider failures and a refused budget are recorded, then returned as an error
            # response. Every other failure (a database error, a bug) goes up unrecorded, as the
            # docstring says. Every recorded code is an outcome since migration 0004; the second
            # test stays so that a code added later without one is not written (the entry would
            # refuse it).
            if error.code in _RECORDED_CODES and error.code.value in OUTCOMES:
                await self._log(principal, model, error.code.value, record, started)
            raise
        outcome = ANSWERED if isinstance(result, Answered) else result.reason.value
        await self._log(principal, model, outcome, record, started)
        return result

    async def _answer(
        self, principal: Principal, model: AnswerModel, question: str, k: int, record: _Record
    ) -> Answered | Abstained:
        if not principal.group_ids:
            # Nothing is readable, so there is nothing to embed the question for.
            return Abstained(reason=ReasonCode.INSUFFICIENT_EVIDENCE)
        vector = await checked_query_vector(self._embedder, question)
        async with self._engine.connect() as connection:
            passages = await retrieve_visible_passages(
                connection, principal, vector, self._embedder.model_id, k
            )
        record.retrieved = tuple(passage.chunk.chunk_id for passage in passages)
        if not passages or passages[0].chunk.score < self._min_score:
            return Abstained(reason=ReasonCode.INSUFFICIENT_EVIDENCE)

        # The model cites `S1`…`Sk`; this maps them back to what was sent.
        sent = {source_id(index): passage for index, passage in enumerate(passages)}
        reply = await self._ask_model(model, question, sent, record)
        if reply is None:
            return Abstained(reason=ReasonCode.INVALID_MODEL_OUTPUT)
        if reply.stop_reason is StopReason.MAX_TOKENS:
            return Abstained(reason=ReasonCode.TRUNCATED)
        if reply.stop_reason is StopReason.REFUSAL:
            return Abstained(reason=ReasonCode.REFUSED)
        output = reply.output
        if output is None:  # pragma: no cover - `ModelReply` refuses END_TURN without output
            raise AssertionError("an end_turn reply without output")
        if output.status == "insufficient_evidence":
            return Abstained(reason=ReasonCode.INSUFFICIENT_EVIDENCE)

        verification = verify_quotes(
            output.citations, {key: passage.text for key, passage in sent.items()}
        )
        record.rejected = len(verification.rejected)
        record.rejections.update(reason.value for reason in verification.rejected)
        citations = _unique(verification.verified)
        if not citations:
            return Abstained(reason=ReasonCode.NO_VERIFIED_CITATION)
        cited = [sent[quote.chunk_id] for quote in citations]
        record.cited = tuple(dict.fromkeys(passage.chunk.chunk_id for passage in cited))

        links = neutralise_links(output.answer, (passage.text for passage in cited))
        record.links_removed = links.removed
        return Answered(
            text=links.text,
            citations=tuple(
                _citation(quote, passage) for quote, passage in zip(citations, cited, strict=True)
            ),
        )

    async def _ask_model(
        self,
        model: AnswerModel,
        question: str,
        sent: dict[str, RetrievedPassage],
        record: _Record,
    ) -> ModelReply | None:
        """The model's reply; None for one outside the schema; `DomainError` if it failed."""
        request = AnswerRequest(
            question=question,
            sources=tuple(SourceChunk(id=key, text=passage.text) for key, passage in sent.items()),
        )
        record.asked_model = True
        try:
            reply = await model.answer(request)
        except BudgetExceededError:
            # Before any attempt, or before a retry: the model was not called for this attempt.
            raise DomainError(ErrorCode.BUDGET_EXCEEDED) from None
        except ModelOutputError as error:
            # It replied and was billed, but not in the schema.
            record.usage = error.usage
            logger.warning("the model's reply did not match the answer schema")
            return None
        except ProviderTimeoutError:
            logger.warning("the answer model timed out")
            raise DomainError(ErrorCode.PROVIDER_TIMEOUT) from None
        except (ProviderRejectedError, ProviderReplyError) as error:
            # Asking again would not help: the request was refused, or the reply was unreadable.
            logger.warning("the answer model failed (%s)", type(error).__name__)
            raise DomainError(ErrorCode.PROVIDER_ERROR) from None
        except ProviderError as error:
            logger.warning("the answer model failed (%s)", type(error).__name__)
            raise DomainError(ErrorCode.PROVIDER_UNAVAILABLE) from None
        record.usage = reply.usage
        return reply

    async def _log(
        self,
        principal: Principal,
        model: AnswerModel,
        outcome: str,
        record: _Record,
        started: float,
    ) -> None:
        entry = QueryLogEntry(
            tenant_id=principal.tenant_id,
            principal_id=principal.id,
            outcome=outcome,
            retrieved_chunk_ids=record.retrieved,
            cited_chunk_ids=record.cited,
            rejected_citations=record.rejected,
            prompt_version=PROMPT_VERSION if record.asked_model else None,
            model_id=model.model_id if record.asked_model else None,
            latency_ms=round((time.perf_counter() - started) * 1000),
            input_tokens=record.usage.input_tokens if record.usage else None,
            output_tokens=record.usage.output_tokens if record.usage else None,
        )
        # Counts and codes only: the same facts as the row, readable without the database.
        logger.info(
            "ask finished: outcome=%s retrieved=%d cited=%d rejected=%d by_reason=%s "
            "links_removed=%d",
            outcome,
            len(record.retrieved),
            len(record.cited),
            record.rejected,
            dict(sorted(record.rejections.items())),
            record.links_removed,
        )
        try:
            async with self._engine.begin() as connection:
                await insert_query_log(connection, entry)
        except (SQLAlchemyError, OSError) as error:
            # The answer is already decided and is still returned (P4-D7). OSError covers
            # TimeoutError and a refused connection, which asyncpg raises as they are.
            logger.error("writing the query log failed (%s)", describe_error(error))


def _unique(quotes: Sequence[CitedQuote]) -> list[CitedQuote]:
    """Each verified (source, quote) pair once, in reply order."""
    return list(dict.fromkeys(quotes))


def _citation(quote: CitedQuote, passage: RetrievedPassage) -> Citation:
    chunk = passage.chunk
    return Citation(
        chunk_id=chunk.chunk_id,
        quote=quote.quote,
        source=SourceRef(
            document_id=chunk.document_id,
            document_version=chunk.document_version,
            heading_path=chunk.heading_path,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
        ),
    )
