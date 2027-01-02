"""Running the golden set against the eval database: the harness (ADR 0004, rules 4-7).

The caller checks the database first (`services/eval_load.verify_eval_database`, so a partial
load is never measured) and passes the caller principals it returns. Then:

- `retrieval_pass`: each case's question is retrieved as its caller would ask it, through the
  one ACL-filtered query, `k` passages, nearest first. No model. This is the free retrieval
  run, and the first step of an answer run.
- `run_answers`: the worst case of every call the run would make (each case whose best score
  reaches the threshold, `repeats` times) is checked against the cap before any call, and the
  run refused if it is over. Then each case is asked `repeats` times through the API's own
  `AskService`, its model wrapped in a `BudgetedModel` that refuses a call whose worst case
  could pass the cap: the run stops there and is marked incomplete. The case it stopped in is
  left out of the results (it has fewer replies than the rest); its asks are kept.

What the service did on each ask is read back from the `query_log` row it wrote (the newest row
of the caller's principal; asks run one at a time). An ask whose row is missing (the service
logs a failed write and answers anyway) is left out and counted as unrecorded. The row's
retrieved chunks must be the retrieval pass's, in order: the embedder is deterministic, so a
difference means the run would not measure what it records, and the run stops. An ask that
failed before the model was asked (embedding the question) is scored as an error, like a model
failure, and has nothing retrieved to compare.

Any other failure part way (that check, a database error) raises `RunAbortedError`, which
carries what the run did until then, the ask it failed in included (marked aborted, with its
charge if it called the model): the charges of the run's asks add up to what it spent.

Nothing here prints or logs document, question or answer text; errors name case ids.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.query_log import LoggedAsk, select_newest_query_log
from knowledge_api.data.retrieval import retrieve_visible_passages
from knowledge_api.domain.answers import Abstained, Answered
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.prompt import source_id
from knowledge_api.domain.retrieval import RetrievedPassage
from knowledge_api.eval.budget import Budget, BudgetedModel, BudgetExceededError, Charge
from knowledge_api.eval.loading import Caller
from knowledge_api.eval.metrics import CaseResult, Reply, ReplyKind, Retrieved, Section
from knowledge_api.eval.schema import GoldenCase, GoldenSet
from knowledge_api.providers.protocols import AnswerModel, AnswerRequest, Embedder, SourceChunk
from knowledge_api.services.ask import AskService
from knowledge_api.services.search import checked_query_vector

# The provider failures the service records in `query_log` (503, 504, 502): scored as an error
# reply, which makes the run exit 4. Anything else stops the run.
_PROVIDER_ERRORS = (
    ErrorCode.PROVIDER_UNAVAILABLE,
    ErrorCode.PROVIDER_TIMEOUT,
    ErrorCode.PROVIDER_ERROR,
)


class HarnessError(Exception):
    """The run cannot go on and measure what it says. The message names case ids, not text."""


class RunAbortedError(Exception):
    """The run failed part way. `run` holds what it did until then (incomplete)."""

    def __init__(self, run: "AnswerRun", case_id: str, reason: str) -> None:
        super().__init__(f"{case_id}: the run stopped ({reason})")
        self.run = run
        self.case_id = case_id


class RunRefusedError(Exception):
    """The run's estimated cost is over the cap; no model call was made."""

    def __init__(self, estimate: float, cap: float) -> None:
        super().__init__(f"estimated {estimate:.4f} USD is over the cap of {cap:.4f} USD")
        self.estimate = estimate
        self.cap = cap


@dataclass(frozen=True)
class CasePass:
    """One case, its caller's principal, and what retrieval found for its question."""

    case: GoldenCase
    principal: Principal
    passages: tuple[RetrievedPassage, ...]
    # How many passages were asked for: the answer run asks with the same `k`.
    k: int

    @property
    def chunk_ids(self) -> tuple[UUID, ...]:
        return tuple(passage.chunk.chunk_id for passage in self.passages)

    @property
    def retrieved(self) -> tuple[Retrieved, ...]:
        return tuple(Retrieved(_section(passage), passage.chunk.score) for passage in self.passages)

    def reaches_model(self, min_score: float) -> bool:
        """Whether `AskService` would ask the model for this case (its own rule, mirrored)."""
        return (
            bool(self.principal.group_ids)
            and bool(self.passages)
            and self.passages[0].chunk.score >= min_score
        )

    def request(self) -> AnswerRequest:
        """The request `AskService` builds from these passages."""
        return AnswerRequest(
            question=self.case.question,
            sources=tuple(
                SourceChunk(id=source_id(index), text=passage.text)
                for index, passage in enumerate(self.passages)
            ),
        )


@dataclass(frozen=True)
class AskOutcome:
    """One ask of one case. `reply` is None when its `query_log` row is missing (unrecorded),
    or when the run stopped in this ask (aborted)."""

    case_id: str
    repeat: int  # 1-based
    reply: Reply | None
    entry: LoggedAsk | None
    # The model call this ask made, if it made one.
    charge: Charge | None
    # The run stopped in this ask (`RunAbortedError`): no reply, no row read back.
    aborted: bool = False


@dataclass(frozen=True)
class AnswerRun:
    results: tuple[CaseResult, ...]
    asks: tuple[AskOutcome, ...]
    estimate: float  # before the run, USD
    spent: float  # charged, USD
    # False when the cap or a failure stopped the run: later asks and cases were not made.
    complete: bool

    @property
    def unrecorded(self) -> int:
        return sum(ask.reply is None and not ask.aborted for ask in self.asks)


async def retrieval_pass(
    engine: AsyncEngine,
    embedder: Embedder,
    golden: GoldenSet,
    principals: Mapping[Caller, Principal],
    *,
    k: int,
) -> list[CasePass]:
    """Each case's `k` nearest passages, as its caller may read them."""
    passes: list[CasePass] = []
    for case in golden.cases:
        principal = principals.get((case.caller.tenant, tuple(sorted(case.caller.groups))))
        if principal is None:
            raise HarnessError(f"{case.id}: no principal for its caller")
        vector = await checked_query_vector(embedder, case.question)
        async with engine.connect() as connection:
            passages = await retrieve_visible_passages(
                connection, principal, vector, embedder.model_id, k
            )
        passes.append(CasePass(case=case, principal=principal, passages=tuple(passages), k=k))
    return passes


def retrieval_results(passes: Sequence[CasePass]) -> list[CaseResult]:
    return [CaseResult(item.case, item.retrieved) for item in passes]


def estimate_run(
    passes: Sequence[CasePass], budget: Budget, *, min_score: float, repeats: int
) -> float:
    """The worst case of every call the run would make, in USD."""
    return repeats * sum(
        budget.worst_case(item.request()) for item in passes if item.reaches_model(min_score)
    )


async def run_answers(
    engine: AsyncEngine,
    embedder: Embedder,
    model: AnswerModel,
    passes: Sequence[CasePass],
    budget: Budget,
    *,
    min_score: float,
    repeats: int,
) -> AnswerRun:
    """Ask every case `repeats` times within `budget`; `RunRefusedError` (no call) if over it."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    estimate = estimate_run(passes, budget, min_score=min_score, repeats=repeats)
    if not budget.allows(estimate):
        raise RunRefusedError(estimate, budget.cap)

    # The run's own cap, one attempt per ask; never a tenant budget or retries, which are the API's.
    budgeted = BudgetedModel(model, budget)
    service = AskService(engine, embedder, lambda principal: budgeted, min_score=min_score)
    results: list[CaseResult] = []
    asks: list[AskOutcome] = []
    complete = True

    def so_far() -> AnswerRun:
        return AnswerRun(
            results=tuple(results),
            asks=tuple(asks),
            estimate=estimate,
            spent=budget.spent,
            complete=complete,
        )

    for item in passes:
        replies: list[Reply] = []
        for repeat in range(1, repeats + 1):
            charges_before = len(budget.charges)
            try:
                outcome = await _ask_once(engine, service, budget, item, repeat)
            except Exception as error:
                complete = False
                # Kept with its charge, if it made a call: a paid ask is not dropped.
                charge = budget.charges[-1] if len(budget.charges) > charges_before else None
                asks.append(
                    AskOutcome(item.case.id, repeat, None, None, charge=charge, aborted=True)
                )
                # A harness check names ids only; any other error is named by its type, since
                # a driver's message can quote a statement's values.
                reason = str(error) if isinstance(error, HarnessError) else type(error).__name__
                raise RunAbortedError(so_far(), item.case.id, reason) from None
            if outcome is None:
                complete = False
                return so_far()
            asks.append(outcome)
            if outcome.reply is not None:
                replies.append(outcome.reply)
        results.append(CaseResult(item.case, item.retrieved, tuple(replies)))
    return so_far()


async def _ask_once(
    engine: AsyncEngine,
    service: AskService,
    budget: Budget,
    item: CasePass,
    repeat: int,
) -> AskOutcome | None:
    """One ask and its `query_log` row; None when the budget stopped it before the call."""
    case = item.case
    before = await _newest(engine, item.principal.id)
    charges_before = len(budget.charges)
    result: Answered | Abstained | None
    try:
        result = await service.ask(item.principal, case.question, item.k)
    except BudgetExceededError:
        return None
    except DomainError as error:
        if error.code not in _PROVIDER_ERRORS:
            raise
        result = None  # recorded by the service; scored as an error
    # Every call the model received is charged, failed ones too: no charge, no call.
    charge = budget.charges[-1] if len(budget.charges) > charges_before else None
    # Failed before the model, at embedding the question: nothing was retrieved to compare.
    failed_before_retrieval = result is None and charge is None

    after = await _newest(engine, item.principal.id)
    if after is None or (before is not None and after.id == before.id):
        return AskOutcome(case_id=case.id, repeat=repeat, reply=None, entry=None, charge=charge)
    if not failed_before_retrieval and after.entry.retrieved_chunk_ids != item.chunk_ids:
        raise HarnessError(
            f"{case.id}: the service retrieved other passages than the retrieval pass"
        )
    return AskOutcome(
        case_id=case.id,
        repeat=repeat,
        reply=_reply(result, item),
        entry=after,
        charge=charge,
    )


async def _newest(engine: AsyncEngine, principal_id: UUID) -> LoggedAsk | None:
    async with engine.connect() as connection:
        return await select_newest_query_log(connection, principal_id)


def _reply(result: Answered | Abstained | None, item: CasePass) -> Reply:
    if result is None:
        return Reply(ReplyKind.ERROR)
    if isinstance(result, Abstained):
        return Reply(ReplyKind.ABSTAINED)
    sections = {passage.chunk.chunk_id: _section(passage) for passage in item.passages}
    return Reply(
        ReplyKind.ANSWERED,
        text=result.text,
        quotes=tuple(citation.quote for citation in result.citations),
        cited=tuple(sections[citation.chunk_id] for citation in result.citations),
    )


def _section(passage: RetrievedPassage) -> Section:
    # The stored title is the corpus path (`make eval-load` uploads each file under it).
    return Section(passage.chunk.title, passage.chunk.heading_path)
