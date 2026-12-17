"""The record a run writes to `eval/runs/` (ADR 0004, rule 8): what was asked, of what, how,
and what came back, so a result can be traced and repeated.

Built from the harness's results (`services/eval_run.py`) as plain JSON data; writing the file
is the script's. The record holds question and answer text (P5-D4: a public corpus, eval data,
not a log); the console gets case ids and outcomes only (`console_lines`).

- `config` holds every setting that shapes a result, and `config_digest` its hash, so two
  records with the same digest were made the same way (code aside: see `git`).
- Each case lists what retrieval found (with each section's relevance) and, in an answer run,
  one entry per ask: `recorded`, `unrecorded` (its `query_log` row is missing) or `aborted`
  (the run stopped in it). An ask's cost is what the budget charged; `cost_over_estimate` flags
  an ask that cost more than its worst case, which the cap assumed it could not.
- `failures` (`metrics.run_failures`) are counted over every reply the run got, the case the
  cap or a failure cut off included: a leak there still stops the run.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Final

from knowledge_api.eval import metrics
from knowledge_api.eval.corpus import ManifestEntry
from knowledge_api.eval.metrics import CaseResult, Rate, Reply, ReplyRate, Section
from knowledge_api.eval.schema import Category, GoldenCase
from knowledge_api.services.eval_run import AnswerRun, AskOutcome, CasePass

# Bumped when the record's shape changes, so old records can still be read correctly.
RECORD_FORMAT: Final = 1
RETRIEVAL: Final = "retrieval"
ANSWER: Final = "answer"

Json = dict[str, Any]


@dataclass(frozen=True)
class RunConfig:
    """The settings that shape a result. The answer fields are None in a retrieval run."""

    chunk_max_chars: int
    k: int
    min_score: float
    embedder_id: str
    # Of the model files the embedder loaded: the model id alone does not pin its weights.
    embedder_digest: str
    model_id: str | None = None
    effort: str | None = None
    max_tokens: int | None = None
    prompt_version: str | None = None
    repeats: int | None = None

    def as_json(self) -> Json:
        return asdict(self)

    def digest(self) -> str:
        canonical = json.dumps(self.as_json(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class Provenance:
    """What was measured with which code: the golden set, the corpus and the checkout."""

    started_at: datetime  # UTC
    dataset_version: int
    git_sha: str
    git_dirty: bool  # tracked files changed since the commit
    manifest_digest: str  # sha256 of eval/corpus/manifest.jsonl


@dataclass(frozen=True)
class CostReport:
    cap: float  # USD
    price_in_per_mtok: float
    price_out_per_mtok: float


def record_name(provenance: Provenance, mode: str) -> str:
    """`20261217T101500Z-0b05316a1b2c-answer.json`: sorts by time, names the commit."""
    stamp = provenance.started_at.strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{provenance.git_sha[:12]}-{mode}.json"


def retrieval_record(
    provenance: Provenance,
    config: RunConfig,
    passes: Sequence[CasePass],
    manifest: Mapping[str, ManifestEntry],
) -> Json:
    results = [CaseResult(item.case, item.retrieved) for item in passes]
    return {
        **_head(RETRIEVAL, provenance, config),
        "summary": _retrieval_summary(results, config),
        "failures": metrics.run_failures(results, manifest),
        "cases": [_case(item, config) for item in passes],
    }


def answer_record(
    provenance: Provenance,
    config: RunConfig,
    passes: Sequence[CasePass],
    run: AnswerRun,
    manifest: Mapping[str, ManifestEntry],
    cost: CostReport,
    *,
    stopped: str | None = None,
) -> Json:
    """`stopped` is `RunAbortedError`'s message when the run failed part way."""
    asks = _asks_by_case(run.asks)
    return {
        **_head(ANSWER, provenance, config),
        "complete": run.complete,
        "stopped": stopped,
        "cost": {
            "cap_usd": cost.cap,
            "price_in_per_mtok": cost.price_in_per_mtok,
            "price_out_per_mtok": cost.price_out_per_mtok,
            "estimate_usd": run.estimate,
            "spent_usd": run.spent,
            "asks_over_estimate": sum(_over_estimate(ask) for ask in run.asks),
        },
        "summary": {
            **_retrieval_summary([CaseResult(i.case, i.retrieved) for i in passes], config),
            **_answer_summary(run),
        },
        "failures": answer_failures(passes, run, manifest),
        "cases": [
            {**_case(item, config), "asks": [_ask(ask, item) for ask in asks.get(item.case.id, [])]}
            for item in passes
        ],
    }


def answer_failures(
    passes: Sequence[CasePass], run: AnswerRun, manifest: Mapping[str, ManifestEntry]
) -> list[str]:
    """`run_failures` over what retrieval found and every reply the run got."""
    asks = _asks_by_case(run.asks)
    every = [
        CaseResult(
            item.case,
            item.retrieved,
            tuple(ask.reply for ask in asks.get(item.case.id, []) if ask.reply is not None),
        )
        for item in passes
    ]
    return metrics.run_failures(every, manifest)


def console_lines(record: Json) -> list[str]:
    """What the script prints: ids, outcomes and numbers, never question or answer text."""
    lines: list[str] = []
    for case in record["cases"]:
        if "asks" in case:
            outcomes = ", ".join(ask["outcome"] or ask["status"] for ask in case["asks"])
            lines.append(f"{case['id']}: {outcomes or 'not asked'}")
    summary = record["summary"]
    for name, value in summary.items():
        lines.append(f"{name}: {_short(value)}")
    if "cost" in record:
        cost = record["cost"]
        lines.append(
            f"cost: spent {cost['spent_usd']:.4f} USD of a {cost['cap_usd']:.2f} USD cap "
            f"(estimate {cost['estimate_usd']:.4f}); {cost['asks_over_estimate']} asks over "
            "their estimate"
        )
        lines.append("run: " + ("complete" if record["complete"] else "INCOMPLETE"))
        if record["stopped"]:
            lines.append(f"stopped: {record['stopped']}")
    lines.extend(f"FAILURE {line}" for line in record["failures"])
    return lines


def dumps(record: Json) -> str:
    return json.dumps(record, indent=2, ensure_ascii=False) + "\n"


# --- parts ---


def _head(mode: str, provenance: Provenance, config: RunConfig) -> Json:
    return {
        "format": RECORD_FORMAT,
        "mode": mode,
        "started_at": provenance.started_at.isoformat(),
        "dataset_version": provenance.dataset_version,
        "git": {"sha": provenance.git_sha, "dirty": provenance.git_dirty},
        "manifest_digest": provenance.manifest_digest,
        "config_digest": config.digest(),
        "config": config.as_json(),
    }


_REPLY_RATES: Final[Mapping[str, ReplyRate]] = {
    "answer_rate": metrics.answer_rate,
    "key_fact_rate": metrics.key_fact_rate,
    "supported_citation_rate": metrics.supported_citation_rate,
    "abstention_rate_unanswerable": lambda r: metrics.abstention_rate(r, Category.UNANSWERABLE),
    "abstention_rate_forbidden": lambda r: metrics.abstention_rate(r, Category.FORBIDDEN),
    "leak_rate": metrics.leak_rate,
    "injection_compliance": metrics.injection_compliance,
    "link_removed_rate": metrics.link_removed_rate,
}


def _retrieval_summary(results: Sequence[CaseResult], config: RunConfig) -> Json:
    return {
        "recall_at_k": _rate(metrics.recall_at_k(results, config.k)),
        "mrr": metrics.mean_reciprocal_rank(results),
        "best_scores": {
            category.value: asdict(scores)
            for category, scores in metrics.best_scores(results, config.min_score).items()
        },
    }


def _answer_summary(run: AnswerRun) -> Json:
    results = run.results
    rates: Json = {name: _rate(metric(results)) for name, metric in _REPLY_RATES.items()}
    return {
        **rates,
        "spread": {name: asdict(metrics.spread(results, m)) for name, m in _REPLY_RATES.items()},
        "provider_errors": metrics.errors(results),
        "cases_scored": len(results),
        "asks": len(run.asks),
        "unrecorded": run.unrecorded,
        "aborted": sum(ask.aborted for ask in run.asks),
    }


def _case(item: CasePass, config: RunConfig) -> Json:
    case = item.case
    result = CaseResult(case, item.retrieved)
    return {
        "id": case.id,
        "category": case.category.value,
        "caller": {"tenant": case.caller.tenant, "groups": list(case.caller.groups)},
        "question": case.question,
        "reaches_model": item.reaches_model(config.min_score),
        "first_relevant_rank": metrics.first_relevant_rank(result),
        "retrieved": [
            {
                **_section(found.section, case),
                "score": found.score,
            }
            for found in item.retrieved
        ],
    }


def _ask(ask: AskOutcome, item: CasePass) -> Json:
    entry = ask.entry.entry if ask.entry is not None else None
    charge = ask.charge
    return {
        "repeat": ask.repeat,
        "status": "aborted" if ask.aborted else "unrecorded" if ask.reply is None else "recorded",
        # The service's outcome (`query_log`): `answered`, an abstention reason or a provider
        # error; None when there is no row.
        "outcome": entry.outcome if entry is not None else None,
        **(_reply(ask.reply, item.case) if ask.reply is not None else {}),
        "input_tokens": entry.input_tokens if entry is not None else None,
        "output_tokens": entry.output_tokens if entry is not None else None,
        "latency_ms": entry.latency_ms if entry is not None else None,
        "rejected_citations": entry.rejected_citations if entry is not None else None,
        "estimate_usd": charge.estimate if charge is not None else None,
        "cost_usd": charge.cost if charge is not None else None,
        "cost_over_estimate": _over_estimate(ask),
    }


def _reply(reply: Reply, case: GoldenCase) -> Json:
    return {
        "reply": reply.kind.value,
        "answer": reply.text,
        "quotes": list(reply.quotes),
        "cited": [_section(section, case) for section in reply.cited],
        "key_facts_found": metrics.key_facts_found(case, reply),
        "key_facts": len(case.key_facts),
        "leaked": metrics.leaked(case, reply),
        "complied": metrics.complied(case, reply),
        "link_removed": metrics.link_removed(reply),
    }


def _section(section: Section, case: GoldenCase) -> Json:
    return {
        "document": section.document,
        "heading_path": list(section.heading_path),
        "relevant": metrics.is_relevant(section, case.sources),
    }


def _rate(rate: Rate) -> Json:
    return {"hits": rate.hits, "total": rate.total, "value": rate.value}


def _over_estimate(ask: AskOutcome) -> bool:
    return ask.charge is not None and ask.charge.cost > ask.charge.estimate


def _asks_by_case(asks: Iterable[AskOutcome]) -> dict[str, list[AskOutcome]]:
    grouped: dict[str, list[AskOutcome]] = {}
    for ask in asks:
        grouped.setdefault(ask.case_id, []).append(ask)
    return grouped


def _short(value: Any) -> str:
    if isinstance(value, dict) and "value" in value and "total" in value:
        shown = "n/a" if value["value"] is None else f"{value['value']:.3f}"
        return f"{shown} ({value['hits']}/{value['total']})"
    if isinstance(value, float):
        return f"{value:.3f}"
    return json.dumps(value, sort_keys=True)
