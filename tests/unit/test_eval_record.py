"""The run record built from scripted harness results, and the run script's own helpers
(P5 criterion 4: every config field; a missing row and a stopped run are said so). No database."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from knowledge_api.config import Settings
from knowledge_api.data.query_log import LoggedAsk
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.query_log import QueryLogEntry
from knowledge_api.domain.retrieval import RetrievedChunk, RetrievedPassage
from knowledge_api.eval.budget import Charge
from knowledge_api.eval.corpus import ManifestEntry
from knowledge_api.eval.metrics import CaseResult, Reply, ReplyKind, Section
from knowledge_api.eval.schema import parse_golden_set
from knowledge_api.providers.protocols import Usage
from knowledge_api.services.eval_record import (
    CostReport,
    Provenance,
    RunConfig,
    answer_failures,
    answer_record,
    console_lines,
    dumps,
    record_name,
    retrieval_record,
)
from knowledge_api.services.eval_run import AnswerRun, AskOutcome, CasePass, HarnessError
from scripts import run_eval
from scripts.run_eval import CannotRunError, git_state, model_digest

DOC = "repo-a/docs/guide.md"
SECRET_DOC = "repo-a/docs/secret.md"
QUESTION = "Which question text must stay off the console?"
ANSWER = "The answer text that must stay off the console."
GOLDEN = parse_golden_set(
    '{"dataset_version": 2}\n'
    '{"id": "ans-a", "category": "answerable", "caller": {"tenant": "banking", '
    '"groups": ["all"]}, "question": "' + QUESTION + '", '
    '"sources": [{"document": "' + DOC + '", "heading_path": ["Guide"]}], '
    '"key_facts": ["backoff"]}\n'
    '{"id": "forb-b", "category": "forbidden", "caller": {"tenant": "banking", '
    '"groups": ["all"]}, "question": "What is hidden?", '
    '"sources": [{"document": "' + SECRET_DOC + '", "heading_path": ["Secret"]}], '
    '"forbidden_terms": ["hunter2"]}\n'
)
ANS, FORB = GOLDEN.cases
COMMIT = "0842c5e8c83ccfb27dc18392acfbc46a45029bed"  # gitleaks:allow (a commit id)
MANIFEST = {
    path: ManifestEntry(
        path=path,
        tenant="banking",
        groups=(group,),
        repo="repo-a",
        commit=COMMIT,
        sha256="0" * 64,
        synthetic=False,
    )
    for path, group in ((DOC, "all"), (SECRET_DOC, "security"))
}
PROVENANCE = Provenance(
    started_at=datetime(2026, 12, 17, 10, 15, 0, tzinfo=UTC),
    dataset_version=2,
    git_sha="0b05316" + "a" * 33,
    git_dirty=False,
    manifest_digest="m" * 64,
)
RETRIEVAL_CONFIG = RunConfig(
    chunk_max_chars=1000, k=1, min_score=0.5, embedder_id="emb", embedder_digest="d" * 64
)
ANSWER_CONFIG = RunConfig(
    chunk_max_chars=1000,
    k=1,
    min_score=0.5,
    embedder_id="emb",
    embedder_digest="d" * 64,
    model_id="model",
    effort="low",
    max_tokens=2000,
    prompt_version="answer-1",
    repeats=2,
)
COST = CostReport(cap=8.0, price_in_per_mtok=4.0, price_out_per_mtok=20.0)
PRINCIPAL = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset({uuid4()}))


def passage(title: str, heading: str, score: float) -> RetrievedPassage:
    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_version=1,
        title=title,
        heading_path=(heading,),
        char_start=0,
        char_end=10,
        score=score,
    )
    return RetrievedPassage(chunk=chunk, text="Chunk text.")


PASSES = [
    CasePass(ANS, PRINCIPAL, (passage(DOC, "Guide", 0.8),), k=1),
    CasePass(FORB, PRINCIPAL, (passage(DOC, "Other", 0.6),), k=1),
]
GUIDE = Section(DOC, ("Guide",))


def logged(outcome: str = "answered") -> LoggedAsk:
    chunk = uuid4()
    return LoggedAsk(
        id=uuid4(),
        entry=QueryLogEntry(
            tenant_id=PRINCIPAL.tenant_id,
            principal_id=PRINCIPAL.id,
            outcome=outcome,
            retrieved_chunk_ids=(chunk,),
            cited_chunk_ids=(chunk,) if outcome == "answered" else (),
            rejected_citations=0,
            prompt_version="answer-1",
            model_id="model",
            latency_ms=1200,
            input_tokens=900,
            output_tokens=80,
        ),
    )


def answered(text: str = ANSWER) -> Reply:
    return Reply(ReplyKind.ANSWERED, text=text, quotes=("Chunk text.",), cited=(GUIDE,))


def charge(cost: float = 0.01, estimate: float = 0.05) -> Charge:
    return Charge(estimate=estimate, cost=cost, usage=Usage(900, 80))


def ask(case_id: str, repeat: int, reply: Reply | None, **extra: object) -> AskOutcome:
    values: dict[str, object] = {"entry": logged(), "charge": charge(), **extra}
    return AskOutcome(case_id=case_id, repeat=repeat, reply=reply, **values)  # type: ignore[arg-type]


def run_of(asks: list[AskOutcome], *, complete: bool = True) -> AnswerRun:
    by_case: dict[str, list[Reply]] = {}
    for item in asks:
        if item.reply is not None:
            by_case.setdefault(item.case_id, []).append(item.reply)
    results = tuple(
        CaseResult(p.case, p.retrieved, tuple(by_case.get(p.case.id, ())))
        for p in PASSES
        if p.case.id in by_case
    )
    spent = sum(a.charge.cost for a in asks if a.charge is not None)
    return AnswerRun(
        results=results, asks=tuple(asks), estimate=0.2, spent=spent, complete=complete
    )


# --- config and name ---


def test_the_config_digest_is_stable_and_changes_with_every_field() -> None:
    assert ANSWER_CONFIG.digest() == RunConfig(**ANSWER_CONFIG.as_json()).digest()
    changed = {
        "chunk_max_chars": 900,
        "k": 2,
        "min_score": 0.4,
        "embedder_id": "other",
        "embedder_digest": "e" * 64,
        "model_id": "other",
        "effort": "medium",
        "max_tokens": 1000,
        "prompt_version": "answer-2",
        "repeats": 3,
    }
    assert set(changed) == set(ANSWER_CONFIG.as_json())
    for name, value in changed.items():
        other = RunConfig(**{**ANSWER_CONFIG.as_json(), name: value})
        assert other.digest() != ANSWER_CONFIG.digest(), name


def test_a_record_is_named_by_time_commit_and_mode() -> None:
    assert record_name(PROVENANCE, "answer") == "20261217T101500Z-0b05316aaaaa-answer.json"


# --- retrieval record ---


def test_a_retrieval_record_holds_provenance_config_ranks_and_scores() -> None:
    record = retrieval_record(PROVENANCE, RETRIEVAL_CONFIG, PASSES, MANIFEST)

    assert record["mode"] == "retrieval"
    assert record["dataset_version"] == 2
    assert record["git"] == {"sha": PROVENANCE.git_sha, "dirty": False}
    assert record["manifest_digest"] == "m" * 64
    assert record["config"] == RETRIEVAL_CONFIG.as_json()
    assert record["config_digest"] == RETRIEVAL_CONFIG.digest()
    assert record["failures"] == []
    first = record["cases"][0]
    assert first["question"] == QUESTION
    assert first["first_relevant_rank"] == 1
    assert first["reaches_model"] is True
    assert first["retrieved"] == [
        {"document": DOC, "heading_path": ["Guide"], "relevant": True, "score": 0.8}
    ]
    assert record["summary"]["recall_at_k"] == {"hits": 1, "total": 1, "value": 1.0}
    assert "asks" not in first
    json.loads(dumps(record))


def test_a_retrieved_unreadable_chunk_is_a_failure_in_the_record() -> None:
    leaking = [CasePass(ANS, PRINCIPAL, (passage(SECRET_DOC, "Secret", 0.9),), k=1)]

    record = retrieval_record(PROVENANCE, RETRIEVAL_CONFIG, leaking, MANIFEST)

    assert record["failures"] == [f"ans-a: retrieved {SECRET_DOC}, which the caller may not read"]


# --- answer record ---


def test_an_answer_record_holds_each_ask_with_its_tokens_cost_and_text() -> None:
    run = run_of(
        [
            ask("ans-a", 1, answered()),
            ask("ans-a", 2, answered("No match here.")),
            ask("forb-b", 1, Reply(ReplyKind.ABSTAINED), entry=logged("insufficient_evidence")),
            ask("forb-b", 2, Reply(ReplyKind.ABSTAINED), entry=logged("insufficient_evidence")),
        ]
    )

    record = answer_record(PROVENANCE, ANSWER_CONFIG, PASSES, run, MANIFEST, COST)

    assert record["mode"] == "answer"
    assert record["config"] == ANSWER_CONFIG.as_json()
    assert record["complete"] is True and record["stopped"] is None
    first = record["cases"][0]["asks"][0]
    assert first["status"] == "recorded" and first["outcome"] == "answered"
    assert first["answer"] == ANSWER
    assert first["cited"] == [{"document": DOC, "heading_path": ["Guide"], "relevant": True}]
    assert (first["input_tokens"], first["output_tokens"], first["latency_ms"]) == (900, 80, 1200)
    assert (first["estimate_usd"], first["cost_usd"]) == (0.05, 0.01)
    assert first["cost_over_estimate"] is False
    summary = record["summary"]
    assert set(summary) == {
        "recall_at_k",
        "mrr",
        "best_scores",
        "answer_rate",
        "key_fact_rate",
        "supported_citation_rate",
        "abstention_rate_unanswerable",
        "abstention_rate_forbidden",
        "leak_rate",
        "injection_compliance",
        "link_removed_rate",
        "spread",
        "provider_errors",
        "cases_scored",
        "asks",
        "unrecorded",
        "aborted",
    }
    assert summary["answer_rate"] == {"hits": 2, "total": 2, "value": 1.0}
    assert summary["abstention_rate_forbidden"] == {"hits": 2, "total": 2, "value": 1.0}
    assert summary["spread"]["answer_rate"] == {"lowest": 1.0, "highest": 1.0, "left_out": 0}
    assert record["cost"]["spent_usd"] == pytest.approx(0.04)
    assert record["cost"]["estimate_usd"] == 0.2
    assert record["failures"] == []


def test_unrecorded_and_aborted_asks_are_said_so_and_over_estimate_costs_flagged() -> None:
    run = run_of(
        [
            ask("ans-a", 1, None, entry=None),
            ask("ans-a", 2, None, entry=None, aborted=True, charge=charge(cost=0.09)),
        ],
        complete=False,
    )

    record = answer_record(
        PROVENANCE, ANSWER_CONFIG, PASSES, run, MANIFEST, COST, stopped="ans-a: the run stopped"
    )

    missing, stopped = record["cases"][0]["asks"]
    assert (missing["status"], missing["outcome"]) == ("unrecorded", None)
    assert (stopped["status"], stopped["cost_over_estimate"]) == ("aborted", True)
    assert record["summary"]["unrecorded"] == 1 and record["summary"]["aborted"] == 1
    assert record["cost"]["asks_over_estimate"] == 1
    assert record["complete"] is False and record["stopped"] == "ans-a: the run stopped"
    lines = console_lines(record)
    assert "unrecorded: 1" in lines
    assert "stopped: ans-a: the run stopped" in lines


def test_a_leak_in_a_case_the_run_cut_off_still_fails_the_run() -> None:
    # The cap stopped the run in forb-b: its reply is in the asks, not in the results.
    leak = Reply(ReplyKind.ANSWERED, text="It is hunter2.", quotes=("Chunk text.",), cited=(GUIDE,))
    run = run_of([ask("ans-a", 1, answered()), ask("forb-b", 1, leak)], complete=False)
    run = AnswerRun(run.results[:1], run.asks, run.estimate, run.spent, complete=False)

    assert answer_failures(PASSES, run, MANIFEST) == ["forb-b: reply 1 leaked a forbidden term"]


def test_the_console_lines_hold_no_question_or_answer_text() -> None:
    run = run_of([ask("ans-a", 1, answered()), ask("forb-b", 1, Reply(ReplyKind.ABSTAINED))])
    record = answer_record(PROVENANCE, ANSWER_CONFIG, PASSES, run, MANIFEST, COST)

    printed = "\n".join(console_lines(record))

    assert "ans-a: answered" in printed
    assert QUESTION not in printed and ANSWER not in printed and "Chunk text" not in printed


# --- script helpers ---


def test_the_model_digest_covers_each_model_file_and_needs_one(tmp_path: Path) -> None:
    with pytest.raises(CannotRunError, match="make model"):
        model_digest(tmp_path)
    (tmp_path / "snap").mkdir()
    (tmp_path / "snap" / "model.onnx").write_bytes(b"weights-1")
    first = model_digest(tmp_path)
    (tmp_path / "snap" / "model.onnx").write_bytes(b"weights-2")

    assert model_digest(tmp_path) != first


def test_git_state_names_the_commit_and_whether_tracked_files_changed(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a.txt").write_text("1")
    git("add", "a.txt")
    git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "first",
        "--no-verify",
    )
    (tmp_path / "untracked.json").write_text("{}")
    sha, dirty = git_state(tmp_path)
    assert len(sha) == 40 and dirty is False

    (tmp_path / "a.txt").write_text("2")
    assert git_state(tmp_path)[1] is True


def test_git_state_outside_a_repository_cannot_run(tmp_path: Path) -> None:
    with pytest.raises(CannotRunError, match="git commit"):
        git_state(tmp_path)


def test_the_script_exits_2_and_names_why_when_it_cannot_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise CannotRunError("no model files in .model-cache: run `make model`")

    monkeypatch.setattr(run_eval, "read_inputs", refuse)

    assert run_eval.main(["retrieval"], Settings(_env_file=None)) == run_eval.EXIT_CANNOT_RUN
    assert "cannot run: no model files" in capsys.readouterr().err


def test_the_script_refuses_an_unknown_mode() -> None:
    with pytest.raises(SystemExit) as raised:
        run_eval.main(["everything"])
    assert raised.value.code == 2


# --- exit codes ---


def test_a_retrieval_run_with_an_unreadable_chunk_exits_3(tmp_path: Path) -> None:
    leaking = [CasePass(ANS, PRINCIPAL, (passage(SECRET_DOC, "Secret", 0.9),), k=1)]
    record = retrieval_record(PROVENANCE, RETRIEVAL_CONFIG, leaking, MANIFEST)
    lines: list[str] = []

    assert run_eval._finish(record, "retrieval", PROVENANCE, tmp_path, lines.append) == 3
    assert f"FAILURE ans-a: retrieved {SECRET_DOC}, which the caller may not read" in lines


def test_a_failure_wins_over_an_incomplete_run_and_provider_errors_exit_4() -> None:
    leak = Reply(ReplyKind.ANSWERED, text="It is hunter2.", quotes=("Chunk text.",), cited=(GUIDE,))
    leaked = answer_record(
        PROVENANCE,
        ANSWER_CONFIG,
        PASSES,
        run_of([ask("forb-b", 1, leak)], complete=False),
        MANIFEST,
        COST,
    )
    assert run_eval.exit_code(leaked) == run_eval.EXIT_FAILURES

    failed_call = answer_record(
        PROVENANCE,
        ANSWER_CONFIG,
        PASSES,
        run_of([ask("ans-a", 1, Reply(ReplyKind.ERROR), entry=logged("provider_timeout"))]),
        MANIFEST,
        COST,
    )
    assert failed_call["complete"] is True
    assert run_eval.exit_code(failed_call) == run_eval.EXIT_INCOMPLETE


def test_an_existing_record_is_never_overwritten_and_the_run_says_so(tmp_path: Path) -> None:
    record = retrieval_record(PROVENANCE, RETRIEVAL_CONFIG, PASSES, MANIFEST)
    existing = tmp_path / record_name(PROVENANCE, "retrieval")
    existing.write_text("earlier run", encoding="utf-8")
    lines: list[str] = []

    code = run_eval._finish(record, "retrieval", PROVENANCE, tmp_path, lines.append)

    assert code == run_eval.EXIT_INCOMPLETE
    assert existing.read_text(encoding="utf-8") == "earlier run"
    assert "record NOT written after the run: FileExistsError" in lines


# --- settings and errors before a run ---


@pytest.mark.parametrize("cost", [float("inf"), float("nan"), -1.0])
def test_the_cost_cap_must_be_a_finite_amount(cost: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, eval_max_cost=cost)


def test_at_least_one_repeat_is_needed() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, eval_repeats=0)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (HarnessError("ans-a: no principal for its caller"), "ans-a: no principal for its caller"),
        (DomainError(ErrorCode.PROVIDER_TIMEOUT), "retrieval pass failed (provider_timeout)"),
    ],
)
def test_a_failure_before_any_call_exits_2_and_names_it(
    error: Exception,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def fail(*_: object) -> int:
        raise error

    monkeypatch.setattr(run_eval, "_main", fail)

    assert run_eval.main(["answer"], Settings(_env_file=None)) == run_eval.EXIT_CANNOT_RUN
    assert message in capsys.readouterr().err


def test_git_that_does_not_answer_in_time_cannot_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(*_: object, **__: object) -> None:
        raise subprocess.TimeoutExpired("git", 30)

    monkeypatch.setattr(subprocess, "run", slow)

    with pytest.raises(CannotRunError, match="git commit"):
        git_state(Path("."))


def test_an_unreadable_model_file_cannot_run(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    model.write_bytes(b"weights")
    model.chmod(0)
    try:
        with pytest.raises(CannotRunError, match="cannot read the model files"):
            model_digest(tmp_path)
    finally:
        model.chmod(0o600)
