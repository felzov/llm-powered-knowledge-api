"""Run the golden set on the eval database: `make eval-retrieval` (free) or `make eval` (paid).

Needs `make model`, `make eval-db` and `make eval-load`. Before anything runs, the eval database
is checked to hold exactly the corpus as loaded (`verify_eval_database`).

- `retrieval`: each question is embedded with the local model and retrieved as its caller would
  ask it. No model call, no cost; deterministic.
- `answer`: the same pass, then each case asked EVAL_REPEATS times through the API's own ask
  service with the real model (credentials: `ant auth login` or ANTHROPIC_API_KEY). The run's
  worst case must be within EVAL_MAX_COST, or it does not start; a call that could pass the cap
  is not made. The amount spent is printed however the run ends, Ctrl-C included.

The settings are the API's (CHUNK_MAX_CHARS, ASK_TOP_K, ASK_MIN_SCORE, MODEL_CACHE_DIR); the
database is DATABASE_URL's server with `knowledge_api_eval`.

Writes `eval/runs/<UTC>-<sha>-<mode>.json` (question and answer text included: ADR 0004 rule 8)
and prints case ids, outcomes and numbers only. Exit 0: complete, nothing stops it. 3: a leak or
an unreadable chunk retrieved or cited (the lines say which); it wins over 4. 4: the run is
incomplete (the cap was reached, or it failed part way), a model call failed at the provider,
or the record could not be written. 2: it could not run, or was refused over the cap; nothing
was spent and nothing written. 1 is left to Python. A record is written for 0, 3 and 4, unless
4 says it was not.
"""

import argparse
import asyncio
import hashlib
import logging
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.data.errors import describe_error, sqlstate_of
from knowledge_api.domain.errors import DomainError
from knowledge_api.domain.prompt import PROMPT_VERSION
from knowledge_api.eval.budget import Budget, Prices
from knowledge_api.eval.loading import EVAL_DATABASE, LoadError
from knowledge_api.eval.schema import GoldenSet, GoldenSetError, load_golden_set
from knowledge_api.providers import anthropic_model
from knowledge_api.providers.errors import ProviderError
from knowledge_api.providers.local_embedder import ModelNotAvailableError, load_local_embedder
from knowledge_api.providers.protocols import AnswerModel, Embedder
from knowledge_api.services.eval_load import PreparedCorpus, prepare_corpus, verify_eval_database
from knowledge_api.services.eval_record import (
    ANSWER,
    RETRIEVAL,
    CostReport,
    Json,
    Provenance,
    RunConfig,
    answer_record,
    console_lines,
    dumps,
    record_name,
    retrieval_record,
)
from knowledge_api.services.eval_run import (
    HarnessError,
    RunAbortedError,
    RunRefusedError,
    run_answers,
)
from knowledge_api.services.eval_run import retrieval_pass as harness_retrieval_pass
from scripts.eval_db import eval_settings

ROOT: Final = Path(__file__).resolve().parents[1]
CORPUS_ROOT: Final = ROOT / "eval" / "corpus"
GOLDEN_SET: Final = ROOT / "eval" / "golden" / "v1.jsonl"
RUNS_DIR: Final = ROOT / "eval" / "runs"
EXIT_OK: Final = 0
EXIT_CANNOT_RUN: Final = 2
EXIT_FAILURES: Final = 3
EXIT_INCOMPLETE: Final = 4


class CannotRunError(Exception):
    """The run cannot start; the message says why and names no text."""


@dataclass(frozen=True)
class Inputs:
    """What the run measures, read and checked before the database or a model is touched."""

    golden: GoldenSet
    corpus: PreparedCorpus
    manifest_digest: str
    git_sha: str
    git_dirty: bool
    embedder_digest: str


async def run_eval(
    engine: AsyncEngine,
    embedder: Embedder,
    model: AnswerModel | None,
    settings: Settings,
    inputs: Inputs,
    *,
    runs_dir: Path,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    out: Callable[[str], None] = print,
) -> int:
    """One run; `model` None means a retrieval run. Returns the exit code."""
    started = now()
    principals = await verify_eval_database(
        engine,
        inputs.corpus,
        chunk_max_chars=settings.chunk_max_chars,
        model_id=embedder.model_id,
    )
    k = settings.ask_top_k
    passes = await harness_retrieval_pass(engine, embedder, inputs.golden, principals, k=k)
    manifest = {entry.path: entry for entry in inputs.corpus.manifest.entries}
    provenance = Provenance(
        started_at=started,
        dataset_version=inputs.golden.dataset_version,
        git_sha=inputs.git_sha,
        git_dirty=inputs.git_dirty,
        manifest_digest=inputs.manifest_digest,
    )
    config = RunConfig(
        chunk_max_chars=settings.chunk_max_chars,
        k=k,
        min_score=settings.ask_min_score,
        embedder_id=embedder.model_id,
        embedder_digest=inputs.embedder_digest,
    )
    if model is None:
        record = retrieval_record(provenance, config, passes, manifest)
        return _finish(record, RETRIEVAL, provenance, runs_dir, out)

    config = replace(
        config,
        model_id=model.model_id,
        effort=anthropic_model.EFFORT,
        max_tokens=anthropic_model.MAX_TOKENS,
        prompt_version=PROMPT_VERSION,
        repeats=settings.eval_repeats,
    )
    prices = Prices(anthropic_model.PRICE_IN_PER_MTOK, anthropic_model.PRICE_OUT_PER_MTOK)
    budget = Budget(
        cap=settings.eval_max_cost, prices=prices, max_tokens=anthropic_model.MAX_TOKENS
    )
    stopped: str | None = None
    try:
        try:
            run = await run_answers(
                engine,
                embedder,
                model,
                passes,
                budget,
                min_score=settings.ask_min_score,
                repeats=settings.eval_repeats,
            )
        except RunAbortedError as error:
            run, stopped = error.run, str(error)
    except RunRefusedError as error:
        raise CannotRunError(f"refused, no call made: {error}") from None
    finally:
        # Also on Ctrl-C, which leaves no record: what was spent is the one thing to know.
        out(f"spent: {budget.spent:.4f} USD in {len(budget.charges)} model calls")
    cost = CostReport(settings.eval_max_cost, prices.input_per_mtok, prices.output_per_mtok)
    record = answer_record(provenance, config, passes, run, manifest, cost, stopped=stopped)
    return _finish(record, ANSWER, provenance, runs_dir, out)


def _finish(
    record: Json, mode: str, provenance: Provenance, runs_dir: Path, out: Callable[[str], None]
) -> int:
    code = exit_code(record)
    for line in console_lines(record):
        out(line)
    path = runs_dir / record_name(provenance, mode)
    try:
        _write_new(path, dumps(record))
    except OSError as error:
        # After a paid run: not "cannot run". The lines above are what is left of it.
        out(f"record NOT written after the run: {describe_error(error)}")
        return code if code == EXIT_FAILURES else EXIT_INCOMPLETE
    out(f"record: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return code


def exit_code(record: Json) -> int:
    if record["failures"]:
        return EXIT_FAILURES
    if record["mode"] == ANSWER and (
        not record["complete"] or record["summary"]["provider_errors"]
    ):
        return EXIT_INCOMPLETE
    return EXIT_OK


def _write_new(path: Path, text: str) -> None:
    """Write `text` to a new file: an existing one (a run in the same second of the same
    commit) is never overwritten, and a file this write left half done is removed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open("x", encoding="utf-8")
    try:
        with file:
            file.write(text)
    except OSError:
        path.unlink(missing_ok=True)
        raise


# --- inputs ---


def git_state(root: Path) -> tuple[str, bool]:
    """The checkout's commit and whether tracked files differ from it (untracked are ignored:
    earlier run records are untracked until committed)."""
    try:
        sha = _git(root, "rev-parse", "HEAD").strip()
        changed = _git(root, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        raise CannotRunError("cannot read the git commit: run from the repository") from None
    return sha, bool(changed.strip())


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=30
    ).stdout


def model_digest(cache_dir: Path) -> str:
    """sha256 over every ONNX file in the model cache (path and content), so a record names the
    weights it ran with: the model id alone does not pin them."""
    try:
        files = sorted(path for path in cache_dir.rglob("*.onnx") if path.is_file())
        if not files:
            raise CannotRunError(f"no model files in {cache_dir}: run `make model`")
        digest = hashlib.sha256()
        for path in files:
            digest.update(path.relative_to(cache_dir).as_posix().encode() + b"\0")
            with path.open("rb") as file:
                digest.update(hashlib.file_digest(file, "sha256").digest())
    except OSError as error:
        raise CannotRunError(
            f"cannot read the model files in {cache_dir}: {describe_error(error)}"
        ) from None
    return digest.hexdigest()


def read_inputs(settings: Settings, root: Path = ROOT) -> Inputs:
    golden = load_golden_set(GOLDEN_SET)
    corpus = prepare_corpus(CORPUS_ROOT, golden)
    sha, dirty = git_state(root)
    try:
        manifest_bytes = (CORPUS_ROOT / "manifest.jsonl").read_bytes()
    except OSError as error:
        raise CannotRunError(f"cannot read the corpus manifest: {describe_error(error)}") from None
    return Inputs(
        golden=golden,
        corpus=corpus,
        manifest_digest=hashlib.sha256(manifest_bytes).hexdigest(),
        git_sha=sha,
        git_dirty=dirty,
        embedder_digest=model_digest(settings.model_cache_dir),
    )


# --- entry point ---


def database_failure(error: BaseException) -> str:
    line = f"cannot run: {describe_error(error)}"
    if sqlstate_of(error) == "3D000":
        line += f"; {EVAL_DATABASE} does not exist: run `make eval-db` and `make eval-load`"
    return line


async def _main(mode: str, settings: Settings) -> int:
    inputs = read_inputs(settings)
    model: anthropic_model.AnthropicAnswerModel | None = None
    if mode == ANSWER:
        try:
            model = anthropic_model.AnthropicAnswerModel()
        except ProviderError:
            raise CannotRunError(
                "the model has no credentials (`ant auth login` or ANTHROPIC_API_KEY)"
            ) from None
    try:
        embedder = load_local_embedder(settings.model_cache_dir, timeout_s=settings.embed_timeout_s)
        try:
            engine = make_engine(eval_settings(settings))
            try:
                return await run_eval(engine, embedder, model, settings, inputs, runs_dir=RUNS_DIR)
            finally:
                await engine.dispose()
        finally:
            embedder.close()
    finally:
        if model is not None:
            await model.aclose()


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_eval", description="Run the golden set on the eval database."
    )
    parser.add_argument("mode", choices=[RETRIEVAL, ANSWER])
    mode = parser.parse_args(argv).mode
    # The adapter's warnings (no credentials, a failed call) carry no text; show them.
    logging.basicConfig(level=logging.WARNING, format="log: %(message)s")
    try:
        return asyncio.run(_main(mode, settings if settings is not None else Settings()))
    except (
        CannotRunError,
        HarnessError,
        LoadError,
        GoldenSetError,
        ModelNotAvailableError,
    ) as error:
        print(f"cannot run: {error}", file=sys.stderr)
        return EXIT_CANNOT_RUN
    except DomainError as error:
        # From embedding a question in the retrieval pass, before any model call.
        print(f"cannot run: the retrieval pass failed ({error.code.value})", file=sys.stderr)
        return EXIT_CANNOT_RUN
    except (OSError, SQLAlchemyError) as error:
        print(database_failure(error), file=sys.stderr)
        return EXIT_CANNOT_RUN


if __name__ == "__main__":
    sys.exit(main())
