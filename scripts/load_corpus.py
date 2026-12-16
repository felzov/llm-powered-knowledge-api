"""Load the eval corpus into the eval database: `make eval-load` (after `make eval-db`).

Uploads every document of `eval/corpus/manifest.jsonl` through the same service the API uses,
embedded with the local model (`make model`), and provisions a principal for each golden caller
of `eval/golden/v1.jsonl` (rules: `eval/loading.py`, steps: `services/eval_load.py`). Loading
again stores nothing new. A database loaded with other settings (chunk cap, model) or holding
other documents is refused, never changed: drop it and run `make eval-db` again.

Chunk settings come from the environment, as for the API (CHUNK_MAX_CHARS,
MAX_CHUNKS_PER_DOCUMENT); the database is DATABASE_URL's server with `knowledge_api_eval`.

Prints counts, never document text. Exit 0 when the corpus is loaded and checked; 2 when it
cannot be. 1 is left to Python.
"""

import asyncio
import sys
from pathlib import Path
from typing import Final

from sqlalchemy.exc import SQLAlchemyError

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.data.errors import describe_error, sqlstate_of
from knowledge_api.eval.loading import EVAL_DATABASE, LoadError
from knowledge_api.eval.schema import GoldenSetError, load_golden_set
from knowledge_api.providers.local_embedder import ModelNotAvailableError, load_local_embedder
from knowledge_api.services.eval_load import LoadReport, load_eval_corpus, prepare_corpus
from scripts.eval_db import eval_settings

ROOT: Final = Path(__file__).resolve().parents[1]
CORPUS_ROOT: Final = ROOT / "eval" / "corpus"
GOLDEN_SET: Final = ROOT / "eval" / "golden" / "v1.jsonl"
EXIT_OK: Final = 0
EXIT_CANNOT_RUN: Final = 2


async def _load(settings: Settings) -> LoadReport:
    # The cheap checks first: no model is loaded for a corpus or golden set that fails them.
    corpus = prepare_corpus(CORPUS_ROOT, load_golden_set(GOLDEN_SET))
    embedder = load_local_embedder(settings.model_cache_dir, timeout_s=settings.embed_timeout_s)
    try:
        engine = make_engine(eval_settings(settings))
        try:
            return await load_eval_corpus(
                engine,
                embedder,
                corpus,
                chunk_max_chars=settings.chunk_max_chars,
                max_chunks_per_document=settings.max_chunks_per_document,
            )
        finally:
            await engine.dispose()
    finally:
        # Its thread would otherwise keep a Ctrl-C waiting for the batch it is embedding.
        embedder.close()


def database_failure(error: BaseException) -> str:
    line = f"cannot load the corpus: {describe_error(error)}"
    if sqlstate_of(error) == "3D000":
        line += f"; {EVAL_DATABASE} does not exist: run `make eval-db`"
    return line


def main(settings: Settings | None = None) -> int:
    try:
        report = asyncio.run(_load(settings if settings is not None else Settings()))
    except (LoadError, GoldenSetError, ModelNotAvailableError) as error:
        print(f"cannot load the corpus: {error}", file=sys.stderr)
        return EXIT_CANNOT_RUN
    except (OSError, SQLAlchemyError) as error:
        print(database_failure(error), file=sys.stderr)
        return EXIT_CANNOT_RUN
    print(
        f"{EVAL_DATABASE}: {report.stored + report.present} documents "
        f"({report.stored} stored now, {report.present} already there); "
        f"{report.callers} caller principals"
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
