"""Download the local embedding model once: `make model`.

Into `MODEL_CACHE_DIR` (default `.model-cache/`), where the app loads it from when
`EMBEDDER=local`. About 134 MB from Hugging Face (`Qdrant/bge-small-en-v1.5-onnx-Q`, an ONNX
conversion of `BAAI/bge-small-en-v1.5`). A model already there is kept; running it again
downloads nothing. Then loads the model as the app does, to show that the app will find it.

A failure prints one line with its cause and exits 1; the causes hold paths and the model name
only.
"""

import sys

from knowledge_api.config import Settings
from knowledge_api.providers.local_embedder import (
    MODEL_NAME,
    ModelNotAvailableError,
    download_model,
    load_local_embedder,
)

EXIT_OK = 0
EXIT_FAILED = 1


def main(settings: Settings | None = None) -> int:
    resolved = settings if settings is not None else Settings()
    cache_dir = resolved.model_cache_dir
    try:
        download_model(cache_dir)
    except Exception as error:
        # fastembed's ValueError once every source failed (after its own retries); or, with a
        # damaged copy already there, which the download keeps, the error of loading it.
        print(
            f"download_model: could not download {MODEL_NAME} into {cache_dir} ({error}); "
            f"check the network, or delete {cache_dir} if it holds a damaged copy, "
            "and run it again",
            file=sys.stderr,
        )
        return EXIT_FAILED
    try:
        embedder = load_local_embedder(cache_dir, timeout_s=resolved.embed_timeout_s)
    except ModelNotAvailableError as error:
        # The files are there but do not load: downloading again does not replace them.
        cause = error.__cause__ or error
        print(
            f"download_model: {MODEL_NAME} is in {cache_dir} but does not load ({cause}); "
            f"delete {cache_dir} and run it again",
            file=sys.stderr,
        )
        return EXIT_FAILED
    embedder.close()
    print(f"{MODEL_NAME} is in {cache_dir}; start the app with EMBEDDER=local")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
