"""What a search of the documents finds."""

from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk the caller may read, as a reference into its document, with its score.

    `score` is the cosine similarity to the query: 1 for the same direction, 0 for unrelated,
    -1 for opposite. It ranks the chunks of one query; it is not a probability.
    """

    chunk_id: UUID
    document_id: UUID
    document_version: int
    title: str
    heading_path: tuple[str, ...]
    char_start: int
    char_end: int
    score: float
