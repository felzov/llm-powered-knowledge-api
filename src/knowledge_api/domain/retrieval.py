"""What a search of the documents finds."""

from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class RetrievedPassage:
    """A retrieved chunk with its text, for building a prompt. Only `/ask` reads text this way.

    The text is document text: it is left out of `repr`, so a log line or a traceback that shows
    a passage does not show what the document says.
    """

    chunk: RetrievedChunk
    text: str = field(repr=False)
