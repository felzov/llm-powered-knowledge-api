"""Search: which parts of which readable documents are nearest to a query.

The answer points into documents (id, version, heading path, character range) and gives a score;
it never carries their text. The body is read by the route itself, after the caller is
authenticated and only up to a small cap: a request without a valid key is answered 401 before
any of its body is read or parsed.

With the fake embedder (`make run` until a real one is configured) the scores and the order mean
nothing: the fake's vectors do not reflect what a text says.
"""

from typing import Final
from uuid import UUID

from fastapi import APIRouter, Request, status
from pydantic import BaseModel

from knowledge_api.api.body import read_capped
from knowledge_api.api.dependencies import AppSearch, CurrentPrincipal
from knowledge_api.api.errors import ERROR_RESPONSE
from knowledge_api.domain.retrieval import RetrievedChunk
from knowledge_api.domain.search import BODY_MAX_BYTES, SearchRequest, parse_search_request

router = APIRouter()

# The route takes no declared body, so the request is described by hand for `/docs`.
_SEARCH_OPENAPI: Final[dict[str, object]] = {
    "requestBody": {
        "required": True,
        "content": {"application/json": {"schema": SearchRequest.model_json_schema()}},
    }
}


class SearchResult(BaseModel):
    """Where a matching chunk is, and how close it is: 1 for the same direction as the query."""

    document_id: UUID
    document_version: int
    title: str
    heading_path: list[str]
    char_start: int
    char_end: int
    score: float

    @classmethod
    def of(cls, chunk: RetrievedChunk) -> "SearchResult":
        return cls(
            document_id=chunk.document_id,
            document_version=chunk.document_version,
            title=chunk.title,
            heading_path=list(chunk.heading_path),
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            score=chunk.score,
        )


class SearchResults(BaseModel):
    results: list[SearchResult]


@router.post(
    "/search",
    summary="Find the parts of readable documents nearest to a query",
    responses={
        code: ERROR_RESPONSE
        for code in (
            status.HTTP_401_UNAUTHORIZED,
            status.HTTP_413_CONTENT_TOO_LARGE,
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            status.HTTP_504_GATEWAY_TIMEOUT,
        )
    },
    openapi_extra=_SEARCH_OPENAPI,
)
async def search(
    request: Request, principal: CurrentPrincipal, searcher: AppSearch
) -> SearchResults:
    body = await read_capped(
        request.stream(), declared_length=request.headers.get("content-length"), cap=BODY_MAX_BYTES
    )
    parsed = parse_search_request(body)
    found = await searcher.search(principal, parsed.query, parsed.k)
    return SearchResults(results=[SearchResult.of(chunk) for chunk in found])
