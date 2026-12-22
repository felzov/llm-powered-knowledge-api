"""Ask: a question answered only from documents the caller may read, or an abstention.

The response is the answer contract (`domain/answers.py`): `answered`, with text and at least
one citation the server verified, or `abstained`, with a reason. The answer's text is escaped
Markdown (ADR 0003, rule 8): `\\`, `[`, `]`, `<`, `>` and `&` carry a backslash, so no link or
image forms when it is rendered; a client that shows it as plain text shows the backslashes.
A provider failure is an error response (502 / 503 / 504), not an abstention.

As for search, the body is read by the route after the caller is authenticated, up to a small
cap. The model is the abstaining fake unless `ANSWER_MODEL=anthropic` (`main.py`).
"""

from typing import Final

from fastapi import APIRouter, Request, status

from knowledge_api.api.body import read_capped
from knowledge_api.api.dependencies import AppAsk, AskTopK, CurrentPrincipal
from knowledge_api.api.errors import ERROR_RESPONSE
from knowledge_api.domain.answers import Abstained, Answer, Answered
from knowledge_api.domain.ask import BODY_MAX_BYTES, AskRequest, parse_ask_request

router = APIRouter()

# The route takes no declared body, so the request is described by hand for `/docs`.
_ASK_OPENAPI: Final[dict[str, object]] = {
    "requestBody": {
        "required": True,
        "content": {"application/json": {"schema": AskRequest.model_json_schema()}},
    }
}


@router.post(
    "/ask",
    summary="Answer a question from readable documents, with verified citations",
    response_model=Answer,
    responses={
        code: ERROR_RESPONSE
        for code in (
            status.HTTP_401_UNAUTHORIZED,
            status.HTTP_413_CONTENT_TOO_LARGE,
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            status.HTTP_502_BAD_GATEWAY,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            status.HTTP_504_GATEWAY_TIMEOUT,
        )
    },
    openapi_extra=_ASK_OPENAPI,
)
async def ask(
    request: Request, principal: CurrentPrincipal, asker: AppAsk, default_k: AskTopK
) -> Answered | Abstained:
    body = await read_capped(
        request.stream(), declared_length=request.headers.get("content-length"), cap=BODY_MAX_BYTES
    )
    parsed = parse_ask_request(body)
    k = default_k if parsed.k is None else parsed.k
    return await asker.ask(principal, parsed.question, k)
