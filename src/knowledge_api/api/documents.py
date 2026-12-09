"""`POST /documents`: upload one document as a raw body.

The title and the groups travel in headers, not in the query string: URLs end up in access logs
and browser history, headers do not. The route reads the request itself instead of declaring
parameters, so nothing here goes through the framework's validation, and every refusal is one of
the fixed error codes.
"""

from typing import Final
from uuid import UUID

from fastapi import APIRouter, Request, status
from pydantic import BaseModel

from knowledge_api.api.dependencies import AppDocuments, CurrentPrincipal
from knowledge_api.api.errors import ERROR_RESPONSE
from knowledge_api.domain.documents import new_document, parse_upload_headers
from knowledge_api.domain.errors import DomainError, ErrorCode

router = APIRouter()

_TEXT: Final = {"schema": {"type": "string"}}
# The route takes no declared parameters, so the request is described by hand for `/docs`.
_UPLOAD_OPENAPI: Final[dict[str, object]] = {
    "requestBody": {
        "required": True,
        "description": "The document text, UTF-8, stored exactly as sent.",
        "content": {"text/markdown": _TEXT, "text/plain": _TEXT},
    },
    "parameters": [
        {
            "name": "Document-Title",
            "in": "header",
            "required": True,
            "description": "1 to 200 printable ASCII characters.",
            "schema": {"type": "string", "minLength": 1, "maxLength": 200},
        },
        {
            "name": "Document-Groups",
            "in": "header",
            "required": True,
            "description": "Comma-separated slugs of the caller's own groups that may read it.",
            "schema": {"type": "string"},
        },
    ],
}


def _single_header(request: Request, name: str) -> str | None:
    """The header's value, or None if absent. Sent more than once, the request is refused.

    Taking the first line and dropping the rest would store a document readable by fewer
    groups than the caller asked for, without telling them.
    """
    values = request.headers.getlist(name)
    if len(values) > 1:
        raise DomainError(ErrorCode.INVALID_REQUEST)
    return values[0] if values else None


class DocumentCreated(BaseModel):
    id: UUID
    checksum_sha256: str
    byte_size: int


@router.post(
    "/documents",
    status_code=status.HTTP_201_CREATED,
    summary="Upload a Markdown or plain-text document",
    responses={
        code: ERROR_RESPONSE
        for code in (
            status.HTTP_401_UNAUTHORIZED,
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    },
    openapi_extra=_UPLOAD_OPENAPI,
)
async def upload_document(
    request: Request, principal: CurrentPrincipal, documents: AppDocuments
) -> DocumentCreated:
    headers = parse_upload_headers(
        content_type=_single_header(request, "content-type"),
        title=_single_header(request, "document-title"),
        groups=_single_header(request, "document-groups"),
    )
    # Read only after the caller is authenticated and the headers are accepted.
    document = new_document(headers, await request.body())
    document_id = await documents.create(principal, document)
    return DocumentCreated(
        id=document_id, checksum_sha256=document.checksum_sha256, byte_size=document.byte_size
    )
