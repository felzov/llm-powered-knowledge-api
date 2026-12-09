"""`POST /documents`: upload one document as a raw body.

The title and the groups travel in headers, not in the query string: URLs end up in access logs
and browser history, headers do not. The route reads the request itself instead of declaring
parameters, so nothing here goes through the framework's validation, and every refusal is one of
the fixed error codes. The body is read last and only up to the size cap.

201 means this upload stored the document. 200 means a document with the same bytes was
already readable by every group the request names: that one is returned, and nothing was
stored or changed.
"""

from typing import Final
from uuid import UUID

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel

from knowledge_api.api.body import read_capped
from knowledge_api.api.dependencies import AppDocuments, CurrentPrincipal, MaxDocumentBytes
from knowledge_api.api.errors import ERROR_RESPONSE
from knowledge_api.domain.documents import new_document, parse_upload_headers
from knowledge_api.domain.errors import DomainError, ErrorCode

router = APIRouter()

_TEXT: Final = {"schema": {"type": "string"}}
# The route takes no declared parameters, so the request is described by hand for `/docs`.
_UPLOAD_OPENAPI: Final[dict[str, object]] = {
    "requestBody": {
        "required": True,
        "description": "The document text, UTF-8, stored exactly as sent. Size-capped.",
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
        status.HTTP_200_OK: {
            "model": DocumentCreated,
            "description": "Every named group can already read a document with these bytes.",
        },
        **{
            code: ERROR_RESPONSE
            for code in (
                status.HTTP_401_UNAUTHORIZED,
                status.HTTP_413_CONTENT_TOO_LARGE,
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                status.HTTP_422_UNPROCESSABLE_CONTENT,
            )
        },
    },
    openapi_extra=_UPLOAD_OPENAPI,
)
async def upload_document(
    request: Request,
    response: Response,
    principal: CurrentPrincipal,
    documents: AppDocuments,
    max_document_bytes: MaxDocumentBytes,
) -> DocumentCreated:
    headers = parse_upload_headers(
        content_type=_single_header(request, "content-type"),
        title=_single_header(request, "document-title"),
        groups=_single_header(request, "document-groups"),
    )
    # Read only after the caller is authenticated and the headers are accepted.
    body = await read_capped(
        request.stream(),
        declared_length=_single_header(request, "content-length"),
        cap=max_document_bytes,
    )
    document = new_document(headers, body)
    stored = await documents.create(principal, document)
    if not stored.created:
        response.status_code = status.HTTP_200_OK
    return DocumentCreated(
        id=stored.id, checksum_sha256=document.checksum_sha256, byte_size=document.byte_size
    )
