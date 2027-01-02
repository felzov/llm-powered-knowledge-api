"""Documents: upload one as a raw body, list, read, update and delete them.

Reading returns what is known about a document, never its text. A document the caller may not
read answers exactly like one that does not exist: 404 with the fixed body, for a read, an update
and a delete. The id in the path is taken as text and checked here, so an id that is no id at all
gets that same 404 and not a validation error.

Upload: the title and the groups travel in headers, not in the query string: URLs end up in
access logs and browser history, headers do not. The upload route reads the request itself
instead of declaring parameters, so nothing of an upload goes through the framework's
validation, and every refusal is one of the fixed error codes. The body is read last and only
up to the size cap.

201 means this upload stored the document. 200 means a document with the same bytes was
already readable by every group the request names: that one is returned, and nothing was
stored or changed.

Update (`PUT`): the same raw body, `Content-Type`, `Document-Title`, size cap and refusals as an
upload; it replaces the text and the title and returns the new version. Who may read the
document does not change, so a `Document-Groups` header is refused rather than ignored: a caller
must not believe they changed the sharing. Every update is a new version, also with the same
bytes, and the old version's chunk ids stop resolving.
"""

from datetime import datetime
from typing import Final
from uuid import UUID

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel

from knowledge_api.api.body import read_capped
from knowledge_api.api.dependencies import AppDocuments, CurrentPrincipal, MaxDocumentBytes
from knowledge_api.api.errors import ERROR_RESPONSE
from knowledge_api.domain.documents import (
    LIST_LIMIT_DEFAULT,
    LIST_LIMIT_MAX,
    DocumentSummary,
    document_replacement,
    new_document,
    parse_document_id,
    parse_list_limit,
    parse_replacement_headers,
    parse_upload_headers,
)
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

_UPDATE_OPENAPI: Final[dict[str, object]] = {
    "requestBody": {
        "required": True,
        "description": "The new text, UTF-8, stored exactly as sent. Size-capped.",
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


class DocumentUpdated(BaseModel):
    id: UUID
    version: int
    checksum_sha256: str
    byte_size: int


class DocumentOut(BaseModel):
    """A document as its readers see it: no text, and only the reader's own groups."""

    id: UUID
    title: str
    media_type: str
    checksum_sha256: str
    byte_size: int
    version: int
    groups: list[str]
    created_at: datetime

    @classmethod
    def of(cls, document: DocumentSummary) -> "DocumentOut":
        return cls(
            id=document.id,
            title=document.title,
            media_type=document.media_type,
            checksum_sha256=document.checksum_sha256,
            byte_size=document.byte_size,
            version=document.version,
            groups=list(document.group_slugs),
            created_at=document.created_at,
        )


class DocumentList(BaseModel):
    documents: list[DocumentOut]


def _document_id(value: str) -> UUID:
    document_id = parse_document_id(value)
    if document_id is None:
        # Not an id, so no document has it: the answer a missing document gets.
        raise DomainError(ErrorCode.NOT_FOUND)
    return document_id


_LIST_OPENAPI: Final[dict[str, object]] = {
    "parameters": [
        {
            "name": "limit",
            "in": "query",
            "required": False,
            "description": "How many documents to return, newest first. Plain digits.",
            "schema": {
                "type": "integer",
                "minimum": 1,
                "maximum": LIST_LIMIT_MAX,
                "default": LIST_LIMIT_DEFAULT,
            },
        }
    ]
}
_READ_ERRORS: Final[dict[int | str, dict[str, object]]] = {
    status.HTTP_401_UNAUTHORIZED: ERROR_RESPONSE,
    status.HTTP_404_NOT_FOUND: ERROR_RESPONSE,
}


@router.get(
    "/documents",
    summary="List the newest documents the caller may read",
    responses={
        status.HTTP_401_UNAUTHORIZED: ERROR_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: ERROR_RESPONSE,
    },
    openapi_extra=_LIST_OPENAPI,
)
async def list_documents(
    request: Request, principal: CurrentPrincipal, documents: AppDocuments
) -> DocumentList:
    # Read here, not declared as a parameter: the framework would accept `5.0` and `+5`, and
    # of a `limit` given twice silently use the last.
    limit = parse_list_limit(request.query_params.getlist("limit"))
    found = await documents.list_readable(principal, limit)
    return DocumentList(documents=[DocumentOut.of(document) for document in found])


@router.get(
    "/documents/{document_id}",
    summary="What is known about one document, without its text",
    responses=_READ_ERRORS,
)
async def get_document(
    document_id: str, principal: CurrentPrincipal, documents: AppDocuments
) -> DocumentOut:
    return DocumentOut.of(await documents.get(principal, _document_id(document_id)))


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document the caller may read",
    responses=_READ_ERRORS,
)
async def delete_document(
    document_id: str, principal: CurrentPrincipal, documents: AppDocuments
) -> Response:
    await documents.delete(principal, _document_id(document_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.put(
    "/documents/{document_id}",
    summary="Replace a document's text and title with a new version",
    responses={
        **{
            code: ERROR_RESPONSE
            for code in (
                status.HTTP_401_UNAUTHORIZED,
                status.HTTP_404_NOT_FOUND,
                status.HTTP_413_CONTENT_TOO_LARGE,
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                # The embedder is unavailable or did not answer in time.
                status.HTTP_503_SERVICE_UNAVAILABLE,
                status.HTTP_504_GATEWAY_TIMEOUT,
            )
        },
    },
    openapi_extra=_UPDATE_OPENAPI,
)
async def update_document(
    document_id: str,
    request: Request,
    principal: CurrentPrincipal,
    documents: AppDocuments,
    max_document_bytes: MaxDocumentBytes,
) -> DocumentUpdated:
    target = _document_id(document_id)
    if request.headers.getlist("document-groups"):
        # An update never changes the groups (ADR 0002); ignoring the header would let a caller
        # think it had.
        raise DomainError(ErrorCode.INVALID_REQUEST)
    headers = parse_replacement_headers(
        content_type=_single_header(request, "content-type"),
        title=_single_header(request, "document-title"),
    )
    # Read only after the caller is authenticated and the headers are accepted.
    body = await read_capped(
        request.stream(),
        declared_length=_single_header(request, "content-length"),
        cap=max_document_bytes,
    )
    updated = await documents.update(principal, target, document_replacement(headers, body))
    return DocumentUpdated(
        id=updated.id,
        version=updated.version,
        checksum_sha256=updated.checksum_sha256,
        byte_size=updated.byte_size,
    )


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
