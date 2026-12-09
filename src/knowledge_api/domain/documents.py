"""What an upload must look like before anything is stored.

An upload is a raw body plus three headers: `Content-Type`, `Document-Title` and
`Document-Groups`. The headers are checked first, so a request that cannot succeed is refused
before its body is read. Every refusal is a `DomainError` with a fixed code: none of them carries
the title, a group name or any of the text.

The content is stored exactly as uploaded: no newline, whitespace or Unicode normalisation. The
checksum and the size describe the bytes as they were sent.
"""

import hashlib
from dataclasses import dataclass, field
from typing import Final
from uuid import UUID

from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.slugs import is_slug

ALLOWED_MEDIA_TYPES: Final = frozenset({"text/markdown", "text/plain"})
TITLE_MAX_CHARS: Final = 200
_CHARSET: Final = "utf-8"
# Printable ASCII: space to tilde.
_FIRST_PRINTABLE: Final = " "
_LAST_PRINTABLE: Final = "~"


@dataclass(frozen=True)
class UploadHeaders:
    """The checked headers of an upload."""

    title: str
    media_type: str
    group_slugs: frozenset[str]


@dataclass(frozen=True)
class NewDocument:
    """A validated upload, ready to be stored."""

    title: str
    media_type: str
    group_slugs: frozenset[str]
    content: str = field(repr=False)
    checksum_sha256: str
    byte_size: int


@dataclass(frozen=True)
class StoredDocument:
    """The outcome of an upload: the document's id, and whether this upload created it."""

    id: UUID
    created: bool


def parse_upload_headers(
    *, content_type: str | None, title: str | None, groups: str | None
) -> UploadHeaders:
    return UploadHeaders(
        media_type=_media_type(content_type),
        title=_title(title),
        group_slugs=_group_slugs(groups),
    )


def new_document(headers: UploadHeaders, body: bytes) -> NewDocument:
    if not body:
        raise DomainError(ErrorCode.EMPTY_DOCUMENT)
    try:
        content = body.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise DomainError(ErrorCode.INVALID_ENCODING) from None
    # Valid UTF-8, but not text: PostgreSQL cannot store a NUL in a text column either.
    if "\x00" in content:
        raise DomainError(ErrorCode.INVALID_ENCODING)
    if not content.strip():
        raise DomainError(ErrorCode.EMPTY_DOCUMENT)
    return NewDocument(
        title=headers.title,
        media_type=headers.media_type,
        group_slugs=headers.group_slugs,
        content=content,
        checksum_sha256=hashlib.sha256(body).hexdigest(),
        byte_size=len(body),
    )


def _media_type(content_type: str | None) -> str:
    """`text/markdown` or `text/plain`, with no charset or `charset=utf-8`."""
    media_type, *parameters = (content_type or "").split(";")
    media_type = media_type.strip().lower()
    if media_type not in ALLOWED_MEDIA_TYPES:
        raise DomainError(ErrorCode.UNSUPPORTED_MEDIA_TYPE)
    for parameter in parameters:
        name, _, value = parameter.partition("=")
        if name.strip().lower() == "charset" and value.strip().strip('"').lower() != _CHARSET:
            raise DomainError(ErrorCode.UNSUPPORTED_MEDIA_TYPE)
    return media_type


def _title(title: str | None) -> str:
    # Only spaces and tabs are trimmed. `str.strip()` would also drop control characters and a
    # non-breaking space, and so accept a title that is not printable ASCII as sent.
    trimmed = (title or "").strip(" \t")
    if not trimmed:
        raise DomainError(ErrorCode.MISSING_TITLE)
    if len(trimmed) > TITLE_MAX_CHARS or not all(
        _FIRST_PRINTABLE <= character <= _LAST_PRINTABLE for character in trimmed
    ):
        raise DomainError(ErrorCode.INVALID_REQUEST)
    return trimmed


def _group_slugs(groups: str | None) -> frozenset[str]:
    """Comma-separated group slugs, at least one.

    No group, an empty entry and a name that cannot be a slug all get the answer an unknown
    group gets: whatever is wrong with the list, the caller learns nothing about which groups
    exist.
    """
    slugs = [slug.strip() for slug in (groups or "").split(",")]
    if not all(is_slug(slug) for slug in slugs):
        raise DomainError(ErrorCode.UNKNOWN_GROUP)
    return frozenset(slugs)
