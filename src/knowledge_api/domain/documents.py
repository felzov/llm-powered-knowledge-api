"""What an upload or an update must look like before anything is stored.

An upload is a raw body plus three headers: `Content-Type`, `Document-Title` and
`Document-Groups`. An update is the same without `Document-Groups`: it replaces the text and the
title, never who may read the document. The headers are checked first, so a request that cannot
succeed is refused before its body is read. Every refusal is a `DomainError` with a fixed code:
none of them carries the title, a group name or any of the text.

The content is stored exactly as uploaded: no newline, whitespace or Unicode normalisation. The
checksum and the size describe the bytes as they were sent.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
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
LIST_LIMIT_DEFAULT: Final = 50
LIST_LIMIT_MAX: Final = 100
# No sign, no leading zero, at most three digits: the maximum has three.
_LIST_LIMIT: Final = re.compile(r"[1-9][0-9]{0,2}", re.ASCII)
# The one spelling of a document id: 8-4-4-4-12 hexadecimal digits. `UUID()` alone would also
# take braces, a `urn:uuid:` prefix and a missing hyphen, and so give one document many names.
_DOCUMENT_ID: Final = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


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
class ReplacementHeaders:
    """The checked headers of an update."""

    title: str
    media_type: str


@dataclass(frozen=True)
class DocumentReplacement:
    """A validated update, ready to replace a document's text and title. Its groups stay."""

    title: str
    media_type: str
    content: str = field(repr=False)
    checksum_sha256: str
    byte_size: int


@dataclass(frozen=True)
class UpdatedDocument:
    """The outcome of an update: the document's id and its new version."""

    id: UUID
    version: int
    checksum_sha256: str
    byte_size: int


@dataclass(frozen=True)
class StoredDocument:
    """The outcome of an upload: the document's id, and whether this upload created it."""

    id: UUID
    created: bool


@dataclass(frozen=True)
class DocumentSummary:
    """What a reader is told about a document. Never its text.

    `group_slugs` holds only the groups the reader is in: a document's other groups are not
    the reader's to learn.
    """

    id: UUID
    title: str
    media_type: str
    checksum_sha256: str
    byte_size: int
    version: int
    group_slugs: tuple[str, ...]
    created_at: datetime


def parse_document_id(value: str) -> UUID | None:
    """The id `value` spells, or None if it is not a document id at all."""
    if _DOCUMENT_ID.fullmatch(value.lower()) is None:
        return None
    return UUID(value)


def parse_list_limit(values: Sequence[str]) -> int:
    """How many documents a list may return, from the `limit` values of the query string.

    Not given: the default. Given once as plain decimal digits from 1 to the maximum: that
    number. Anything else is an invalid request, including a `limit` given twice (which one
    counts?) and spellings a lenient parser would take, such as `05`, `+5` or `5.0`.
    """
    if not values:
        return LIST_LIMIT_DEFAULT
    if len(values) > 1 or _LIST_LIMIT.fullmatch(values[0]) is None:
        raise DomainError(ErrorCode.INVALID_REQUEST)
    limit = int(values[0])
    if limit > LIST_LIMIT_MAX:
        raise DomainError(ErrorCode.INVALID_REQUEST)
    return limit


def parse_upload_headers(
    *, content_type: str | None, title: str | None, groups: str | None
) -> UploadHeaders:
    return UploadHeaders(
        media_type=_media_type(content_type),
        title=_title(title),
        group_slugs=_group_slugs(groups),
    )


def new_document(headers: UploadHeaders, body: bytes) -> NewDocument:
    return NewDocument(
        title=headers.title,
        media_type=headers.media_type,
        group_slugs=headers.group_slugs,
        content=_text(body),
        checksum_sha256=hashlib.sha256(body).hexdigest(),
        byte_size=len(body),
    )


def parse_replacement_headers(*, content_type: str | None, title: str | None) -> ReplacementHeaders:
    return ReplacementHeaders(media_type=_media_type(content_type), title=_title(title))


def document_replacement(headers: ReplacementHeaders, body: bytes) -> DocumentReplacement:
    """The same rules for the body as an upload: the stored text is held to one standard."""
    return DocumentReplacement(
        title=headers.title,
        media_type=headers.media_type,
        content=_text(body),
        checksum_sha256=hashlib.sha256(body).hexdigest(),
        byte_size=len(body),
    )


def _text(body: bytes) -> str:
    """The body as text, exactly as sent; refused if it is empty, not UTF-8 or not text."""
    if not body:
        raise DomainError(ErrorCode.EMPTY_DOCUMENT)
    try:
        content = body.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise DomainError(ErrorCode.INVALID_ENCODING) from None
    # Valid UTF-8, but not text: PostgreSQL cannot store a NUL in a text column either.
    if "\x00" in content:
        raise DomainError(ErrorCode.INVALID_ENCODING)
    # A byte order mark is not text: one alone at the start leaves the document empty.
    if not content.removeprefix("\ufeff").strip():
        raise DomainError(ErrorCode.EMPTY_DOCUMENT)
    return content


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
