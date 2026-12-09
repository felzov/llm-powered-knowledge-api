"""Upload validation: which headers and bodies become a document, and how the rest is refused."""

import hashlib

import pytest

from knowledge_api.domain.documents import (
    TITLE_MAX_CHARS,
    NewDocument,
    UploadHeaders,
    new_document,
    parse_upload_headers,
)
from knowledge_api.domain.errors import DomainError, ErrorCode

# Stands in for document text and a title: must never come back in an error.
CANARY = "CANARY-text-7d21"
HEADERS = UploadHeaders(title="Runbook", media_type="text/markdown", group_slugs=frozenset({"all"}))


def headers(
    content_type: str | None = "text/markdown",
    title: str | None = "Runbook",
    groups: str | None = "all",
) -> UploadHeaders:
    return parse_upload_headers(content_type=content_type, title=title, groups=groups)


def refusal(error: pytest.ExceptionInfo[DomainError]) -> ErrorCode:
    # A refusal carries its code and nothing of what was sent.
    assert CANARY not in str(error.value)
    assert error.value.args == (error.value.code.value,)
    return error.value.code


def test_valid_headers_are_accepted_and_trimmed() -> None:
    assert headers(" text/markdown ", " \t Runbook \t ", " staff , all ") == UploadHeaders(
        title="Runbook", media_type="text/markdown", group_slugs=frozenset({"staff", "all"})
    )


@pytest.mark.parametrize(
    ("content_type", "media_type"),
    [
        ("text/markdown", "text/markdown"),
        ("text/plain", "text/plain"),
        ("Text/Markdown", "text/markdown"),
        ("text/plain; charset=utf-8", "text/plain"),
        ("text/markdown;charset=UTF-8", "text/markdown"),
        ('text/markdown; charset="utf-8"', "text/markdown"),
        ("text/markdown; variant=GFM", "text/markdown"),
    ],
)
def test_markdown_and_plain_text_in_utf8_are_the_allowed_content_types(
    content_type: str, media_type: str
) -> None:
    assert headers(content_type=content_type).media_type == media_type


@pytest.mark.parametrize(
    "content_type",
    [
        None,
        "",
        "application/pdf",
        "application/json",
        "text/html",
        "text/markdownx",
        "text",
        "text/plain; charset=iso-8859-1",
        "text/markdown; charset=utf-16",
        "text/markdown; charset=",
        f"text/{CANARY}",
    ],
)
def test_any_other_content_type_is_unsupported(content_type: str | None) -> None:
    with pytest.raises(DomainError) as caught:
        headers(content_type=content_type)

    assert refusal(caught) is ErrorCode.UNSUPPORTED_MEDIA_TYPE


@pytest.mark.parametrize("title", [None, "", "   ", "\t"])
def test_a_missing_or_blank_title_is_refused(title: str | None) -> None:
    with pytest.raises(DomainError) as caught:
        headers(title=title)

    assert refusal(caught) is ErrorCode.MISSING_TITLE


def test_a_title_may_be_up_to_the_limit_of_printable_ascii() -> None:
    longest = "~" * TITLE_MAX_CHARS

    assert headers(title=longest).title == longest
    assert headers(title="Q3 plan: v2 (draft) ~ 50%").title == "Q3 plan: v2 (draft) ~ 50%"


@pytest.mark.parametrize(
    "title",
    [
        "x" * (TITLE_MAX_CHARS + 1),
        f"caf\u00e9 {CANARY}",
        f"tab\there {CANARY}",
        f"line\nbreak {CANARY}",
        f"\x7f {CANARY}",
        f"\u65e5\u672c {CANARY}",
        f"\xa0{CANARY}",
        f"{CANARY}\x1f",
        f"\n{CANARY}\r\n",
    ],
    ids=[
        "too long",
        "latin-1",
        "tab",
        "newline",
        "delete",
        "non-latin",
        "leading non-breaking space",
        "trailing control character",
        "surrounding line breaks",
    ],
)
def test_a_title_that_is_too_long_or_not_printable_ascii_is_invalid(title: str) -> None:
    with pytest.raises(DomainError) as caught:
        headers(title=title)

    assert refusal(caught) is ErrorCode.INVALID_REQUEST


@pytest.mark.parametrize(
    "groups",
    [None, "", " ", ",", "all,", ",all", "all,,staff", "All", "a b", f"all,{CANARY}", "a;b"],
)
def test_a_group_list_that_is_empty_or_malformed_is_an_unknown_group(groups: str | None) -> None:
    with pytest.raises(DomainError) as caught:
        headers(groups=groups)

    assert refusal(caught) is ErrorCode.UNKNOWN_GROUP


def test_a_group_named_twice_counts_once() -> None:
    assert headers(groups="all,staff,all").group_slugs == frozenset({"all", "staff"})


@pytest.mark.parametrize(
    "text",
    [
        "# Runbook\n",
        "line one\r\nline two\r\n",
        "\ufeff# With a byte order mark\n",
        "  leading and trailing spaces  \n\n\n",
        "tabs\tand \u00e9, \u65e5\u672c\u8a9e, \U0001f600\n",
        "e\u0301 stays decomposed",
        "x",
    ],
)
def test_the_content_is_kept_exactly_and_described_by_its_bytes(text: str) -> None:
    body = text.encode("utf-8")

    document = new_document(HEADERS, body)

    assert document == NewDocument(
        title="Runbook",
        media_type="text/markdown",
        group_slugs=frozenset({"all"}),
        content=text,
        checksum_sha256=hashlib.sha256(body).hexdigest(),
        byte_size=len(body),
    )
    assert document.content.encode("utf-8") == body


@pytest.mark.parametrize("body", [b"", b" ", b"\n\n\t  \r\n"])
def test_an_empty_or_blank_body_is_an_empty_document(body: bytes) -> None:
    with pytest.raises(DomainError) as caught:
        new_document(HEADERS, body)

    assert refusal(caught) is ErrorCode.EMPTY_DOCUMENT


@pytest.mark.parametrize(
    "body",
    [
        b"\xff\xfe" + CANARY.encode(),
        CANARY.encode() + b"\xc3",
        CANARY.encode("utf-16"),
        "caf\u00e9".encode("latin-1") + CANARY.encode(),
        CANARY.encode() + b"\x00",
        b"\x00",
        b"\xed\xa0\x80",
    ],
    ids=[
        "invalid start byte",
        "cut-off sequence",
        "utf-16",
        "latin-1",
        "NUL",
        "only NUL",
        "surrogate",
    ],
)
def test_a_body_that_is_not_utf8_text_is_refused(body: bytes) -> None:
    with pytest.raises(DomainError) as caught:
        new_document(HEADERS, body)

    assert refusal(caught) is ErrorCode.INVALID_ENCODING
    # The decoder's own error quotes the bytes; it must not be shown with the refusal.
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None or caught.value.__suppress_context__


def test_the_content_does_not_show_in_repr() -> None:
    assert CANARY not in repr(new_document(HEADERS, CANARY.encode()))
