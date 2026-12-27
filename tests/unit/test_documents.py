"""Upload validation: which headers and bodies become a document, and how the rest is refused."""

import hashlib
from uuid import UUID

import pytest

from knowledge_api.domain.documents import (
    LIST_LIMIT_DEFAULT,
    LIST_LIMIT_MAX,
    TITLE_MAX_CHARS,
    DocumentReplacement,
    NewDocument,
    ReplacementHeaders,
    UploadHeaders,
    document_replacement,
    new_document,
    parse_document_id,
    parse_list_limit,
    parse_replacement_headers,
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


@pytest.mark.parametrize(
    "body", [b"", b" ", b"\n\n\t  \r\n", b"\xef\xbb\xbf", b"\xef\xbb\xbf\r\n \n"]
)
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
    assert CANARY not in repr(document_replacement(REPLACEMENT, CANARY.encode()))


# An update: the same header and body rules as an upload, without groups.
REPLACEMENT = ReplacementHeaders(title="Runbook v2", media_type="text/plain")


def test_an_update_takes_a_title_and_a_content_type_and_no_groups() -> None:
    headers = parse_replacement_headers(
        content_type="text/plain; charset=utf-8", title=" Runbook v2 "
    )

    assert headers == REPLACEMENT


def test_an_update_body_is_kept_exactly_and_described_by_its_bytes() -> None:
    body = "\ufeffline one\r\nline two\n".encode()

    assert document_replacement(REPLACEMENT, body) == DocumentReplacement(
        title="Runbook v2",
        media_type="text/plain",
        content=body.decode(),
        checksum_sha256=hashlib.sha256(body).hexdigest(),
        byte_size=len(body),
    )


@pytest.mark.parametrize(
    ("content_type", "title", "code"),
    [
        ("application/pdf", "Runbook", ErrorCode.UNSUPPORTED_MEDIA_TYPE),
        ("text/markdown; charset=latin-1", "Runbook", ErrorCode.UNSUPPORTED_MEDIA_TYPE),
        ("text/markdown", None, ErrorCode.MISSING_TITLE),
        ("text/markdown", "  ", ErrorCode.MISSING_TITLE),
        ("text/markdown", CANARY + "\u00e9", ErrorCode.INVALID_REQUEST),
        ("text/markdown", "x" * (TITLE_MAX_CHARS + 1), ErrorCode.INVALID_REQUEST),
    ],
)
def test_an_update_with_headers_an_upload_would_refuse_is_refused_alike(
    content_type: str, title: str | None, code: ErrorCode
) -> None:
    with pytest.raises(DomainError) as caught:
        parse_replacement_headers(content_type=content_type, title=title)

    assert refusal(caught) is code


@pytest.mark.parametrize(
    ("body", "code"),
    [
        (b"", ErrorCode.EMPTY_DOCUMENT),
        (b"\xef\xbb\xbf \n", ErrorCode.EMPTY_DOCUMENT),
        (CANARY.encode() + b"\xc3", ErrorCode.INVALID_ENCODING),
        (CANARY.encode() + b"\x00", ErrorCode.INVALID_ENCODING),
    ],
)
def test_an_update_body_an_upload_would_refuse_is_refused_alike(
    body: bytes, code: ErrorCode
) -> None:
    with pytest.raises(DomainError) as caught:
        document_replacement(REPLACEMENT, body)

    assert refusal(caught) is code


DOCUMENT_ID = "3f2b8c1e-5a4d-4e6f-9a7b-0c1d2e3f4a5b"


@pytest.mark.parametrize("value", [DOCUMENT_ID, DOCUMENT_ID.upper()])
def test_a_document_id_is_read_in_its_one_spelling(value: str) -> None:
    assert parse_document_id(value) == UUID(DOCUMENT_ID)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "1",
        "not-an-id",
        DOCUMENT_ID.replace("-", ""),
        "{" + DOCUMENT_ID + "}",
        "urn:uuid:" + DOCUMENT_ID,
        " " + DOCUMENT_ID,
        DOCUMENT_ID + "\n",
        DOCUMENT_ID + "0",
        DOCUMENT_ID[:-1],
        DOCUMENT_ID[:-1] + "g",
        DOCUMENT_ID.replace("-", "_"),
        DOCUMENT_ID[:-1] + "\u0661",
        CANARY,
    ],
)
def test_anything_else_is_not_a_document_id(value: str) -> None:
    # Other spellings `UUID()` accepts would give one document several addresses.
    assert parse_document_id(value) is None


@pytest.mark.parametrize(
    ("values", "limit"),
    [([], LIST_LIMIT_DEFAULT), (["1"], 1), (["7"], 7), (["50"], 50), (["100"], LIST_LIMIT_MAX)],
)
def test_a_list_limit_is_plain_digits_from_one_to_the_maximum(
    values: list[str], limit: int
) -> None:
    assert parse_list_limit(values) == limit
    assert (LIST_LIMIT_DEFAULT, LIST_LIMIT_MAX) == (50, 100)


@pytest.mark.parametrize(
    "values",
    [
        ["0"],
        ["101"],
        ["1000"],
        ["-1"],
        ["+5"],
        ["05"],
        ["5.0"],
        ["1_0"],
        ["1e1"],
        [" 5"],
        ["5 "],
        ["5\n"],
        [""],
        ["abc"],
        ["\u0665"],
        ["\uff15"],
        ["9" * 5000],
        ["5", "5"],
        ["abc", "5"],
        ["5", "200"],
        [CANARY],
    ],
)
def test_any_other_list_limit_is_an_invalid_request(values: list[str]) -> None:
    with pytest.raises(DomainError) as caught:
        parse_list_limit(values)

    assert refusal(caught) is ErrorCode.INVALID_REQUEST
