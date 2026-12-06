import pytest

from knowledge_api.domain.citations import (
    MAX_QUOTE_CHARS,
    CitedQuote,
    Rejection,
    check_quote,
    normalise,
    verify_quotes,
)

CHUNK_A = "Exponential backoff with full jitter.\nAfter attempt n fails, the job waits."
CHUNK_B = "Only the handler's own failures are retried."
SENT = {"c1": CHUNK_A, "c2": CHUNK_B}


def check(chunk_id: str, quote: str) -> Rejection | None:
    return check_quote(CitedQuote(chunk_id=chunk_id, quote=quote), SENT)


# --- accepted ---


def test_exact_substring_is_verified() -> None:
    assert check("c1", "full jitter") is None


def test_whole_chunk_is_verified() -> None:
    assert check("c2", CHUNK_B) is None


@pytest.mark.parametrize(
    "quote",
    [
        "full jitter. After attempt",  # newline in the chunk, space in the quote
        "full   jitter.\n\nAfter attempt",  # extra whitespace in the quote
        "  full jitter  ",  # surrounding whitespace
        "full\u00a0jitter",  # no-break space
    ],
    ids=["newline-vs-space", "extra-whitespace", "padded", "nbsp"],
)
def test_whitespace_differences_are_normalised(quote: str) -> None:
    assert check("c1", quote) is None


@pytest.mark.parametrize(
    ("chunk", "quote"),
    [
        ("Le caf\u00e9 est ouvert.", "cafe\u0301 est"),  # composed chunk, decomposed quote
        ("Le cafe\u0301 est ouvert.", "caf\u00e9 est"),  # decomposed chunk, composed quote
    ],
    ids=["composed-chunk", "decomposed-chunk"],
)
def test_composed_and_decomposed_accents_match(chunk: str, quote: str) -> None:
    assert check_quote(CitedQuote(chunk_id="c", quote=quote), {"c": chunk}) is None


def test_quote_of_exactly_the_maximum_length_is_verified() -> None:
    text = "x" * MAX_QUOTE_CHARS

    assert check_quote(CitedQuote(chunk_id="c", quote=text), {"c": text}) is None


# --- rejected ---


@pytest.mark.parametrize(
    ("chunk_id", "quote", "reason"),
    [
        ("c1", "", Rejection.EMPTY_QUOTE),
        # Quote checks run before the id lookup, so the counted reason is about the quote.
        ("c9", "", Rejection.EMPTY_QUOTE),
        ("c1", " \n\t ", Rejection.EMPTY_QUOTE),
        ("c9", "full jitter", Rejection.UNKNOWN_CHUNK),
        ("", "full jitter", Rejection.UNKNOWN_CHUNK),
        # A quote that is real, but from the other chunk than the one cited.
        ("c2", "full jitter", Rejection.NOT_IN_CHUNK),
        # Paraphrase: same meaning, different words.
        ("c1", "exponential back-off with jitter", Rejection.NOT_IN_CHUNK),
        # Case is not normalised.
        ("c1", "exponential backoff", Rejection.NOT_IN_CHUNK),
        # The whole chunk plus words the model added: the chunk is in the quote, not the reverse.
        ("c2", "Only the handler's own failures are retried. Always.", Rejection.NOT_IN_CHUNK),
        # Runs from the end of c1 into c2: in neither chunk.
        ("c1", "the job waits. Only the handler's", Rejection.NOT_IN_CHUNK),
        ("c2", "the job waits. Only the handler's", Rejection.NOT_IN_CHUNK),
    ],
    ids=[
        "empty",
        "empty-quote-unknown-id",
        "whitespace-only",
        "unknown-id",
        "empty-id",
        "quote-from-other-chunk",
        "paraphrase",
        "different-case",
        "chunk-plus-added-words",
        "spans-two-chunks-cited-first",
        "spans-two-chunks-cited-second",
    ],
)
def test_bad_citation_is_rejected(chunk_id: str, quote: str, reason: Rejection) -> None:
    assert check(chunk_id, quote) is reason


def test_quote_over_the_maximum_is_rejected_even_if_present() -> None:
    text = "x" * (MAX_QUOTE_CHARS + 1)

    assert (
        check_quote(CitedQuote(chunk_id="c", quote=text), {"c": text}) is Rejection.QUOTE_TOO_LONG
    )


def test_length_is_measured_after_normalisation() -> None:
    # MAX_QUOTE_CHARS characters plus padding the normaliser removes: still allowed.
    text = "x" * MAX_QUOTE_CHARS

    assert check_quote(CitedQuote(chunk_id="c", quote=f"  {text}\n"), {"c": text}) is None


def test_id_must_match_exactly() -> None:
    # The id check is a lookup, not a fuzzy match: no trimming or case folding of ids.
    assert check(" c1", "full jitter") is Rejection.UNKNOWN_CHUNK
    assert check("C1", "full jitter") is Rejection.UNKNOWN_CHUNK


def test_nothing_sent_means_nothing_verifies() -> None:
    assert (
        check_quote(CitedQuote(chunk_id="c1", quote="full jitter"), {}) is Rejection.UNKNOWN_CHUNK
    )


# --- a whole reply ---


def test_verify_keeps_verified_in_order_and_counts_rejections() -> None:
    good_1 = CitedQuote(chunk_id="c2", quote="own failures")
    good_2 = CitedQuote(chunk_id="c1", quote="full jitter")
    cited = [
        good_1,
        CitedQuote(chunk_id="c9", quote="full jitter"),
        good_2,
        CitedQuote(chunk_id="c1", quote="made up"),
    ]

    result = verify_quotes(cited, SENT)

    assert result.verified == (good_1, good_2)
    assert result.rejected == (Rejection.UNKNOWN_CHUNK, Rejection.NOT_IN_CHUNK)


def test_verified_quote_is_returned_normalised() -> None:
    # The returned text is what was found in the chunk, not the model's spacing.
    result = verify_quotes([CitedQuote(chunk_id="c1", quote="  full\njitter ")], SENT)

    assert result.verified == (CitedQuote(chunk_id="c1", quote="full jitter"),)


def test_verify_with_no_citations_verifies_nothing() -> None:
    result = verify_quotes([], SENT)

    assert result.verified == ()
    assert result.rejected == ()


def test_normalise() -> None:
    assert normalise(" a\n\tb  c ") == "a b c"
    assert normalise("cafe\u0301") == "caf\u00e9"
