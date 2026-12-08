import pytest

from knowledge_api.domain.citations import (
    MAX_QUOTE_CHARS,
    MIN_QUOTE_WORD_CHARS,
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
    assert check("c1", "backoff with full jitter") is None


def test_whole_chunk_is_verified() -> None:
    assert check("c2", CHUNK_B) is None


@pytest.mark.parametrize(
    "quote",
    [
        "full jitter. After attempt",  # newline in the chunk, space in the quote
        "full   jitter.\n\nAfter attempt",  # extra whitespace in the quote
        "  backoff with full jitter  ",  # surrounding whitespace
        "backoff with full\u00a0jitter",  # no-break space
    ],
    ids=["newline-vs-space", "extra-whitespace", "padded", "nbsp"],
)
def test_whitespace_differences_are_normalised(quote: str) -> None:
    assert check("c1", quote) is None


@pytest.mark.parametrize(
    ("chunk", "quote"),
    [
        # Composed chunk, decomposed quote; then the reverse.
        ("Le caf\u00e9 est ouvert tous les jours.", "cafe\u0301 est ouvert tous"),
        ("Le cafe\u0301 est ouvert tous les jours.", "caf\u00e9 est ouvert tous"),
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
        ("c9", "backoff with full jitter", Rejection.UNKNOWN_CHUNK),
        ("", "backoff with full jitter", Rejection.UNKNOWN_CHUNK),
        # A quote that is real, but from the other chunk than the one cited.
        ("c2", "backoff with full jitter", Rejection.NOT_IN_CHUNK),
        # Paraphrase: same meaning, different words.
        ("c1", "exponential back-off with jitter", Rejection.NOT_IN_CHUNK),
        # Case is not normalised.
        ("c1", "exponential backoff with", Rejection.NOT_IN_CHUNK),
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
    assert check(" c1", "backoff with full jitter") is Rejection.UNKNOWN_CHUNK
    assert check("C1", "backoff with full jitter") is Rejection.UNKNOWN_CHUNK


def test_nothing_sent_means_nothing_verifies() -> None:
    assert (
        check_quote(CitedQuote(chunk_id="c1", quote="backoff with full jitter"), {})
        is Rejection.UNKNOWN_CHUNK
    )


# --- minimum length and word boundaries ---


# A quote must be long enough to be evidence, and made of whole words: otherwise "e" or a
# fragment from inside a word would verify against almost any chunk.
def _word_chars(text: str) -> int:
    return sum(char.isalnum() for char in text)


def test_quote_of_exactly_the_minimum_is_verified() -> None:
    quote = "jitter every retry"
    assert _word_chars(quote) == MIN_QUOTE_WORD_CHARS
    chunk = f"Use {quote}, as a test."

    assert check_quote(CitedQuote(chunk_id="c", quote=quote), {"c": chunk}) is None


def test_quote_one_below_the_minimum_is_rejected_even_if_present() -> None:
    quote = "full jitter retry"
    assert _word_chars(quote) == MIN_QUOTE_WORD_CHARS - 1

    assert check_quote(CitedQuote(chunk_id="c", quote=quote), {"c": quote}) is (
        Rejection.QUOTE_TOO_SHORT
    )


@pytest.mark.parametrize("quote", ["e", "the", "full jitter"], ids=["letter", "word", "phrase"])
def test_short_real_quotes_are_rejected(quote: str) -> None:
    assert check("c1", quote) is Rejection.QUOTE_TOO_SHORT


@pytest.mark.parametrize(
    "quote",
    [
        "-" * 40,  # a Markdown rule
        "| --- | --- | --- | --- |",  # a table separator
        "1. 2. 3. 4. 5. 6. 7. 8. 9.",  # long, but only 9 digits
        "   full      jitter    \n ",  # padding and spaces do not count
    ],
    ids=["dashes", "table-separator", "few-digits", "padded-short-phrase"],
)
def test_minimum_counts_only_letters_and_digits(quote: str) -> None:
    assert len(quote) >= 20  # long enough if every character counted
    sent = {"c": f"x {quote} x"}

    assert check_quote(CitedQuote(chunk_id="c", quote=quote), sent) is Rejection.QUOTE_TOO_SHORT


def test_short_quote_is_rejected_before_the_id_lookup() -> None:
    assert check("c9", "full jitter") is Rejection.QUOTE_TOO_SHORT


@pytest.mark.parametrize(
    "quote",
    [
        "ponential backoff with full",  # starts inside "Exponential"
        "Exponential backoff with ful",  # ends inside "full"
        "xponential backoff with full jitte",  # both
    ],
    ids=["starts-mid-word", "ends-mid-word", "both-mid-word"],
)
def test_fragment_of_a_word_is_rejected(quote: str) -> None:
    assert check("c1", quote) is Rejection.NOT_IN_CHUNK


@pytest.mark.parametrize(
    "quote",
    [
        ". After attempt n fails, the",  # starts with punctuation after a word
        "backoff with full jitter.",  # ends with punctuation
        "jitter.\nAfter attempt n fails",  # a word boundary at a line break
    ],
    ids=["leading-punctuation", "trailing-punctuation", "across-line-break"],
)
def test_quotes_on_word_boundaries_are_verified(quote: str) -> None:
    assert check("c1", quote) is None


def test_a_later_whole_word_occurrence_counts() -> None:
    # The first "full jitter applies" is inside "superfull"; the second is whole words.
    sent = {"c": "Here superfull jitter applies here, and full jitter applies here too."}
    quote = CitedQuote(chunk_id="c", quote="full jitter applies here")

    assert check_quote(quote, sent) is None


def test_only_a_fragment_occurrence_is_rejected() -> None:
    sent = {"c": "Here superfull jitter applies here and nowhere else."}
    quote = CitedQuote(chunk_id="c", quote="full jitter applies here")

    assert check_quote(quote, sent) is Rejection.NOT_IN_CHUNK


def test_letters_with_accents_are_word_characters() -> None:
    # "é" is a letter: a quote starting right after it starts mid-word.
    sent = {"c": "Le caf\u00e9ine est partout dans ce document."}
    quote = CitedQuote(chunk_id="c", quote="ine est partout dans ce")

    assert check_quote(quote, sent) is Rejection.NOT_IN_CHUNK


def test_digits_are_word_characters() -> None:
    # "0 seconds" cut from "30 seconds" changes the number: a digit run is one word.
    sent = {"c": "Wait 30 seconds before the retry."}
    quote = CitedQuote(chunk_id="c", quote="0 seconds before the retry")

    assert check_quote(quote, sent) is Rejection.NOT_IN_CHUNK


def test_underscore_is_a_word_character() -> None:
    # Identifiers such as `max_retries` are one word, as in a regex `\w`.
    sent = {"c": "Set max_retries to zero for every adapter."}
    quote = CitedQuote(chunk_id="c", quote="retries to zero for every")

    assert check_quote(quote, sent) is Rejection.NOT_IN_CHUNK


def test_overlapping_occurrences_are_tried() -> None:
    # The first match starts inside "bana"; the next whole-word one overlaps it.
    sent = {"c": "bana na na na na na na na na na."}
    quote = CitedQuote(chunk_id="c", quote="na na na na na na na na na")

    assert check_quote(quote, sent) is None


def test_quote_at_both_edges_of_the_chunk_is_verified() -> None:
    # Starts at index 0 and ends at the last character: no neighbour on either side.
    text = "twenty chars exactly"

    assert check_quote(CitedQuote(chunk_id="c", quote=text), {"c": text}) is None


@pytest.mark.parametrize(
    ("chunk", "quote"),
    [
        # "can" cut from "can't" flips the meaning; so does "t retry" cut after "can'".
        ("Every worker in the pool can't retry jobs.", "Every worker in the pool can"),
        ("Every worker in the pool can\u2019t retry jobs.", "Every worker in the pool can"),
        ("The pool can't retry jobs from the queue.", "t retry jobs from the queue"),
        # A cut at the decimal point changes the number.
        ("Wait 1.5 seconds before each retry.", "5 seconds before each retry"),
        ("Retry jobs after waiting 1.5 seconds.", "Retry jobs after waiting 1"),
        # "blocking" cut from "non-blocking" flips the meaning.
        ("Only non-blocking calls are allowed here.", "blocking calls are allowed here"),
        ("Every call here must be non-blocking.", "Every call here must be non"),
        # Keeping the joiner in the quote does not help.
        ("Every call here must be non-blocking.", "Every call here must be non-"),
        ("Retry jobs after waiting 1.5 seconds.", "Retry jobs after waiting 1."),
    ],
    ids=[
        "apostrophe-end",
        "curly-apostrophe-end",
        "apostrophe-start",
        "decimal-start",
        "decimal-end",
        "hyphen-start",
        "hyphen-end",
        "hyphen-kept-in-quote",
        "decimal-point-kept-in-quote",
    ],
)
def test_cut_inside_a_joined_word_is_rejected(chunk: str, quote: str) -> None:
    assert chunk.find(quote) != -1  # the text is there: only the boundary rejects it
    assert _word_chars(quote) >= MIN_QUOTE_WORD_CHARS

    assert check_quote(CitedQuote(chunk_id="c", quote=quote), {"c": chunk}) is (
        Rejection.NOT_IN_CHUNK
    )


@pytest.mark.parametrize(
    ("chunk", "quote"),
    [
        ("Only non-blocking calls are allowed here.", "Only non-blocking calls are allowed"),
        ("Every worker can't retry jobs, by design.", "worker can't retry jobs"),
        ("Wait 1.5 seconds before each retry.", "Wait 1.5 seconds before"),
        # A "." or "-" with a space on one side is not a joiner.
        ("Retries are capped. Jobs then fail.", "Retries are capped."),
        ("Retries are capped. Every job then fails.", ". Every job then fails."),
        ("Retries are capped - jobs then fail.", "capped - jobs then fail"),
        # Doubled hyphens are not a joiner either.
        ("Retries are capped--every job then fails.", "every job then fails"),
    ],
    ids=[
        "hyphenated",
        "apostrophe",
        "decimal",
        "ends-at-full-stop",
        "starts-at-full-stop",
        "spaced-dash",
        "double-hyphen",
    ],
)
def test_whole_joined_words_are_verified(chunk: str, quote: str) -> None:
    assert check_quote(CitedQuote(chunk_id="c", quote=quote), {"c": chunk}) is None


def test_joiner_at_the_start_of_the_chunk_does_not_wrap_round() -> None:
    # A leading "'" has no left neighbour; the check must not read text[-1] (the final "x").
    chunk = "'twas a retry policy for all workers x"
    quote = CitedQuote(chunk_id="c", quote="twas a retry policy for all workers x")

    assert check_quote(quote, {"c": chunk}) is None


# --- a whole reply ---


def test_verify_keeps_verified_in_order_and_counts_rejections() -> None:
    good_1 = CitedQuote(chunk_id="c2", quote="handler's own failures")
    good_2 = CitedQuote(chunk_id="c1", quote="backoff with full jitter")
    cited = [
        good_1,
        CitedQuote(chunk_id="c9", quote="backoff with full jitter"),
        good_2,
        CitedQuote(chunk_id="c1", quote="a sentence the model made up"),
    ]

    result = verify_quotes(cited, SENT)

    assert result.verified == (good_1, good_2)
    assert result.rejected == (Rejection.UNKNOWN_CHUNK, Rejection.NOT_IN_CHUNK)


def test_verified_quote_is_returned_normalised() -> None:
    # The returned text is what was found in the chunk, not the model's spacing.
    result = verify_quotes([CitedQuote(chunk_id="c1", quote="  backoff with full\njitter ")], SENT)

    assert result.verified == (CitedQuote(chunk_id="c1", quote="backoff with full jitter"),)


def test_verify_with_no_citations_verifies_nothing() -> None:
    result = verify_quotes([], SENT)

    assert result.verified == ()
    assert result.rejected == ()


def test_normalise() -> None:
    assert normalise(" a\n\tb  c ") == "a b c"
    assert normalise("cafe\u0301") == "caf\u00e9"
