"""Reading a body up to a cap: what is accepted, what is refused, and how much is read."""

import asyncio
from collections.abc import AsyncIterator

import pytest

from knowledge_api.api.body import read_capped
from knowledge_api.domain.errors import DomainError, ErrorCode

CAP = 10


class Source:
    """A body in chunks that counts how many of its bytes were taken."""

    def __init__(self, *chunks: bytes) -> None:
        self._chunks = chunks
        self.taken = 0

    async def chunks(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            self.taken += len(chunk)
            yield chunk


def read(source: Source, declared_length: str | None = None, cap: int = CAP) -> bytes:
    return asyncio.run(read_capped(source.chunks(), declared_length=declared_length, cap=cap))


def refused(source: Source, declared_length: str | None = None) -> None:
    with pytest.raises(DomainError) as caught:
        read(source, declared_length)
    assert caught.value.code is ErrorCode.PAYLOAD_TOO_LARGE


@pytest.mark.parametrize(
    "chunks",
    [(), (b"",), (b"abc",), (b"abc", b"", b"defg"), (b"0123456789",), (b"01234", b"56789")],
    ids=["no chunk", "empty chunk", "one chunk", "several", "exactly the cap", "cap in two"],
)
def test_a_body_within_the_cap_is_returned_whole(chunks: tuple[bytes, ...]) -> None:
    assert read(Source(*chunks)) == b"".join(chunks)


def test_one_byte_over_the_cap_is_refused() -> None:
    refused(Source(b"0123456789", b"x"))
    refused(Source(b"0123456789x"))


def test_reading_stops_with_the_chunk_that_crosses_the_cap() -> None:
    source = Source(*[b"abcd"] * 1000)

    refused(source)

    # Three chunks of four bytes cross a cap of ten. The other 997 are never asked for.
    assert source.taken == 12


@pytest.mark.parametrize("declared", ["11", " 11 ", "4000", "0" * 40 + "11", "9" * 30, "9" * 5000])
def test_a_declared_length_over_the_cap_is_refused_before_anything_is_read(declared: str) -> None:
    source = Source(b"abc")

    refused(source, declared)

    assert source.taken == 0


@pytest.mark.parametrize("declared", ["10", "3", "0", "000003", "0" * 40 + "3", "0" * 40])
def test_a_declared_length_within_the_cap_is_accepted(declared: str) -> None:
    assert read(Source(b"abc"), declared) == b"abc"


@pytest.mark.parametrize("declared", ["3", "0", None])
def test_a_body_longer_than_it_declared_is_still_counted(declared: str | None) -> None:
    # The declared length is the client's claim. It can refuse a request, never admit one.
    refused(Source(b"0123456789", b"x"), declared)


@pytest.mark.parametrize("declared", ["", "abc", "-1", "1e9", "11.0", "+11", "\u00b2", "\u0663"])
def test_a_declared_length_that_is_not_a_number_claims_nothing(declared: str) -> None:
    # Neither an error of its own nor a way around the count.
    assert read(Source(b"abc"), declared) == b"abc"
    refused(Source(b"0123456789x"), declared)
