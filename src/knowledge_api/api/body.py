"""Reading a request body up to a cap, and no further.

`Request.body()` would hold the whole body in memory before anything could refuse it. Here the
bytes are counted as they arrive, and reading stops with the chunk that crosses the cap: until
a body is refused, the application holds at most the cap plus one chunk of it. A body that is
accepted is at most the cap, and is briefly held twice while its chunks are joined.

A `Content-Length` over the cap is refused before the application reads anything; the server
in front of it may already have buffered the first part of the body. The length is only the
client's claim, so a body that is longer than its `Content-Length`, or has none (chunked), is
still counted.
"""

from collections.abc import AsyncIterator

from knowledge_api.domain.errors import DomainError, ErrorCode

# More digits than any real length has, leading zeros aside. A longer run of digits is over
# every cap, and is not handed to `int()`, which refuses very long strings with an error of its
# own.
_MAX_LENGTH_DIGITS = 18


def _declares_more_than(declared_length: str | None, cap: int) -> bool:
    digits = (declared_length or "").strip()
    if not (digits.isascii() and digits.isdigit()):
        # Absent or not a number: nothing is claimed, the count below decides.
        return False
    significant = digits.lstrip("0")
    return len(significant) > _MAX_LENGTH_DIGITS or int(significant or "0") > cap


async def read_capped(
    chunks: AsyncIterator[bytes], *, declared_length: str | None, cap: int
) -> bytes:
    """All of `chunks` if they hold at most `cap` bytes, else `payload_too_large`."""
    if _declares_more_than(declared_length, cap):
        raise DomainError(ErrorCode.PAYLOAD_TOO_LARGE)
    received: list[bytes] = []
    size = 0
    async for chunk in chunks:
        size += len(chunk)
        if size > cap:
            raise DomainError(ErrorCode.PAYLOAD_TOO_LARGE)
        received.append(chunk)
    return b"".join(received)
