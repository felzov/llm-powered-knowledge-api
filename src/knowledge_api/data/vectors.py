"""How a vector is passed to PostgreSQL: as pgvector's text form, cast in SQL.

`vector_literal([0.5, -1.0])` gives `'[0.5,-1.0]'`; a statement uses it as
`CAST(CAST(:embedding AS text) AS vector)`. The inner cast ensures the driver sends a plain
string, whatever it does with a type it does not know, so no codec for the `vector` type is
needed on the client and no extra package either.

pgvector stores 32-bit floats: a value is rounded on the way in, and a vector read back is equal
to what was sent only for values a 32-bit float holds exactly. Ordering by distance does not
depend on that.

A vector of only zeros is refused: it has no direction, so its cosine distance to anything is
NaN, which PostgreSQL sorts after every number. The check sees the values as sent: one below
the smallest 32-bit float (about 1e-45) is stored as zero, so a vector made only of such values
would still be all zeros in the database. Normalised embeddings never are.
"""

import math
from collections.abc import Sequence
from typing import Final

_VECTOR_PARAMETER: Final = "CAST(CAST(:{name} AS text) AS vector)"
# The largest finite 32-bit float: pgvector refuses anything beyond it as an overflow.
_FLOAT32_MAX: Final = 3.4028234663852886e38


def vector_literal(values: Sequence[float]) -> str:
    """The text form of a vector. Refuses what pgvector would refuse, before a query is sent."""
    if not values:
        raise ValueError("a vector needs at least one dimension")
    numbers: list[float] = []
    for value in values:
        # `bool` is an `int`: a list of flags is not a vector.
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError("vector values must be numbers")
        try:
            number = float(value)
        except OverflowError:
            raise ValueError("vector values must be finite 32-bit floats") from None
        if not math.isfinite(number) or abs(number) > _FLOAT32_MAX:
            raise ValueError("vector values must be finite 32-bit floats")
        numbers.append(number)
    if not any(numbers):
        raise ValueError("a vector of only zeros has no direction")
    return "[" + ",".join(map(repr, numbers)) + "]"


def vector_parameter(name: str) -> str:
    """The SQL for a vector bound as `:name`, e.g. `vector_parameter("query")`."""
    if not name.isidentifier():
        raise ValueError("a parameter name must be an identifier")
    return _VECTOR_PARAMETER.format(name=name)
