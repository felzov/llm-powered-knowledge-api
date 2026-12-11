"""The text form a vector is sent in, and what is refused before a query is sent."""

import pytest

from knowledge_api.data.vectors import vector_literal, vector_parameter


@pytest.mark.parametrize(
    ("values", "literal"),
    [
        ([0.5, -1.0], "[0.5,-1.0]"),
        ([1, 0, 0], "[1.0,0.0,0.0]"),
        ([0.1], "[0.1]"),
        ([1e-30, -2.5e10], "[1e-30,-25000000000.0]"),
        ((0.25, 0.75), "[0.25,0.75]"),
    ],
)
def test_a_vector_is_written_as_pgvector_text(values: list[float], literal: str) -> None:
    assert vector_literal(values) == literal


def test_every_value_is_written_so_it_reads_back_the_same() -> None:
    values = [0.1, 1 / 3, -2 / 7, 123456.789]

    written = vector_literal(values)

    assert [float(x) for x in written.strip("[]").split(",")] == values


@pytest.mark.parametrize(
    "values",
    [
        [],
        [0.0],
        [0, -0.0, 0.0],
        [float("nan")],
        [1.0, float("inf")],
        [-float("inf")],
        [3.5e38],
        [-3.5e38],
        [10**400],
    ],
)
def test_what_pgvector_would_refuse_or_rank_as_nan_is_refused_first(values: list[float]) -> None:
    with pytest.raises(ValueError):
        vector_literal(values)


@pytest.mark.parametrize("values", [[True, False], ["0.5"], [None], [1.0, b"1"]])
def test_values_that_are_not_numbers_are_refused(values: list[object]) -> None:
    with pytest.raises(TypeError):
        vector_literal(values)  # type: ignore[arg-type]


def test_the_largest_32_bit_floats_are_still_values() -> None:
    assert vector_literal([3.4028234663852886e38]) == "[3.4028234663852886e+38]"
    assert vector_literal([-3.4028234663852886e38]) == "[-3.4028234663852886e+38]"


def test_a_vector_parameter_casts_a_plain_string() -> None:
    assert vector_parameter("query") == "CAST(CAST(:query AS text) AS vector)"


@pytest.mark.parametrize("name", ["", "1query", "query)", "a b", "x; DROP TABLE chunks"])
def test_a_parameter_name_that_is_not_an_identifier_is_refused(name: str) -> None:
    with pytest.raises(ValueError):
        vector_parameter(name)
