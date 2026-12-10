import pytest

from knowledge_api.domain.slugs import EVERYONE_GROUP, is_slug


@pytest.mark.parametrize("value", ["a", "all", "staff", "team-2", "a" * 64, "0"])
def test_a_slug_is_lower_case_letters_digits_and_inner_hyphens(value: str) -> None:
    assert is_slug(value)


@pytest.mark.parametrize(
    "value",
    ["", "Staff", "a b", "a,b", "-a", "a-", "a_b", "a" * 65, "staff\n", "é", "a/b"],
)
def test_anything_else_is_not_a_slug(value: str) -> None:
    assert not is_slug(value)


def test_the_group_every_principal_joins_is_a_slug() -> None:
    assert is_slug(EVERYONE_GROUP)
