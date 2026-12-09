"""Names of tenants and groups as they appear in headers and commands."""

import re
from typing import Final

# Lower-case letters, digits and inner hyphens. No comma or space, so a list of slugs can be
# written comma-separated in one header.
_SLUG: Final = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")

# Every tenant has this group and every principal created by the seed script is in it, so there
# is always a group a caller can share a document with.
EVERYONE_GROUP: Final = "all"


def is_slug(value: str) -> bool:
    return _SLUG.fullmatch(value) is not None
