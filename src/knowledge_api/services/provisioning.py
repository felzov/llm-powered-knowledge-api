"""Creating a tenant, its groups, a principal and an API key: what the seed script does.

There are no endpoints for this (no sign-up, no key management): keys are issued from the command
line by whoever operates the database.
"""

from collections.abc import Collection

from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.api_keys import (
    insert_key,
    insert_membership,
    upsert_group,
    upsert_principal,
    upsert_tenant,
)
from knowledge_api.domain.api_keys import generate_key
from knowledge_api.domain.slugs import EVERYONE_GROUP, is_slug


class InvalidNameError(ValueError):
    """A tenant, group or principal name that is not a slug. The message never quotes it."""


async def issue_key(
    engine: AsyncEngine, *, tenant: str, principal: str, groups: Collection[str]
) -> str:
    """Issue a new API key for `principal` of `tenant` and return it. It cannot be read again.

    The tenant, the groups and the principal are created if they do not exist; the principal
    joins `groups` and the tenant's `all` group. Running it again for the same principal adds
    another key and leaves the earlier ones valid. All of it is one transaction.
    """
    group_slugs = {EVERYONE_GROUP, *groups}
    if not all(is_slug(name) for name in (tenant, principal, *group_slugs)):
        raise InvalidNameError(
            "names must be lower-case letters, digits and inner hyphens (at most 64 characters)"
        )
    key = generate_key()
    async with engine.begin() as connection:
        tenant_id = await upsert_tenant(connection, tenant)
        principal_id = await upsert_principal(connection, tenant_id, principal)
        for slug in sorted(group_slugs):
            group_id = await upsert_group(connection, tenant_id, slug)
            await insert_membership(connection, tenant_id, principal_id, group_id)
        await insert_key(connection, principal_id, key.public_id, key.key_hash)
    return key.plaintext
