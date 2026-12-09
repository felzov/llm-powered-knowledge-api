"""Authentication: from an `Authorization` header to the principal behind the key.

Every failure is the same `unauthorized` error: no header, a malformed one, an unknown key id, a
wrong secret and a revoked key cannot be told apart by the caller. Nothing here logs.
"""

from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.api_keys import select_key
from knowledge_api.domain.api_keys import DUMMY_KEY_HASH, parse_authorization, secret_matches
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal


class Authenticator:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def authenticate(self, authorization: str | None) -> Principal:
        presented = parse_authorization(authorization)
        if presented is None:
            raise DomainError(ErrorCode.UNAUTHORIZED)
        async with self._engine.connect() as connection:
            stored = await select_key(connection, presented.public_id)
        # An unknown id is still hashed and compared, against a digest nothing matches, so it
        # costs the application the same work as a wrong secret.
        matches = secret_matches(
            presented.secret, stored.key_hash if stored is not None else DUMMY_KEY_HASH
        )
        if stored is None or not matches or stored.revoked_at is not None:
            raise DomainError(ErrorCode.UNAUTHORIZED)
        return Principal(
            id=stored.principal_id, tenant_id=stored.tenant_id, group_ids=stored.group_ids
        )
