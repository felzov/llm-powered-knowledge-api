"""The one rule for what a caller may read, shared by every query that needs it.

A document is readable if it is in the caller's tenant and linked to at least one of the caller's
groups. The rule is part of the statement that selects or deletes the rows, never a check made
after it: a document that fails it is not a row of the result, exactly like one that does not
exist.
"""

from typing import Any, Final

from sqlalchemy import bindparam
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from knowledge_api.domain.principal import Principal

# A condition on `documents d`. A statement that uses it binds `GROUP_IDS` and is run with the
# values of `caller_parameters`.
READABLE: Final = (
    "d.tenant_id = :tenant_id AND EXISTS (SELECT 1 FROM document_groups dg "
    "WHERE dg.tenant_id = d.tenant_id AND dg.document_id = d.id "
    "AND dg.group_id = ANY(:group_ids))"
)
GROUP_IDS: Final = bindparam("group_ids", type_=ARRAY(PG_UUID(as_uuid=True)))


def caller_parameters(principal: Principal) -> dict[str, Any]:
    return {"tenant_id": principal.tenant_id, "group_ids": sorted(principal.group_ids)}
