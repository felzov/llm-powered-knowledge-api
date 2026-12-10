"""Who is calling: the identity every document query takes as a parameter."""

from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True)
class Principal:
    """The caller behind an API key, with the tenant and groups that decide what they may read.

    Built only by authentication, from the database. A principal with no groups reads nothing.
    """

    id: UUID
    tenant_id: UUID
    group_ids: frozenset[UUID]
