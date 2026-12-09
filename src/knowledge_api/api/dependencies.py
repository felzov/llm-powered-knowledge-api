"""FastAPI dependencies: what the app factory stores on `app.state`, and who is calling."""

from typing import Annotated, Protocol

from fastapi import Depends, Request

from knowledge_api.domain.principal import Principal
from knowledge_api.services.auth import Authenticator


class ReadinessProbe(Protocol):
    """What `/ready` needs from its check: `services.readiness.DatabaseReadiness`, or a fake."""

    async def unready_cause(self) -> str | None: ...


def _readiness(request: Request) -> ReadinessProbe:
    probe: ReadinessProbe = request.app.state.readiness
    return probe


async def _principal(request: Request) -> Principal:
    # Runs before the route reads anything else: an unauthenticated request is answered 401
    # without its body being read. The header value goes to the service and nowhere else.
    authenticator: Authenticator = request.app.state.authenticator
    return await authenticator.authenticate(request.headers.get("authorization"))


AppReadiness = Annotated[ReadinessProbe, Depends(_readiness)]
CurrentPrincipal = Annotated[Principal, Depends(_principal)]
