"""FastAPI dependencies: what the app factory stores on `app.state`."""

from typing import Annotated, Protocol

from fastapi import Depends, Request


class ReadinessProbe(Protocol):
    """What `/ready` needs from its check: `services.readiness.DatabaseReadiness`, or a fake."""

    async def unready_cause(self) -> str | None: ...


def _readiness(request: Request) -> ReadinessProbe:
    probe: ReadinessProbe = request.app.state.readiness
    return probe


AppReadiness = Annotated[ReadinessProbe, Depends(_readiness)]
