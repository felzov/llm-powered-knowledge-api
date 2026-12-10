"""`/health` (liveness) and `/ready` (readiness).

`/health` answers 200 whenever the process can serve HTTP; it checks nothing else, so a database
outage never makes an orchestrator restart a healthy process. `/ready` answers 200 only when the
database is reachable and at the migration revision this code expects
(`services/readiness.py`).

Why it is not ready is logged, never returned: a failing check at WARNING, an exception from the
check (a bug, not an outage) at ERROR.
"""

import logging
import traceback
from typing import Literal

from fastapi import APIRouter, status
from pydantic import BaseModel

from knowledge_api.api.dependencies import AppReadiness, ReadinessProbe
from knowledge_api.api.errors import ERROR_RESPONSE
from knowledge_api.domain.errors import DomainError, ErrorCode

logger = logging.getLogger(__name__)

# The prefix of the cause for an exception raised by the check.
_UNEXPECTED = "unexpected:"

router = APIRouter()


class Healthy(BaseModel):
    status: Literal["ok"] = "ok"


class Ready(BaseModel):
    status: Literal["ready"] = "ready"


@router.get("/health", summary="Liveness: the process serves HTTP")
async def health() -> Healthy:
    return Healthy()


@router.get(
    "/ready",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: ERROR_RESPONSE},
    summary="Readiness: the database is reachable and migrated",
)
async def ready(readiness: AppReadiness) -> Ready:
    cause = await _cause_of(readiness)
    if cause is not None:
        # Probes repeat every few seconds, so an outage logs one line per probe.
        level = logging.ERROR if cause.startswith(_UNEXPECTED) else logging.WARNING
        logger.log(level, "not ready: %s", cause)
        raise DomainError(ErrorCode.NOT_READY)
    return Ready()


async def _cause_of(probe: ReadinessProbe) -> str | None:
    try:
        return await probe.unready_cause()
    except Exception as exc:
        # Any failure of the check means not ready (503), not a server error (500). Its type and
        # stack frames are logged so the bug can be found; its message is not, because it could
        # come from the database driver and carry stored values.
        frames = "".join(traceback.format_tb(exc.__traceback__))
        return f"{_UNEXPECTED}{type(exc).__name__}\n{frames}"
