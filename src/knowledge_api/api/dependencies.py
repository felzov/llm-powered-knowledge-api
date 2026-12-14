"""FastAPI dependencies: what the app factory stores on `app.state`, and who is calling."""

from typing import Annotated, Protocol

from fastapi import Depends, Request

from knowledge_api.domain.principal import Principal
from knowledge_api.services.ask import AskService
from knowledge_api.services.auth import Authenticator
from knowledge_api.services.documents import DocumentService
from knowledge_api.services.search import SearchService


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


def _documents(request: Request) -> DocumentService:
    service: DocumentService = request.app.state.documents
    return service


def _search(request: Request) -> SearchService:
    service: SearchService = request.app.state.search
    return service


def _ask(request: Request) -> AskService:
    service: AskService = request.app.state.ask
    return service


def _ask_top_k(request: Request) -> int:
    k: int = request.app.state.ask_top_k
    return k


def _max_document_bytes(request: Request) -> int:
    cap: int = request.app.state.max_document_bytes
    return cap


AppReadiness = Annotated[ReadinessProbe, Depends(_readiness)]
MaxDocumentBytes = Annotated[int, Depends(_max_document_bytes)]
AppDocuments = Annotated[DocumentService, Depends(_documents)]
AppSearch = Annotated[SearchService, Depends(_search)]
AppAsk = Annotated[AskService, Depends(_ask)]
AskTopK = Annotated[int, Depends(_ask_top_k)]
CurrentPrincipal = Annotated[Principal, Depends(_principal)]
