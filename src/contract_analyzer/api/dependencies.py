from collections.abc import Awaitable, Callable
from typing import Annotated, Literal

from fastapi import Depends, Request, Response
from redis.exceptions import RedisError

from contract_analyzer.api.problems import forbidden, rate_limit_headers, rate_limited, unauthorized
from contract_analyzer.container import Container
from contract_analyzer.core.enums import Scope
from contract_analyzer.core.errors import ServiceUnavailableError
from contract_analyzer.services.auth import Principal, authenticate


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


async def get_principal(request: Request, container: ContainerDep) -> Principal:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise unauthorized()
    principal = await authenticate(container.sessionmaker, token.strip())
    if principal is None:
        raise unauthorized()
    return principal


def require(
    scope: Scope, *, bucket: Literal["api", "questions"] = "api"
) -> Callable[..., Awaitable[Principal]]:
    """Authenticate, check the scope, then charge the key's rate limit bucket."""

    async def dependency(
        response: Response,
        container: ContainerDep,
        principal: Annotated[Principal, Depends(get_principal)],
    ) -> Principal:
        if scope not in principal.scopes:
            raise forbidden(f"this API key lacks the {scope} scope")
        settings = container.settings
        limit = (
            settings.question_rate_limit_per_minute
            if bucket == "questions"
            else settings.rate_limit_per_minute
        )
        try:
            decision = await container.rate_limiter.hit(f"{bucket}:{principal.key_id}", limit=limit)
        except (RedisError, OSError) as e:
            # Fail closed: without the limiter there is no protection from runaway clients.
            raise ServiceUnavailableError("rate limiter unavailable") from e
        if not decision.allowed:
            raise rate_limited(decision)
        response.headers.update(rate_limit_headers(decision))
        return principal

    return dependency


ReadContracts = Annotated[Principal, Depends(require(Scope.CONTRACTS_READ))]
WriteContracts = Annotated[Principal, Depends(require(Scope.CONTRACTS_WRITE))]
AskQuestions = Annotated[Principal, Depends(require(Scope.QUESTIONS_ASK, bucket="questions"))]
ManageWebhooks = Annotated[Principal, Depends(require(Scope.WEBHOOKS_MANAGE))]
