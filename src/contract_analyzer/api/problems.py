"""Errors as RFC 9457 problem details, with a stable `code` for clients to branch on."""

import logging
from collections.abc import Awaitable, Callable, Mapping
from http import HTTPStatus

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from contract_analyzer.core.errors import (
    BudgetExceededError,
    ConflictError,
    InvalidInputError,
    NotFoundError,
    ProviderError,
    ServiceUnavailableError,
)
from contract_analyzer.services.ratelimit import RateLimitDecision

logger = logging.getLogger(__name__)


class ApiError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        detail: str,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail
        self.headers = dict(headers or {})


def unauthorized() -> ApiError:
    return ApiError(
        status.HTTP_401_UNAUTHORIZED,
        "unauthorized",
        "a valid API key is required: Authorization: Bearer <key>",
        {"WWW-Authenticate": "Bearer"},
    )


def forbidden(detail: str) -> ApiError:
    return ApiError(status.HTTP_403_FORBIDDEN, "forbidden", detail)


def rate_limited(decision: RateLimitDecision) -> ApiError:
    return ApiError(
        status.HTTP_429_TOO_MANY_REQUESTS,
        "rate_limited",
        f"rate limit of {decision.limit} requests per minute exceeded",
        {**rate_limit_headers(decision), "Retry-After": str(max(decision.retry_after_s, 1))},
    )


def rate_limit_headers(decision: RateLimitDecision) -> dict[str, str]:
    return {
        "RateLimit-Limit": str(decision.limit),
        "RateLimit-Remaining": str(decision.remaining),
        "RateLimit-Reset": str(decision.reset_s),
    }


def problem(
    status_code: int, code: str, detail: str, headers: Mapping[str, str] | None = None
) -> JSONResponse:
    title = _TITLES.get(status_code, "Error")
    return JSONResponse(
        {
            "type": "about:blank",
            "title": title,
            "status": status_code,
            "code": code,
            "detail": detail,
        },
        status_code=status_code,
        headers=dict(headers or {}),
        media_type="application/problem+json",
    )


_TITLES = {
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    409: "Conflict",
    413: "Content Too Large",
    422: "Unprocessable Content",
    429: "Too Many Requests",
    500: "Internal Server Error",
    502: "Bad Gateway",
    503: "Service Unavailable",
}


# Domain errors that map straight to a status and a code.
_MAPPED: dict[type[Exception], tuple[int, str]] = {
    NotFoundError: (404, "not_found"),
    InvalidInputError: (422, "invalid_input"),
    ConflictError: (409, "conflict"),
}


def register_problem_handlers(app: FastAPI) -> None:
    for error_type, (status_code, code) in _MAPPED.items():
        app.exception_handler(error_type)(_mapped(status_code, code))
    app.exception_handler(ApiError)(_api_error)
    app.exception_handler(BudgetExceededError)(_budget)
    app.exception_handler(ServiceUnavailableError)(_unavailable)
    app.exception_handler(ProviderError)(_provider)
    app.exception_handler(RequestValidationError)(_validation)
    app.exception_handler(StarletteHTTPException)(_http)
    app.exception_handler(Exception)(_unexpected)


def _mapped(status_code: int, code: str) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
    async def handler(request: Request, exc: Exception) -> JSONResponse:
        return problem(status_code, code, str(exc))

    return handler


async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
    return problem(exc.status_code, exc.code, exc.detail, exc.headers)


async def _budget(request: Request, exc: BudgetExceededError) -> JSONResponse:
    return problem(429, "budget_exceeded", str(exc), {"Retry-After": str(exc.retry_after_s)})


async def _unavailable(request: Request, exc: ServiceUnavailableError) -> JSONResponse:
    return problem(503, "unavailable", str(exc), {"Retry-After": "30"})


async def _provider(request: Request, exc: ProviderError) -> JSONResponse:
    logger.warning("model provider failed: %s", exc)
    return problem(502, "provider_error", "the model provider failed; try again later")


async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
    )
    return problem(422, "validation_error", details)


async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = "too_large" if exc.status_code == HTTPStatus.CONTENT_TOO_LARGE else "http_error"
    return problem(exc.status_code, code, str(exc.detail), exc.headers)


async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return problem(500, "internal_error", "internal error; the request id is in the logs")
