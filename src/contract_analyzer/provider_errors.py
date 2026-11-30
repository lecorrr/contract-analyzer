"""The provider SDKs' errors as ProviderError, for the chat and embedding adapters alike.

transient says whether the worker should try again: it should after a rate limit, a timeout
or a server error, and not after a bad request or a quota that is used up, even when the
quota comes as a 429 like a rate limit.
"""

import re

import anthropic
import httpx
import httpx2
import openai
from google.genai import errors as genai_errors

from contract_analyzer.core.errors import ProviderError

# The Gemini SDK sends through httpx2 by default, or through httpx when given an httpx client.
GEMINI_TRANSPORT_ERRORS = (httpx.TransportError, httpx2.TransportError)

_OPENAI_TRANSIENT_STATUS = frozenset({408, 409, 429})
# OpenAI answers 429 both for rate limits and for an empty prepaid balance; only the first
# goes away by waiting.
_OPENAI_OUT_OF_CREDIT = frozenset({"insufficient_quota", "credit_balance_exhausted"})
# Anthropic's 529, overloaded, is retried with the other 5xx.
_ANTHROPIC_TRANSIENT_STATUS = frozenset({408, 409, 429})
_GEMINI_TRANSIENT_STATUS = frozenset({408, 429})
# A Gemini 429 says in its google.rpc.RetryInfo how long to wait. Longer than a few minutes
# means a quota is used up, such as the free tier's daily limit, and the worker's retries
# cannot outwait it.
_LONGEST_RETRY_WAIT_S = 300
_DURATION = re.compile(r"(\d+(?:\.\d+)?)s")


def openai_error(error: openai.APIError, *, source: str) -> ProviderError:
    if isinstance(error, openai.APIStatusError):
        out_of_credit = error.code in _OPENAI_OUT_OF_CREDIT or error.type in _OPENAI_OUT_OF_CREDIT
        retryable = error.status_code in _OPENAI_TRANSIENT_STATUS or error.status_code >= 500
        return ProviderError(
            f"{source}: HTTP {error.status_code}: {error.message}",
            transient=retryable and not out_of_credit,
        )
    return ProviderError(f"{source}: {error.message}", transient=True)


def anthropic_error(error: anthropic.APIError, *, source: str) -> ProviderError:
    if isinstance(error, anthropic.APIStatusError):
        transient = error.status_code in _ANTHROPIC_TRANSIENT_STATUS or error.status_code >= 500
        return ProviderError(
            f"{source}: HTTP {error.status_code}: {error.message}", transient=transient
        )
    return ProviderError(f"{source}: {error.message}", transient=True)


def gemini_error(
    error: genai_errors.APIError | httpx.TransportError | httpx2.TransportError, *, source: str
) -> ProviderError:
    if isinstance(error, GEMINI_TRANSPORT_ERRORS):
        return ProviderError(f"{source}: {error!r}", transient=True)
    transient = error.code in _GEMINI_TRANSIENT_STATUS or error.code >= 500
    if _retry_delay_s(error) > _LONGEST_RETRY_WAIT_S:
        transient = False
    return ProviderError(f"{source}: HTTP {error.code}: {error.message}", transient=transient)


def _retry_delay_s(error: genai_errors.APIError) -> float:
    """The wait the error's google.rpc.RetryInfo asks for, or 0 if it gives none."""
    body = error.details.get("error") if isinstance(error.details, dict) else None
    details = body.get("details") if isinstance(body, dict) else None
    for detail in details if isinstance(details, list) else []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith(".RetryInfo"):
            match = _DURATION.fullmatch(str(detail.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    return 0.0
