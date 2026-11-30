from dataclasses import dataclass
from decimal import Decimal

from contract_analyzer.core.usage import Usage

_PER_MILLION = Decimal(1_000_000)


@dataclass(frozen=True, slots=True)
class Price:
    """USD per million tokens.

    A request whose prompt is longer than long_context_tokens pays the long rates.
    """

    input: Decimal
    output: Decimal
    cached_input: Decimal | None = None
    long_context_tokens: int | None = None
    long_input: Decimal | None = None
    long_output: Decimal | None = None


# List prices checked on 2026-11-28 against the providers' pricing pages, Gemini's on 2026-11-30.
# Gemini 3.6 and 3.8 Flash prices double on 2027-01-01.
# Cached tokens of a model without a cached price are billed at the input price (an overestimate).
PRICES: dict[str, Price] = {
    "gpt-5.4": Price(Decimal("2.50"), Decimal("15.00"), Decimal("0.25")),
    "gpt-5.4-mini": Price(Decimal("0.75"), Decimal("4.50"), Decimal("0.075")),
    "gpt-5.4-nano": Price(Decimal("0.20"), Decimal("1.25"), Decimal("0.02")),
    "claude-sonnet-5-5": Price(Decimal("2.00"), Decimal("10.00"), Decimal("0.10")),
    "claude-haiku-5-5": Price(
        Decimal("0.10"),
        Decimal("0.50"),
        Decimal("0.01"),
        long_context_tokens=100_000,
        long_input=Decimal("0.50"),
        long_output=Decimal("2.50"),
    ),
    "gemini-3.8-flash": Price(Decimal("0.75"), Decimal("3.75"), Decimal("0.075")),
    "gemini-3.6-flash": Price(Decimal("0.75"), Decimal("3.75"), Decimal("0.075")),
    "gemini-3.1-flash-lite": Price(Decimal("0.25"), Decimal("1.50")),
    "gemini-2.5-flash": Price(Decimal("0.30"), Decimal("2.50")),
    "text-embedding-3-small": Price(Decimal("0.02"), Decimal(0)),
    "text-embedding-3-large": Price(Decimal("0.13"), Decimal(0)),
    "gemini-embedding-001": Price(Decimal("0.15"), Decimal(0)),
}


def cost_usd(model: str, usage: Usage) -> Decimal | None:
    """Cost of one request, or None when the model has no listed price."""
    price = PRICES.get(model)
    if price is None:
        return None
    input_rate, output_rate = price.input, price.output
    long_context = price.long_context_tokens is not None and (
        usage.input_tokens > price.long_context_tokens
    )
    if long_context and price.long_input is not None and price.long_output is not None:
        input_rate, output_rate = price.long_input, price.long_output
    cache_multiplier = price.cached_input / price.input if price.cached_input is not None else 1
    cached_rate = input_rate * cache_multiplier
    uncached = usage.input_tokens - usage.cached_input_tokens
    total = uncached * input_rate + usage.cached_input_tokens * cached_rate
    total += usage.output_tokens * output_rate
    return total / _PER_MILLION
