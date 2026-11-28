import math
from dataclasses import dataclass

from redis.asyncio import Redis

# Generic cell rate algorithm: one key per caller holds the "theoretical arrival time".
# Each request moves it forward by period/limit; a request is refused when that would put
# it more than one period ahead of now. Redis TIME keeps every API process on one clock.
_GCRA = """
local now = redis.call('TIME')
local now_ms = tonumber(now[1]) * 1000 + math.floor(tonumber(now[2]) / 1000)
local interval = tonumber(ARGV[1])
local period = tonumber(ARGV[2])
local tat = math.max(tonumber(redis.call('GET', KEYS[1]) or now_ms), now_ms)
local next_tat = tat + interval
if next_tat - now_ms > period then
  return {0, next_tat - period - now_ms, tat - now_ms}
end
redis.call('SET', KEYS[1], next_tat, 'PX', next_tat - now_ms)
return {1, 0, next_tat - now_ms}
"""


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_s: int
    retry_after_s: int


class RateLimiter:
    def __init__(self, redis: Redis) -> None:
        self._script = redis.register_script(_GCRA)

    async def hit(self, key: str, *, limit: int, period_s: int = 60) -> RateLimitDecision:
        period_ms = period_s * 1000
        interval_ms = period_ms / limit
        allowed, retry_after_ms, busy_ms = await self._script(
            keys=[f"ratelimit:{key}"], args=[interval_ms, period_ms]
        )
        remaining = max(0, math.floor((period_ms - int(busy_ms)) / interval_ms))
        return RateLimitDecision(
            allowed=bool(allowed),
            limit=limit,
            remaining=remaining,
            reset_s=math.ceil(int(busy_ms) / 1000),
            retry_after_s=math.ceil(int(retry_after_ms) / 1000),
        )
