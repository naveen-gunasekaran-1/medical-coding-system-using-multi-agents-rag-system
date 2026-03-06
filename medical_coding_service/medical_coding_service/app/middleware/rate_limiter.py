import time
import asyncio
from starlette.requests import Request
from starlette.responses import Response


class SimpleRateLimiter:
    def __init__(self, calls: int = 60, period: int = 60):
        self.calls = calls
        self.period = period
        self.storage = {}
        self.lock = asyncio.Lock()

    async def allow_request(self, key: str) -> bool:
        async with self.lock:
            now = time.time()
            rec = self.storage.get(key, [])
            # drop old timestamps
            rec = [t for t in rec if t > now - self.period]
            if len(rec) >= self.calls:
                self.storage[key] = rec
                return False
            rec.append(now)
            self.storage[key] = rec
            return True


class RateLimitMiddleware:
    def __init__(self, app, calls: int = 60, period: int = 60):
        self.app = app
        self.limiter = SimpleRateLimiter(calls=calls, period=period)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive=receive)
        client = request.client.host if request.client else "unknown"
        allowed = await self.limiter.allow_request(client)
        if not allowed:
            response = Response('Rate limit exceeded', status_code=429)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)
