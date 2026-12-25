"""Run with python -m uvicorn backend.main:app from the repository root."""
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter

import anyio
import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Settings
from .database import CapacityReached, SessionFull, Store, UnknownSession
from .routes import router
from .service import Catalogue, load_models


class Timings:
    def __init__(self):
        self.lock = Lock()
        self.samples = defaultdict(lambda: deque(maxlen=512))

    def add(self, route, ms):
        with self.lock:
            self.samples[route].append(ms)

    def snapshot(self):
        with self.lock:
            data = {key: list(values) for key, values in self.samples.items()}
        return {key: dict(samples=len(values), p50_ms=float(np.median(values)),
                          p95_ms=float(np.percentile(values, 95)))
                for key, values in data.items()}


class Limits:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            part = await receive()
            if part["type"] == "http.disconnect":
                return
            chunk = part.get("body", b"")
            if len(body) + len(chunk) > 8192:
                response = JSONResponse({"detail": "Request too large"}, 413)
                return await response(scope, receive, send)
            body.extend(chunk)
            if not part.get("more_body"):
                break

        async def replay():
            nonlocal body
            if body is None:
                return await receive()
            data, body = bytes(body), None
            return {"type": "http.request", "body": data, "more_body": False}

        await self.app(scope, replay, send)


async def sweep(store):
    while True:
        await anyio.sleep(900)
        await anyio.to_thread.run_sync(store.cleanup)


def create_app(settings=None, loader=load_models, prefix="", *, bounded=False):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        app.state.catalogue = Catalogue(loader(settings))
        app.state.store = Store(settings.database, bounded=bounded)
        app.state.timings = Timings()
        async with anyio.create_task_group() as tasks:
            if bounded:
                app.state.store.cleanup()
                tasks.start_soon(sweep, app.state.store)
            try:
                yield
            finally:
                tasks.cancel_scope.cancel()

    app = FastAPI(title="All Beauty Recommendations", lifespan=lifespan)
    app.include_router(router, prefix=prefix)

    @app.middleware("http")
    async def measure(request: Request, call_next):
        start = perf_counter()
        response = await call_next(request)
        elapsed = (perf_counter() - start) * 1000
        route = getattr(request.scope.get("route"), "path", "unmatched")
        app.state.timings.add(route, elapsed)
        response.headers["Server-Timing"] = f"app;dur={elapsed:.3f}"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, error):
        return JSONResponse({"detail": "Invalid request fields"}, 422)

    @app.exception_handler(UnknownSession)
    async def unauthorized(request, error):
        return JSONResponse({"detail": "Invalid session"}, 401)

    @app.exception_handler(CapacityReached)
    async def capacity(request, error):
        return JSONResponse({"detail": "Session capacity reached"}, 503)

    @app.exception_handler(SessionFull)
    async def full(request, error):
        return JSONResponse({"detail": "Session full, reset preferences"}, 409)

    @app.exception_handler(LookupError)
    async def missing(request, error):
        return JSONResponse({"detail": "Unknown product"}, 404)

    app.add_middleware(Limits)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.origins),
                       allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])
    return app


app = create_app()
