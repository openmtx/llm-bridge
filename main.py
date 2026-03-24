import os
import json
from typing import Any

import httpx
from fastapi import Depends, HTTPException
import hashlib
import hmac
from pathlib import Path
import os
import uvicorn
import asyncio
import signal
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from starlette.middleware.base import BaseHTTPMiddleware


from transform import transform_response
from streaming import stream_and_transform
from models import get_adapter_for_model
import time
import typing

# model detection cache
_MODEL_CACHE: dict[str, tuple[str, float]] = {}
MODEL_CACHE_TTL = float(os.getenv("MODEL_CACHE_TTL", "60"))

# HTTP client for upstream requests (module-level for persistence)
_HTTPX_CLIENT: httpx.AsyncClient | None = None


def get_http_client() -> httpx.AsyncClient:
    """Get or create the shared HTTP client."""
    global _HTTPX_CLIENT
    if _HTTPX_CLIENT is None:
        _HTTPX_CLIENT = httpx.AsyncClient(timeout=600.0)
    return _HTTPX_CLIENT


async def _fetch_upstream_default_model(
    client: httpx.AsyncClient,
) -> typing.Optional[str]:
    """Fetch the default model from upstream server."""
    try:
        resp = await client.get(f"{BASE_URL}/v1/models", timeout=5.0)
        if resp.status_code == 200:
            j = resp.json()
            data = j.get("data") or []
            if data:
                return data[0].get("id")
    except Exception:
        pass
    return None


async def detect_model(
    payload: dict, headers: dict | None, client: httpx.AsyncClient
) -> str:
    """Detect model from request, preferring explicit model in payload."""
    # 1) payload explicit model (highest priority)
    model = payload.get("model") if isinstance(payload, dict) else None
    if model:
        return model

    # 2) header override
    if headers:
        header_model = headers.get("x-model") or headers.get("openai-model")
        if header_model:
            return header_model

    # 3) cache keyed by authorization header if present
    cache_key = None
    if headers:
        cache_key = headers.get("authorization")
    if not cache_key:
        cache_key = "global"

    entry = _MODEL_CACHE.get(cache_key)
    now = time.time()
    if entry and entry[1] > now:
        return entry[0]

    # 4) fetch upstream - only if models endpoint exists
    upstream_model = await _fetch_upstream_default_model(client)
    if upstream_model:
        _MODEL_CACHE[cache_key] = (upstream_model, now + MODEL_CACHE_TTL)
        return upstream_model

    # No model found - return None to use default behavior
    return None


app = FastAPI()


@app.get("/health")
async def health_check():
    """Health check endpoint (no authentication required)."""
    return {"status": "healthy", "proxy_version": "1.0.0"}

TARGET_HOST = os.getenv("TARGET_HOST", "server:8080")
PROXY_PORT = int(os.getenv("PROXY_PORT", "8000"))

BASE_URL = f"http://{TARGET_HOST}"

# Simple API key config: single key or a file with one key per line
PROXY_API_KEY = os.getenv("PROXY_API_KEY")
PROXY_API_FILE = os.getenv("PROXY_API_FILE")


def _load_allowed_keys() -> set[str]:
    keys = set()
    if PROXY_API_KEY:
        keys.add(PROXY_API_KEY.strip())
    if PROXY_API_FILE:
        try:
            p = Path(PROXY_API_FILE)
            if p.exists():
                with p.open() as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            keys.add(line)
        except Exception:
            pass
    return keys


_ALLOWED_KEYS = _load_allowed_keys()


def _constant_time_compare(a: str, b: str) -> bool:
    # Use HMAC to avoid timing attacks
    return hmac.compare_digest(a.encode(), b.encode())


def require_api_key(authorization: str | None = None):
    if not _ALLOWED_KEYS:
        # No keys configured -> allow all (developer mode)
        return

    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")

    if authorization.startswith("Bearer "):
        token = authorization[len("Bearer ") :].strip()
    else:
        token = authorization.strip()

    for allowed in _ALLOWED_KEYS:
        if _constant_time_compare(token, allowed):
            return

    raise HTTPException(status_code=401, detail="Invalid API key")


class APIKeyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Protect OpenAI-compatible endpoints under /v1/
        path = request.url.path
        if path.startswith("/v1/"):
            try:
                require_api_key(request.headers.get("authorization"))
            except HTTPException as e:
                return Response(
                    content=json.dumps({"error": e.detail}),
                    status_code=e.status_code,
                    media_type="application/json",
                )
        return await call_next(request)


# Register middleware
app.add_middleware(APIKeyMiddleware)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    # Validate API key
    auth_value = request.headers.get("authorization")
    require_api_key(auth_value)

    payload = await request.json()
    stream = payload.get("stream", False)

    # Prepare forwarded headers (only include authorization if present)
    forwarded_headers = None
    if auth_value:
        forwarded_headers = {"authorization": auth_value}

    client = get_http_client()
    # detect model and pick adapter
    model = await detect_model(payload, forwarded_headers, client)
    adapter = get_adapter_for_model(model)

    if stream:
        # use adapter's streaming implementation
        async def streamer():
            async for chunk in adapter.stream_and_transform(
                client,
                f"{BASE_URL}/v1/chat/completions",
                payload,
                headers=forwarded_headers,
            ):
                yield chunk

        return StreamingResponse(streamer(), media_type="text/event-stream")
    resp = await client.post(
        f"{BASE_URL}/v1/chat/completions", json=payload, headers=forwarded_headers
    )
    raw = resp.json()
    transformed = await adapter.transform_response(raw)
    return Response(
        content=json.dumps(transformed),
        media_type="application/json",
        status_code=resp.status_code,
    )


@app.get("/v1/models")
async def list_models(request: Request):
    """List models - fetch from upstream if available, otherwise return empty list."""
    auth_value = request.headers.get("authorization")
    require_api_key(auth_value)

    client = get_http_client()
    try:
        resp = await client.get(f"{BASE_URL}/v1/models", timeout=5.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass

    # Fallback: return empty list if upstream is unavailable
    return {
        "object": "list",
        "data": []
    }


@app.post("/v1/completions")
async def completions(request: Request):
    # Validate API key and forward
    auth_value = request.headers.get("authorization")
    require_api_key(auth_value)

    payload = await request.json()
    forwarded_headers = {"authorization": auth_value} if auth_value else None
    async with httpx.AsyncClient(timeout=600.0) as client:
        resp = await client.post(
            f"{BASE_URL}/v1/completions", json=payload, headers=forwarded_headers
        )
        return Response(
            content=resp.content,
            media_type="application/json",
            status_code=resp.status_code,
        )


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    # Validate API key and forward
    auth_value = request.headers.get("authorization")
    require_api_key(auth_value)

    payload = await request.json()
    forwarded_headers = {"authorization": auth_value} if auth_value else None
    client = get_http_client()
    resp = await client.post(
        f"{BASE_URL}/v1/embeddings", json=payload, headers=forwarded_headers
    )
    return Response(
        content=resp.content,
        media_type="application/json",
        status_code=resp.status_code,
    )


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up HTTP client on shutdown."""
    global _HTTPX_CLIENT
    if _HTTPX_CLIENT is not None:
        await _HTTPX_CLIENT.aclose()
        _HTTPX_CLIENT = None


if __name__ == "__main__":
    # Run uvicorn programmatically so we can set up explicit signal handlers
    config = uvicorn.Config(app, host="0.0.0.0", port=PROXY_PORT)
    server = uvicorn.Server(config)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _handle_exit(*_):
        # signal handler: ask the server to exit gracefully
        server.should_exit = True

    try:
        # register handlers in environments that support it
        loop.add_signal_handler(signal.SIGTERM, _handle_exit)
        loop.add_signal_handler(signal.SIGINT, _handle_exit)
    except NotImplementedError:
        # fallback for platforms that don't support add_signal_handler
        signal.signal(signal.SIGTERM, lambda *_: _handle_exit())
        signal.signal(signal.SIGINT, lambda *_: _handle_exit())

    loop.run_until_complete(server.serve())
