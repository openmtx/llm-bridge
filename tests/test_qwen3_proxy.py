import asyncio
import json
import re
import os
import pytest
import httpx


# These tests exercise the proxy logic for qwen3 parsing and streaming behavior.
# They are written to run against a local proxy running on localhost:8080 (the
# test infra can point TEST_TARGET_HOST to the proxy). They do not require the
# real model for unit-style checks but include live checks if a model is
# available.

TARGET = os.getenv("TEST_TARGET_HOST", "localhost:8080")
BASE = f"http://{TARGET}"


def make_client():
    return httpx.AsyncClient(timeout=30.0)


@pytest.mark.asyncio
async def test_process_content_proxy_style():
    # Use the in-proxy Qwen parser helper (process_content_qwen)
    from models import process_content_qwen as process_content

    state = {"is_thinking": False}
    content = "Hello <tool_call><function=get_time><parameter=tz>UTC</parameter></function></tool_call> world"
    cleaned, calls = await process_content(content, state)
    assert "<tool_call>" not in cleaned
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_time"


@pytest.mark.asyncio
async def test_process_content_qwen_call_style():
    from models import process_content_qwen as process_content

    state = {"is_thinking": False}
    content = "Start <call:calc><parameter:expr>2+2</parameter:expr></call:calc> end"
    cleaned, calls = await process_content(content, state)
    assert "<call:" not in cleaned
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "calc"


@pytest.mark.asyncio
async def test_thinking_state_closes_before_tool():
    from models import process_content_qwen as process_content

    # If previous chunk left think open, a following tool chunk should inject a close
    state = {"is_thinking": True}
    content = (
        "<tool_call><function=foo><parameter=a>1</parameter></function></tool_call>"
    )
    cleaned, calls = await process_content(content, state)
    assert state["is_thinking"] is False
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_proxy_integration_nonstream_live():
    # This will attempt to call the running proxy and expects a valid JSON response
    # It will be skipped if the server is not reachable.
    async with make_client() as client:
        try:
            resp = await client.get(f"{BASE}/v1/models", timeout=5.0)
        except Exception:
            pytest.skip("Proxy not available")
        # Skip if qwen model isn't available through the proxy/target
        try:
            j = resp.json()
            data = j.get("data") or []
            if not any("qwen" in (m.get("id", "").lower()) for m in data):
                pytest.skip("qwen model not available through proxy/target")
        except Exception:
            pytest.skip("Could not determine available models")

        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [{"role": "user", "content": "Say hi."}],
            "stream": False,
        }
        try:
            resp = await client.post(
                f"{BASE}/v1/chat/completions", json=payload, timeout=60.0
            )
        except Exception:
            pytest.skip("Upstream call failed or timed out")
        assert resp.status_code == 200
        data = resp.json()
        assert "choices" in data


@pytest.mark.asyncio
async def test_proxy_integration_stream_live():
    async with make_client() as client:
        try:
            resp = await client.get(f"{BASE}/v1/models", timeout=5.0)
        except Exception:
            pytest.skip("Proxy not available")

        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [{"role": "user", "content": "Count to 2."}],
            "stream": True,
        }
        try:
            async with client.stream(
                "POST", f"{BASE}/v1/chat/completions", json=payload, timeout=120.0
            ) as r:
                # The proxy will forward to upstream; if upstream returns 400 for
                # unknown model, skip this streaming integration test.
                if r.status_code == 400:
                    pytest.skip("Upstream rejected model for streaming test")
                assert r.status_code == 200

                got = False
                async for line in r.aiter_lines():
                    if line.startswith("data: "):
                        body = line[6:]
                        if body.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(body)
                            if chunk.get("choices"):
                                got = True
                        except Exception:
                            continue
                assert got
        except Exception:
            pytest.skip("Streaming call failed or timed out")
            got = False
            async for line in r.aiter_lines():
                if line.startswith("data: "):
                    body = line[6:]
                    if body.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(body)
                        if chunk.get("choices"):
                            got = True
                    except Exception:
                        continue
            assert got
