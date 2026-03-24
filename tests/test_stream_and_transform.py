import json
import pytest

from streaming import stream_and_transform


class FakeResp:
    def __init__(self, lines):
        self._lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def aiter_lines(self):
        for l in self._lines:
            yield l


class FakeClient:
    def __init__(self, lines):
        self._lines = lines

    def stream(self, method, url, json=None, **kwargs):
        return FakeResp(self._lines)


def parse_content_msgs(out):
    msgs = [
        c
        for c in out
        if c.startswith("data: {") and '"delta"' in c and "tool_calls" not in c
    ]
    parsed = []
    for c in msgs:
        try:
            parsed.append(json.loads(c[len("data: ") :]))
        except Exception:
            pass
    return parsed


def get_joined_content(out):
    msgs = parse_content_msgs(out)
    return "".join(d["choices"][0]["delta"].get("content", "") for d in msgs if d)


@pytest.mark.asyncio
async def test_stream_and_transform_basic_flow():
    lines = [
        'data: {"choices":[{"delta":{"content":"Hello "}}]}',
        'data: {"choices":[{"delta":{"content":"<tool_call><tool name=\\"get_weather\\"><param name=\\"location\\">Tokyo</param></tool></tool_call> Done"}}]}',
        "data: [DONE]",
    ]

    client = FakeClient(lines)
    out = []
    async for chunk in stream_and_transform(
        client, "http://server/v1/chat/completions", {}
    ):
        out.append(chunk)

    assert any("[DONE]" in c for c in out)

    joined = get_joined_content(out)
    assert "Hello" in joined
    assert "Done" in joined

    tool_msgs = [c for c in out if c.startswith("data: {") and '"tool_calls"' in c]
    assert len(tool_msgs) >= 1
    tool_obj = json.loads(tool_msgs[0][len("data: ") :])
    tc = tool_obj["choices"][0]["delta"]["tool_calls"]
    assert isinstance(tc, list) and len(tc) == 1
    assert tc[0]["function"]["name"] == "get_weather"
    assert json.loads(tc[0]["function"]["arguments"]) == {"location": "Tokyo"}


@pytest.mark.asyncio
async def test_stream_and_transform_empty_choices_no_crash():
    lines = [
        'data: {"choices":[{"delta":{"content":"Hello"}}]}',
        'data: {"choices":[]}',  # upstream sends empty choices (caused IndexError before fix)
        'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}',
        "data: [DONE]",
    ]
    client = FakeClient(lines)
    out = []
    async for chunk in stream_and_transform(
        client, "http://server/v1/chat/completions", {}
    ):
        out.append(chunk)

    done_lines = [c for c in out if "[DONE]" in c]
    assert len(done_lines) == 1

    joined = get_joined_content(out)
    assert "Hello" in joined


@pytest.mark.asyncio
async def test_stream_and_transform_no_duplicate_done():
    lines = [
        'data: {"choices":[{"delta":{"content":"Hi"}}]}',
        "data: [DONE]",
    ]
    client = FakeClient(lines)
    out = []
    async for chunk in stream_and_transform(
        client, "http://server/v1/chat/completions", {}
    ):
        out.append(chunk)

    done_lines = [c for c in out if "[DONE]" in c]
    assert len(done_lines) == 1


@pytest.mark.asyncio
async def test_stream_and_transform_preserves_token_by_token_chunks():
    lines = [
        'data: {"choices":[{"delta":{"content":"Hello"}}]}',
        'data: {"choices":[{"delta":{"content":" "}}]}',
        'data: {"choices":[{"delta":{"content":"World"}}]}',
        "data: [DONE]",
    ]
    client = FakeClient(lines)
    out = []
    async for chunk in stream_and_transform(
        client, "http://server/v1/chat/completions", {}
    ):
        out.append(chunk)

    # Content without tool call markers should be passed through unchanged
    content_msgs = [
        c
        for c in out
        if c.startswith("data: {") and '"content":"' in c and "tool_calls" not in c
    ]
    assert len(content_msgs) == 3, (
        f"Expected 3 chunks, got {len(content_msgs)}: {content_msgs}"
    )
    # Check that the original JSON structure is preserved (not re-serialized)
    assert '"content":"Hello"' in content_msgs[0]
    assert '"content":" "' in content_msgs[1]
    assert '"content":"World"' in content_msgs[2]
    assert any("[DONE]" in c for c in out)
    done_lines = [c for c in out if "[DONE]" in c]
    assert len(done_lines) == 1


@pytest.mark.asyncio
async def test_stream_and_transform_non_data_lines_preserved():
    lines = [
        ": ping",
        'data: {"choices":[{"delta":{"content":"Hi"}}]}',
        "data: [DONE]",
    ]

    client = FakeClient(lines)
    out = []
    async for chunk in stream_and_transform(
        client, "http://server/v1/chat/completions", {}
    ):
        out.append(chunk)

    assert ": ping\n" in out
    joined = get_joined_content(out)
    assert "Hi" in joined
