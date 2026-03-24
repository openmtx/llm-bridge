import re
import json
import uuid
from enum import Enum
from typing import AsyncGenerator, Optional

import httpx
from utils import strip_think


class StreamState(Enum):
    IDLE = "idle"
    IN_TOOL_CALL = "in_tool_call"
    IN_TOOL_TAG = "in_tool_tag"
    IN_TOOL_NAME = "in_tool_name"
    IN_TOOL_BODY = "in_tool_body"
    IN_TOOL_PARAM_NAME = "in_tool_param_name"
    IN_TOOL_PARAM_TAG_CLOSE = "in_tool_param_tag_close"
    IN_TOOL_PARAM_VALUE = "in_tool_param_value"
    IN_THINK = "in_think"


class ToolCallParser:
    def __init__(self):
        self.reset()

    def reset(self):
        self.state = StreamState.IDLE
        self.tool_name = ""
        self.param_name = ""
        self.param_value_buffer = ""
        self.params: dict[str, str] = {}
        self.tool_calls: list[dict] = []
        self.text_buffer = ""

    def feed(self, chunk: str) -> list[str]:
        outputs: list[str] = []
        i = 0
        while i < len(chunk):
            c = chunk[i]
            remaining = chunk[i:]

            if self.state == StreamState.IDLE:
                if remaining.startswith("<tool_call>"):
                    self.state = StreamState.IN_TOOL_CALL
                    self._flush_buffer(outputs)
                    i += len("<tool_call>")
                elif remaining.startswith("<think>"):
                    self.state = StreamState.IN_THINK
                    self._flush_buffer(outputs)
                    i += len("<think>")
                elif remaining.startswith("</tool_call>"):
                    i += len("</tool_call>")
                elif remaining.startswith("</tool>"):
                    i += len("</tool>")
                elif remaining.startswith("</think>"):
                    i += len("</think>")
                else:
                    self.text_buffer += c
                    i += 1

            elif self.state == StreamState.IN_TOOL_CALL:
                if remaining.startswith("<tool "):
                    self.state = StreamState.IN_TOOL_TAG
                    self.tool_name = ""
                    self.params = {}
                    i += len("<tool ")
                elif remaining.startswith("</tool_call>"):
                    self.state = StreamState.IDLE
                    i += len("</tool_call>")
                else:
                    i += 1

            elif self.state == StreamState.IN_TOOL_TAG:
                if remaining.startswith('name="'):
                    self.state = StreamState.IN_TOOL_NAME
                    self.tool_name = ""
                    i += len('name="')
                elif c == ">":
                    self.state = StreamState.IN_TOOL_BODY
                    i += 1
                else:
                    i += 1

            elif self.state == StreamState.IN_TOOL_NAME:
                if c == '"':
                    self.state = StreamState.IN_TOOL_BODY
                    i += 1
                else:
                    self.tool_name += c
                    i += 1

            elif self.state == StreamState.IN_TOOL_BODY:
                stripped = remaining.lstrip()
                skip = len(remaining) - len(stripped)
                if skip > 0:
                    i += skip
                elif stripped.startswith("<param "):
                    after_tag = stripped[len("<param ") :]
                    name_pos = after_tag.find('name="')
                    if name_pos >= 0:
                        self.state = StreamState.IN_TOOL_PARAM_NAME
                        self.param_name = ""
                        self.param_value_buffer = ""
                        i += len("<param ") + name_pos + len('name="')
                    else:
                        i += 1
                elif stripped.startswith("</tool>"):
                    self._finalize_tool_call()
                    self.state = StreamState.IDLE
                    i += len("</tool>")
                else:
                    i += 1

            elif self.state == StreamState.IN_TOOL_PARAM_NAME:
                if c == '"':
                    self.state = StreamState.IN_TOOL_PARAM_TAG_CLOSE
                    i += 1
                else:
                    self.param_name += c
                    i += 1

            elif self.state == StreamState.IN_TOOL_PARAM_TAG_CLOSE:
                if c in (" ", "\t", "\n"):
                    i += 1
                elif c == ">":
                    i += 1
                    self.state = StreamState.IN_TOOL_PARAM_VALUE
                else:
                    i += 1

            elif self.state == StreamState.IN_TOOL_PARAM_VALUE:
                if remaining.startswith("</param>"):
                    self.params[self.param_name] = self.param_value_buffer.strip()
                    self.state = StreamState.IN_TOOL_BODY
                    i += len("</param>")
                else:
                    self.param_value_buffer += c
                    i += 1

            elif self.state == StreamState.IN_THINK:
                if remaining.startswith("</think>"):
                    self.state = StreamState.IDLE
                    i += len("</think>")
                else:
                    i += 1

        return outputs

    def _flush_buffer(self, outputs: list[str]):
        if self.text_buffer:
            cleaned = strip_think(self.text_buffer)
            if cleaned:
                outputs.append(cleaned)
            self.text_buffer = ""

    def _generate_tool_call_id(self) -> str:
        """Generate a unique tool call ID."""
        return f"call_{uuid.uuid4().hex[:8]}"

    def _finalize_tool_call(self):
        self.tool_calls.append(
            {
                "id": self._generate_tool_call_id(),
                "type": "function",
                "function": {
                    "name": self.tool_name.strip(),
                    "arguments": json.dumps(self.params),
                },
            }
        )

    def flush_text(self) -> str:
        out = self.text_buffer
        self.text_buffer = ""
        return strip_think(out)


def _strip_think(text: str) -> str:
    # Deprecated: use utils.strip_think
    return strip_think(text)


# Note: prefer utils.escape_sse or json.dumps for any JSON/string escaping needs


async def stream_and_transform(
    client: httpx.AsyncClient, url: str, payload: dict, headers: dict | None = None
) -> AsyncGenerator[str, None]:
    parser = ToolCallParser()

    async with client.stream("POST", url, json=payload, headers=headers) as resp:
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                yield line + "\n"
                continue

            body = line[6:]
            if body == "[DONE]":
                flushed = parser.flush_text()
                if flushed:
                    payload = {"choices": [{"delta": {"content": flushed}}]}
                    yield f"data: {json.dumps(payload)}\n"
                if parser.tool_calls:
                    payload = {
                        "choices": [
                            {"delta": {"tool_calls": parser.tool_calls, "content": ""}}
                        ]
                    }
                    yield f"data: {json.dumps(payload)}\n"
                yield "data: [DONE]\n"
                return

            try:
                chunk = json.loads(body)
            except Exception:
                yield line + "\n"
                continue

            choices = chunk.get("choices")
            if not choices:
                yield line + "\n"
                continue
            delta = choices[0].get("delta", {})
            
            # Check if this is a reasoning-only chunk (already in correct format)
            if "reasoning_content" in delta and "content" not in delta:
                # Model is using separate reasoning_content field - pass through unchanged
                yield line + "\n"
                continue
            
            raw_content = delta.get("content", "")
            if not raw_content:
                yield line + "\n"
                continue

            # Always run the parser to handle partial tool calls across chunks
            parser_outputs = parser.feed(raw_content)
            if parser_outputs:
                # Tool call or think block boundaries were found
                for text in parser_outputs:
                    payload = {"choices": [{"delta": {"content": text}}]}
                    yield f"data: {json.dumps(payload)}\n"
            elif "<tool_call>" not in raw_content and "<think>" not in raw_content:
                # No special markers, pass through unchanged
                yield line + "\n"

        flushed = parser.flush_text()
        if flushed:
            payload = {"choices": [{"delta": {"content": flushed}}]}
            yield f"data: {json.dumps(payload)}\n"
        if parser.tool_calls:
            payload = {
                "choices": [{"delta": {"tool_calls": parser.tool_calls, "content": ""}}]
            }
            yield f"data: {json.dumps(payload)}\n"
        yield "data: [DONE]\n"
