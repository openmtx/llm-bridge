from typing import AsyncGenerator, Optional
import httpx
import logging
import re
import json
from dataclasses import dataclass

from transform import transform_response
from streaming import stream_and_transform

logger = logging.getLogger(__name__)

# Regex helpers copied from qwen3-reference to support proxy-style XML parsing
# Matches: <tool_call><function=name>... </function></tool_call>
XML_TOOL_RE = re.compile(
    r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>", re.DOTALL
)
PARAM_RE = re.compile(r"<parameter=(\w+)>(.*?)</parameter>", re.DOTALL)


@dataclass
class ModelInfo:
    """Information about a model's capabilities."""

    name: str
    supports_reasoning_content: bool = True  # Can store reasoning in separate field
    xml_format: str = "auto"  # auto, qwen3_call, proxy


class ModelAdapter:
    """Adapter interface for model-specific behavior.

    Implementations should provide methods to transform non-streaming
    responses and to produce streaming-transformed SSE chunks.
    """

    name: str = "default"
    model_info: ModelInfo = ModelInfo(name="default")

    async def transform_response(self, response: dict) -> dict:
        """Transform a non-streaming response in-place or return a new one."""
        raise NotImplementedError

    async def stream_and_transform(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict,
        headers: dict | None = None,
    ) -> AsyncGenerator[str, None]:
        """Async generator that yields SSE-formatted chunks (strings)."""
        raise NotImplementedError


class DefaultAdapter(ModelAdapter):
    name = "default"
    model_info = ModelInfo(name="default")

    async def transform_response(self, response: dict) -> dict:
        # reuse existing transform function
        return transform_response(response)

    async def stream_and_transform(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict,
        headers: dict | None = None,
    ) -> AsyncGenerator[str, None]:
        # delegate to the existing streaming helper
        async for chunk in stream_and_transform(client, url, payload, headers=headers):
            yield chunk


class Qwen3Adapter(ModelAdapter):
    """Adapter for Qwen3 models that use <call:...><parameter:...> format."""

    name = "qwen3"
    model_info = ModelInfo(
        name="qwen3", supports_reasoning_content=True, xml_format="qwen3_call"
    )

    # Pattern for Qwen3's XML tool call format
    TOOL_CALL_PATTERN = re.compile(
        r"<call:(?P<name>.*?)>(?P<args_xml>.*?)</call:\1>", re.DOTALL
    )
    PARAM_PATTERN = re.compile(
        r"<parameter:(?P<key>.*?)>(?P<val>.*?)</parameter:\1>", re.DOTALL
    )
    THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)

    def _extract_tool_calls(self, content: str) -> list[dict]:
        """Extract tool calls from content using Qwen3's <call:...> format."""
        tool_calls = []
        for match in self.TOOL_CALL_PATTERN.finditer(content):
            fn_name = match.group("name")
            args_xml = match.group("args_xml")

            # Parse XML parameters into a JSON-compatible dictionary
            args_dict = {
                arg.group("key"): arg.group("val")
                for arg in self.PARAM_PATTERN.finditer(args_xml, re.DOTALL)
            }

            tool_calls.append(
                {
                    "id": f"call_{len(tool_calls)}_{fn_name}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(args_dict)},
                }
            )

        return tool_calls

    def _extract_reasoning(self, content: str) -> tuple[str, Optional[str]]:
        """Extract reasoning content from <think> blocks.

        Returns: (cleaned_content, reasoning_content or None)
        """
        matches = list(self.THINK_PATTERN.finditer(content))
        if not matches:
            return content, None

        # Get all reasoning blocks
        reasoning_parts = []
        working_content = content

        for match in reversed(matches):
            reasoning_parts.insert(0, match.group(1).strip())
            working_content = (
                working_content[: match.start()] + working_content[match.end() :]
            )

        reasoning = "\n\n".join(reasoning_parts) if reasoning_parts else None
        return working_content.strip(), reasoning

    async def transform_response(self, response: dict) -> dict:
        """Transform Qwen3 response to OpenAI format with reasoning support."""
        if "choices" not in response or not response["choices"]:
            return response

        choice = response["choices"][0]
        msg = choice.get("message", {})
        raw_content = msg.get("content", "")

        if not raw_content:
            return response

        # Check if reasoning_content already exists (separate field - no transformation needed)
        if "reasoning_content" in msg:
            # Model already uses OpenAI-compatible format with separate reasoning field
            # Just check for XML tool calls in content
            tool_calls = self._extract_tool_calls(raw_content)

            if tool_calls:
                # Clean tool call XML from content
                cleaned_content = self.TOOL_CALL_PATTERN.sub("", raw_content).strip()
                msg["content"] = cleaned_content if cleaned_content else None
                msg["tool_calls"] = tool_calls

            return response

        # Extract reasoning first (embedded in content as <think>...</think>)
        cleaned_content, reasoning = self._extract_reasoning(raw_content)

        # Extract tool calls
        tool_calls = self._extract_tool_calls(cleaned_content)

        # Clean tool call XML from content
        cleaned_content = self.TOOL_CALL_PATTERN.sub("", cleaned_content).strip()

        msg["content"] = cleaned_content if cleaned_content else None

        # Add reasoning_content field if we found any
        if reasoning is not None:
            msg["reasoning_content"] = reasoning

        # Add tool_calls if we found any
        if tool_calls:
            msg["tool_calls"] = tool_calls

        return response

    async def stream_and_transform(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict,
        headers: dict | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream and transform for Qwen3 models.

        Handles two cases:
        1. Models that stream with separate content and reasoning_content fields (newer format)
        2. Models that embed thinking/tool markers in content (older XML format)
        """
        # asyncio is not used in this function, but kept for potential future use
        # Use a stateful parser for XML-based streaming
        parser = Qwen3StreamingParser()

        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    yield line + "\n"
                    continue

                body = line[6:]
                if body == "[DONE]":
                    # Check if we have buffered XML content
                    if parser.buffer or parser.tool_calls or parser.reasoning:
                        # Model used XML format - flush and transform
                        flushed = parser.flush_text()
                        if flushed:
                            payload = {"choices": [{"delta": {"content": flushed}}]}
                            yield f"data: {json.dumps(payload)}\n"
                        if parser.tool_calls:
                            payload = {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": parser.tool_calls,
                                            "content": "",
                                        }
                                    }
                                ]
                            }
                            yield f"data: {json.dumps(payload)}\n"
                        if parser.reasoning:
                            payload = {
                                "choices": [
                                    {
                                        "delta": {
                                            "reasoning_content": parser.reasoning,
                                            "content": "",
                                        }
                                    }
                                ]
                            }
                            yield f"data: {json.dumps(payload)}\n"
                    else:
                        # Model used separate fields - pass through [DONE] unchanged
                        pass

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

                # Check if this is a reasoning-only chunk (separate field format)
                if "reasoning_content" in delta and "content" not in delta:
                    yield line + "\n"
                    continue

                raw_content = delta.get("content", "")
                if not raw_content:
                    yield line + "\n"
                    continue

                # Check if content contains XML markers
                if "<call:" in raw_content or "<think>" in raw_content:
                    # Model uses XML format - process through parser
                    parser_outputs = parser.feed(raw_content)
                    if parser_outputs:
                        for text in parser_outputs:
                            payload = {"choices": [{"delta": {"content": text}}]}
                            yield f"data: {json.dumps(payload)}\n"
                else:
                    # No XML markers - pass through unchanged (separate field format)
                    yield line + "\n"

            # Final flush for XML-based models
            if parser.buffer or parser.tool_calls or parser.reasoning:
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
                if parser.reasoning:
                    payload = {
                        "choices": [
                            {
                                "delta": {
                                    "reasoning_content": parser.reasoning,
                                    "content": "",
                                }
                            }
                        ]
                    }
                    yield f"data: {json.dumps(payload)}\n"

            yield "data: [DONE]\n"


class Qwen3StreamingParser:
    """Stateful parser for Qwen3's streaming output with safety buffer."""

    def __init__(self):
        self.buffer = ""
        self.state = "TEXT"  # TEXT, THINKING, TOOL_CALL
        self.current_call_name = None
        self.tool_calls: list[dict] = []
        self.reasoning = ""

    def feed(self, chunk: str) -> list[str]:
        """Feed a chunk and return any output text chunks."""
        self.buffer += chunk
        outputs = []

        # Process character by character to handle partial tags
        i = 0
        while i < len(self.buffer):
            remaining = self.buffer[i:]
            consumed = False

            if self.state == "TEXT":
                # Check for thinking start
                if remaining.startswith("<think>"):
                    outputs.append(self._flush_buffer())
                    self.state = "THINKING"
                    i += 3  # Consume "<think>"
                    consumed = True
                # Check for tool call start
                elif remaining.startswith("<call:"):
                    outputs.append(self._flush_buffer())
                    match = re.search(r"<call:([^>]+)>", remaining)
                    if match:
                        self.state = "TOOL_CALL"
                        self.current_call_name = match.group(1)
                        i = match.end()
                        consumed = True
                # Check for think end (shouldn't happen in TEXT state, but handle it)
                elif remaining.startswith("</think>"):
                    i += 3  # Consume "</think>"
                    consumed = True

            elif self.state == "THINKING":
                if remaining.startswith("</think>"):
                    # Extract reasoning content
                    thought = self.buffer[:i]
                    self.reasoning += thought + "\n"
                    self.buffer = self.buffer[i + 3 :]  # Skip past "</think>"
                    self.state = "TEXT"
                    i = 0
                    consumed = True
                else:
                    i += 1

            elif self.state == "TOOL_CALL":
                end_tag = f"</call:{self.current_call_name}>"
                if remaining.startswith(end_tag):
                    # Extract parameters
                    args_xml = self.buffer[:i]
                    params = {
                        m.group(1): m.group(2)
                        for m in re.finditer(
                            r"<parameter:([^>]+)>(.*?)</parameter:\1>", args_xml
                        )
                    }

                    self.tool_calls.append(
                        {
                            "id": f"call_{len(self.tool_calls)}_{self.current_call_name}",
                            "type": "function",
                            "function": {
                                "name": self.current_call_name,
                                "arguments": json.dumps(params),
                            },
                        }
                    )

                    self.buffer = self.buffer[i + len(end_tag) :]
                    self.state = "TEXT"
                    self.current_call_name = None
                    i = 0
                    consumed = True
                else:
                    i += 1

            if not consumed:
                i += 1

        return outputs

    def _flush_buffer(self) -> str:
        """Flush the buffer and return its content."""
        content = self.buffer
        self.buffer = ""
        return content

    def flush_text(self) -> str:
        """Flush any remaining buffered text, stripping thinking markers."""
        content = self.buffer
        self.buffer = ""
        # Strip any stray thinking markers
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
        return content.strip()


async def process_content_qwen(xml_content: str, state: dict):
    """Parse content chunk for Qwen-style XML and extract tool_calls.

    Returns (cleaned_content, tool_calls)
    This is a small, async-compatible wrapper to reuse the parsing logic in
    streaming and non-streaming adapters.
    """
    if not xml_content:
        return "", []

    # If we were in a thinking block and a tool call starts in this chunk,
    # close the thinking block so tool XML stands alone.
    if state.get("is_thinking") and (
        "<tool_call>" in xml_content
        or "<function" in xml_content
        or "<call:" in xml_content
    ):
        if "<tool_call>" in xml_content:
            xml_content = xml_content.replace("<tool_call>", "</think>\n<tool_call>")
        elif "<call:" in xml_content:
            xml_content = xml_content.replace("<call:", "</think>\n<call:")
        else:
            xml_content = xml_content.replace("<function", "</think>\n<function")
        state["is_thinking"] = False

    # Update thinking state for subsequent chunks
    if "<think>" in xml_content and "</think>" not in xml_content:
        state["is_thinking"] = True
    if "</think>" in xml_content:
        state["is_thinking"] = False

    tool_calls: list[dict] = []

    # proxy-style tool_call: <tool_call><function=name>...</function></tool_call>
    for m in XML_TOOL_RE.finditer(xml_content):
        func_name, params_raw = m.groups()
        args = {
            pm.group(1): pm.group(2).strip() for pm in PARAM_RE.finditer(params_raw)
        }
        tool_calls.append(
            {
                "id": "qwen_fix",
                "type": "function",
                "function": {"name": func_name, "arguments": json.dumps(args)},
            }
        )

    # If none found, attempt qwen <call:fn> format
    if not tool_calls:
        call_pattern = re.compile(r"<call:([\w-]+)>(.*?)</call:\1>", re.DOTALL)
        param_pattern = re.compile(
            r"<parameter:([\w-]+)>(.*?)</parameter:?[\w-]*>", re.DOTALL
        )
        for cm in call_pattern.finditer(xml_content):
            func_name, inner = cm.groups()
            args = {
                pm.group(1): pm.group(2).strip() for pm in param_pattern.finditer(inner)
            }
            tool_calls.append(
                {
                    "id": "qwen_fix",
                    "type": "function",
                    "function": {"name": func_name, "arguments": json.dumps(args)},
                }
            )

    # Remove any matched XML blocks from content so downstream consumers don't see raw XML
    if tool_calls:
        xml_content = XML_TOOL_RE.sub("", xml_content)
        xml_content = re.sub(
            r"<call:[^>]+>.*?</call:[^>]+>", "", xml_content, flags=re.DOTALL
        )

    return xml_content.strip(), tool_calls


class Gemma4Parser:
    """Parser for Gemma4 tool_call format: <|tool_call> ... <|tool_call|>

    Designed to handle streaming inputs (partial chunks). It buffers data
    until a full tool_call block is present, extracts any surrounding text as
    outputs, and accumulates parsed tool_calls.
    """

    def __init__(self):
        self.buffer = ""
        self.tool_calls: list[dict] = []

    def _generate_tool_call_id(self) -> str:
        return f"call_{__import__('uuid').uuid4().hex[:8]}"

    def feed(self, chunk: str) -> list[str]:
        """Feed a chunk of text. Returns a list of text segments found between tool calls."""
        outputs: list[str] = []
        self.buffer += chunk

        # Find complete tool_call blocks. Start marker is '<|tool_call>' and
        # end marker is '<tool_call|>' per observed Gemma output.
        pattern = re.compile(r"<\|tool_call\>(.*?)<tool_call\|>", re.DOTALL)
        last_end = 0
        matches = list(pattern.finditer(self.buffer))
        if not matches:
            # No complete blocks yet. If the buffer contains the start marker but
            # not the end marker, treat as an incomplete tool_call and buffer it.
            if "<|tool_call>" in self.buffer and "<tool_call|>" not in self.buffer:
                return outputs
            # Otherwise this is just plain text with no tool calls; emit it as output
            # and clear the buffer.
            seg_clean = re.sub(r"<think>.*?</think>", "", self.buffer, flags=re.DOTALL)
            if seg_clean:
                outputs.append(seg_clean)
            self.buffer = ""
            return outputs

        for m in matches:
            start, end = m.span()
            # preceding text
            if start > last_end:
                seg = self.buffer[last_end:start]
                # Strip think blocks from the segment's ends
                seg_clean = re.sub(r"<think>.*?</think>", "", seg, flags=re.DOTALL)
                if seg_clean:
                    outputs.append(seg_clean)

            inner = m.group(1)
            # parse <tool name="..."> ... </tool>
            tmatch = re.search(
                r"<tool\s+name=\"([^\"]+)\"[^>]*>(.*?)</tool>", inner, re.DOTALL
            )
            if tmatch:
                name = tmatch.group(1)
                body = tmatch.group(2)
                params = {}
                for pm in re.finditer(
                    r"<param\s+name=\"([^\"]+)\"[^>]*>(.*?)</param>", body, re.DOTALL
                ):
                    val = pm.group(2)
                    # Remove gemma escaping markers like <|"|>
                    val = val.replace('<|"|>', "")
                    val = val.replace('<|"|>', "")
                    params[pm.group(1)] = val

                self.tool_calls.append(
                    {
                        "id": self._generate_tool_call_id(),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": __import__("json").dumps(params),
                        },
                    }
                )

            last_end = end

        # trailing text after last match
        trailing = self.buffer[last_end:]
        if trailing:
            # include trailing as output segment
            trailing_clean = re.sub(
                r"<think>.*?</think>", "", trailing, flags=re.DOTALL
            )
            if trailing_clean:
                outputs.append(trailing_clean)

        # remove processed part from buffer
        self.buffer = trailing
        return outputs

    def flush_text(self) -> str:
        out = self.buffer
        self.buffer = ""
        # strip think blocks
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL)
        return out.strip()


class GemmaAdapter(ModelAdapter):
    name = "gemma"
    model_info = ModelInfo(
        name="gemma", supports_reasoning_content=True, xml_format="proxy"
    )

    async def transform_response(self, response: dict) -> dict:
        if "choices" not in response or not response["choices"]:
            return response

        choice = response["choices"][0]
        msg = choice.get("message", {})
        raw_content = msg.get("content", "")

        if not raw_content:
            return response

        parser = Gemma4Parser()
        outputs = parser.feed(raw_content)
        flushed = parser.flush_text()

        # prefer flushed (cleaned) content if present, otherwise join outputs
        cleaned = flushed if flushed else ("".join(outputs) if outputs else "")
        msg["content"] = cleaned if cleaned else None

        if parser.tool_calls:
            msg["tool_calls"] = parser.tool_calls

        return response


# Registry for adapters
_DEFAULT_ADAPTER = DefaultAdapter()
_ADAPTER_REGISTRY: dict[str, ModelAdapter] = {
    "default": _DEFAULT_ADAPTER,
}


def register_adapter(name: str, adapter: ModelAdapter) -> None:
    _ADAPTER_REGISTRY[name] = adapter


def get_adapter_for_model(model_name: str | None) -> ModelAdapter:
    """Get adapter for a model name. Returns default if not found."""
    if not model_name:
        return _DEFAULT_ADAPTER

    # Try exact match first
    if model_name in _ADAPTER_REGISTRY:
        return _ADAPTER_REGISTRY[model_name]

    # Try case-insensitive match
    model_lower = model_name.lower()
    for key, adapter in _ADAPTER_REGISTRY.items():
        if key.lower() == model_lower:
            return adapter

    # Check if model name contains known patterns
    if "qwen" in model_lower or "qwq" in model_lower:
        # Use Qwen3 adapter for any model with "qwen" in the name
        return _ADAPTER_REGISTRY.get("qwen3", _DEFAULT_ADAPTER)

    return _DEFAULT_ADAPTER


# Register example adapters
_DEFAULT_ADAPTER = DefaultAdapter()
_ADAPTER_REGISTRY["default"] = _DEFAULT_ADAPTER

# Register Qwen3 adapter if not already present
if "qwen3" not in _ADAPTER_REGISTRY:
    QWEN3_ADAPTER = Qwen3Adapter()
    _ADAPTER_REGISTRY["qwen3"] = QWEN3_ADAPTER

# Register Gemma adapter
if "gemma" not in _ADAPTER_REGISTRY:
    _ADAPTER_REGISTRY["gemma"] = GemmaAdapter()
