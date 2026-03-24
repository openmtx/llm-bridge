import re
import uuid
from typing import Any


def _generate_tool_call_id() -> str:
    """Generate a unique tool call ID."""
    return f"call_{uuid.uuid4().hex[:8]}"


def parse_xml_tool_calls(content: str) -> tuple[str, list[dict]]:
    tool_calls = []
    pattern = re.compile(
        r'<tool_call>\s*<tool\s+name="([^"]+)"[^>]*>(.*?)</tool>\s*</tool_call>',
        re.DOTALL,
    )
    for match in pattern.finditer(content):
        tool_name = match.group(1)
        param_content = match.group(2)
        args = _parse_params(param_content)
        tool_calls.append(
            {
                "id": _generate_tool_call_id(),
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": args,
                },
            }
        )
    cleaned = pattern.sub("", content)
    cleaned = _strip_think_blocks(cleaned)
    return cleaned.strip(), tool_calls


def _parse_params(param_content: str) -> str:
    params = {}
    for match in re.finditer(
        r'<param\s+name="([^"]+)"[^>]*>(.*?)</param>', param_content, re.DOTALL
    ):
        params[match.group(1)] = match.group(2).strip()
    import json

    return json.dumps(params)


def _strip_think_blocks(content: str) -> str:
    # delegate to shared utility
    from utils import strip_think

    return strip_think(content)


def transform_response(response: dict[str, Any]) -> dict[str, Any]:
    if "choices" not in response or not response["choices"]:
        return response

    choice = response["choices"][0]
    msg = choice.get("message", {})
    raw_content = msg.get("content", "")

    if not raw_content:
        return response

    cleaned_content, tool_calls = parse_xml_tool_calls(raw_content)

    msg["content"] = cleaned_content
    if tool_calls:
        msg["tool_calls"] = tool_calls

    return response
