"""Integration tests for the proxy transformation logic."""

import json
import pytest
from transform import parse_xml_tool_calls, transform_response
from streaming import ToolCallParser


class TestToolCallIdUniqueness:
    """Test that tool call IDs are unique."""

    def test_tool_call_ids_are_unique_in_single_call(self):
        """Multiple tool calls in one response should have unique IDs."""
        content = (
            '<tool_call><tool name="a"><param name="x">1</param></tool></tool_call>'
            '<tool_call><tool name="b"><param name="y">2</param></tool></tool_call>'
        )
        _, tool_calls = parse_xml_tool_calls(content)

        assert len(tool_calls) == 2
        ids = [tc["id"] for tc in tool_calls]
        assert ids[0] != ids[1], "Tool call IDs should be unique"

    def test_tool_call_ids_are_unique_across_calls(self):
        """Repeated calls to parse should generate different IDs."""
        content = '<tool_call><tool name="a"><param name="x">1</param></tool></tool_call>'

        _, tool_calls_1 = parse_xml_tool_calls(content)
        _, tool_calls_2 = parse_xml_tool_calls(content)

        assert tool_calls_1[0]["id"] != tool_calls_2[0]["id"], (
            "IDs should be different across calls"
        )


class TestStreamingParser:
    """Test the streaming parser handles edge cases."""

    def test_partial_tool_call_across_chunks(self):
        """Tool call split across chunks should be parsed correctly."""
        parser = ToolCallParser()

        # First chunk: start of tool call
        outputs1 = parser.feed('<tool_call><tool name="get_weather"><param name="location">Tokyo')
        assert len(parser.tool_calls) == 0, "Should not finalize until complete"

        # Second chunk: complete the tool call
        outputs2 = parser.feed('</param></tool></tool_call> Done.')
        assert len(parser.tool_calls) == 1, "Should finalize on completion"
        assert parser.tool_calls[0]["function"]["name"] == "get_weather"

    def test_think_block_stripped_from_buffered_text(self):
        """Think blocks in buffered text should be stripped."""
        parser = ToolCallParser()
        parser.feed("Hello<think>thinking...</think>")
        flushed = parser.flush_text()
        assert "<think>" not in flushed
        assert "</think>" not in flushed

    def test_empty_content_chunk(self):
        """Empty content chunks should not cause issues."""
        parser = ToolCallParser()
        outputs = parser.feed("")
        assert outputs == []
        assert parser.text_buffer == ""

    def test_consecutive_tool_calls_no_text(self):
        """Multiple consecutive tool calls without text between them."""
        parser = ToolCallParser()
        parser.feed(
            '<tool_call><tool name="a"><param name="x">1</param></tool></tool_call>'
            '<tool_call><tool name="b"><param name="y">2</param></tool></tool_call>'
        )
        assert len(parser.tool_calls) == 2
        assert parser.tool_calls[0]["function"]["name"] == "a"
        assert parser.tool_calls[1]["function"]["name"] == "b"


class TestResponseTransformation:
    """Test response transformation edge cases."""

    def test_transform_preserves_other_fields(self):
        """Transformation should preserve non-content fields."""
        response = {
            "id": "chatcmpl-123",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Hello.<tool_call><tool name='a'><param name='x'>1</param></tool></tool_call>",
                    },
                    "index": 0,
                    "finish_reason": "stop",
                }
            ],
        }

        result = transform_response(response)

        assert result["id"] == "chatcmpl-123"
        assert result["choices"][0]["index"] == 0
        assert result["choices"][0]["finish_reason"] == "stop"

    def test_transform_with_empty_content(self):
        """Empty content should pass through unchanged."""
        response = {
            "choices": [
                {"message": {"role": "assistant", "content": ""}}
            ]
        }

        result = transform_response(response)

        assert result == response

    def test_transform_passes_through_without_tool_calls(self):
        """Response without tool calls should pass through with minimal changes."""
        response = {
            "choices": [
                {"message": {"role": "assistant", "content": "Just text, no tools."}}
            ]
        }

        result = transform_response(response)

        assert result["choices"][0]["message"]["content"] == "Just text, no tools."
        assert "tool_calls" not in result["choices"][0]["message"]


class TestXmlParsing:
    """Test XML parsing edge cases."""

    def test_tool_call_with_nested_quotes_in_param(self):
        """Param values with quotes should be handled."""
        content = '<tool_call><tool name="a"><param name="x">value "with" quotes</param></tool></tool_call>'
        _, tool_calls = parse_xml_tool_calls(content)

        assert len(tool_calls) == 1
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args["x"] == 'value "with" quotes'

    def test_whitespace_handling_in_tags(self):
        """Extra whitespace in tags should be handled."""
        content = '<tool_call>\n  <tool  name="a"  >\n    <param  name="x"  >1</param>\n  </tool>\n</tool_call>'
        _, tool_calls = parse_xml_tool_calls(content)

        assert len(tool_calls) == 1
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args["x"] == "1"

    def test_multiple_whitespace_in_param_value(self):
        """Multiple whitespace in param values should be preserved."""
        content = '<tool_call><tool name="a"><param name="x">  multiple   spaces  </param></tool></tool_call>'
        _, tool_calls = parse_xml_tool_calls(content)

        assert len(tool_calls) == 1
        args = json.loads(tool_calls[0]["function"]["arguments"])
        # strip() is called on param values
        assert args["x"] == "multiple   spaces"

    def test_tool_call_id_format(self):
        """Tool call IDs should follow UUID-based format."""
        content = '<tool_call><tool name="a"><param name="x">1</param></tool></tool_call>'
        _, tool_calls = parse_xml_tool_calls(content)

        assert len(tool_calls) == 1
        tool_id = tool_calls[0]["id"]
        # Format: call_<8-char-hex>
        assert tool_id.startswith("call_")
        assert len(tool_id) == 13  # "call_" + 8 hex chars
        # The hex part should be valid hexadecimal
        hex_part = tool_id[5:]
        int(hex_part, 16)  # Will raise ValueError if not valid hex

    def test_consecutive_think_blocks(self):
        """Multiple consecutive think blocks should all be stripped."""
        content = "A<think>X</think>B<think>Y</think>C"
        cleaned, tool_calls = parse_xml_tool_calls(content)

        assert cleaned == "ABC"
        assert len(tool_calls) == 0
