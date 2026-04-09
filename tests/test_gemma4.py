import pytest
import json
import asyncio
from models import Gemma4Parser, GemmaAdapter, get_adapter_for_model


class TestGemma4Parser:
    def test_basic_tool_call(self):
        content = '<|tool_call><tool name="get_current_time"><param name="timezone">Asia/Tokyo</param></tool><tool_call|>'
        parser = Gemma4Parser()
        parser.feed(content)
        flushed = parser.flush_text()

        assert len(parser.tool_calls) == 1
        tc = parser.tool_calls[0]
        assert tc["function"]["name"] == "get_current_time"
        assert json.loads(tc["function"]["arguments"]) == {"timezone": "Asia/Tokyo"}
        assert flushed == ""

    def test_tool_call_with_gemma4_escaping(self):
        content = '<|tool_call><tool name="get_current_time"><param name="timezone"><|"|>Asia/Tokyo<|"|></param></tool><tool_call|>'
        parser = Gemma4Parser()
        parser.feed(content)
        flushed = parser.flush_text()

        assert len(parser.tool_calls) == 1
        tc = parser.tool_calls[0]
        args = json.loads(tc["function"]["arguments"])
        assert args["timezone"] == "Asia/Tokyo"

    def test_multiple_params(self):
        content = '<|tool_call><tool name="book_flight"><param name="from">SFO</param><param name="to">LAX</param><param name="date">2024-06-15</param></tool><tool_call|>'
        parser = Gemma4Parser()
        parser.feed(content)
        flushed = parser.flush_text()

        assert len(parser.tool_calls) == 1
        args = json.loads(parser.tool_calls[0]["function"]["arguments"])
        assert args == {"from": "SFO", "to": "LAX", "date": "2024-06-15"}

    def test_text_before_tool_call(self):
        content = 'Hello <|tool_call><tool name="test"><param name="x">y</param></tool><tool_call|> world'
        parser = Gemma4Parser()
        outputs = parser.feed(content)
        flushed = parser.flush_text()

        assert len(parser.tool_calls) == 1
        assert "Hello" in outputs[0]
        assert "world" in outputs[1]

    def test_multiple_tool_calls(self):
        content = '<|tool_call><tool name="first"><param name="a">1</param></tool><tool_call|><|tool_call><tool name="second"><param name="b">2</param></tool><tool_call|>'
        parser = Gemma4Parser()
        parser.feed(content)
        flushed = parser.flush_text()

        assert len(parser.tool_calls) == 2
        assert parser.tool_calls[0]["function"]["name"] == "first"
        assert parser.tool_calls[1]["function"]["name"] == "second"

    def test_think_block_stripped(self):
        content = '<think> thinking <|tool_call><tool name="test"><param name="x">y</param></tool><tool_call|> more thinking'
        parser = Gemma4Parser()
        outputs = parser.feed(content)
        flushed = parser.flush_text()

        assert len(parser.tool_calls) == 1
        # Note: strip_think only removes <think>... when both are present

    def test_tool_call_id_auto_generated(self):
        content = (
            '<|tool_call><tool name="test"><param name="x">y</param></tool><tool_call|>'
        )
        parser = Gemma4Parser()
        parser.feed(content)
        flushed = parser.flush_text()

        assert parser.tool_calls[0]["id"].startswith("call_")
        assert len(parser.tool_calls[0]["id"]) == 13  # "call_" + 8 hex chars
        assert parser.tool_calls[0]["type"] == "function"

    def test_no_tool_calls(self):
        content = "Hello world, just regular text"
        parser = Gemma4Parser()
        outputs = parser.feed(content)
        flushed = parser.flush_text()

        assert len(parser.tool_calls) == 0
        assert "Hello world" in outputs[0]

    def test_only_tool_call_no_text(self):
        content = (
            '<|tool_call><tool name="test"><param name="x">y</param></tool><tool_call|>'
        )
        parser = Gemma4Parser()
        outputs = parser.feed(content)
        flushed = parser.flush_text()

        assert len(parser.tool_calls) == 1
        assert outputs == []
        assert flushed == ""

    def test_streaming_partial_chunk_no_end_tag(self):
        """Test when we get partial content without end tag - should buffer"""
        parser = Gemma4Parser()

        # First chunk - no end tag
        chunk1 = '<|tool_call><tool name="test"><param name="x">'
        outputs1 = parser.feed(chunk1)

        assert len(parser.tool_calls) == 0
        assert parser.buffer != ""  # Should be buffered

        # Second chunk - completes the tool call
        chunk2 = "y</param></tool><tool_call|>"
        outputs2 = parser.feed(chunk2)

        assert len(parser.tool_calls) == 1
        assert parser.buffer == ""  # Buffer should be cleared

    def test_streaming_text_between_tool_calls(self):
        """Test text between multiple tool calls in streaming"""
        parser = Gemma4Parser()

        content = '<|tool_call><tool name="first"></tool><tool_call|> some text <|tool_call><tool name="second"></tool><tool_call|>'
        outputs = parser.feed(content)

        assert len(parser.tool_calls) == 2
        assert "some text" in outputs[0]


class TestGemmaAdapter:
    @pytest.fixture
    def adapter(self):
        return get_adapter_for_model("gemma")

    @pytest.mark.asyncio
    async def test_transform_gemma4_tool_call(self, adapter):
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '<|tool_call><tool name="get_current_time"><param name="timezone"><|"|>Asia/Tokyo<|"|></param></tool><tool_call|>',
                    }
                }
            ]
        }
        result = await adapter.transform_response(response)

        msg = result["choices"][0]["message"]
        assert "tool_calls" in msg
        assert len(msg["tool_calls"]) == 1
        assert msg["tool_calls"][0]["function"]["name"] == "get_current_time"
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        assert args["timezone"] == "Asia/Tokyo"

    @pytest.mark.asyncio
    async def test_transform_with_thinking(self, adapter):
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '<think> let me think <|tool_call><tool name="test"><param name="x">y</param></tool><tool_call|> thinking',
                    }
                }
            ]
        }
        result = await adapter.transform_response(response)

        msg = result["choices"][0]["message"]
        # Note: strip_think only removes <think>... when properly closed with </>
        # In this case the think block is not closed so it remains in content
        assert "tool_calls" in msg
        assert msg["content"] is not None

    @pytest.mark.asyncio
    async def test_transform_no_tool_calls(self, adapter):
        response = {
            "choices": [{"message": {"role": "assistant", "content": "Hello world"}}]
        }
        result = await adapter.transform_response(response)

        assert result["choices"][0]["message"]["content"] == "Hello world"
        assert "tool_calls" not in result["choices"][0]["message"]

    @pytest.mark.asyncio
    async def test_transform_with_thinking(self, adapter):
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '<think> let me think <|tool_call><tool name="test"><param name="x">y</param></tool><tool_call|> thinking',
                    }
                }
            ]
        }
        result = await adapter.transform_response(response)

        msg = result["choices"][0]["message"]
        # Note: strip_think only removes <think>... when properly closed with </>
        # In this case the think block is not closed so it remains in content
        assert "tool_calls" in msg
        assert msg["content"] is not None

    @pytest.mark.asyncio
    async def test_transform_multiple_tool_calls(self, adapter):
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '<|tool_call><tool name="first"><param name="a">1</param></tool><tool_call|><|tool_call><tool name="second"><param name="b">2</param></tool><tool_call|>',
                    }
                }
            ]
        }
        result = await adapter.transform_response(response)

        msg = result["choices"][0]["message"]
        assert len(msg["tool_calls"]) == 2
        assert msg["tool_calls"][0]["function"]["name"] == "first"
        assert msg["tool_calls"][1]["function"]["name"] == "second"

    @pytest.mark.asyncio
    async def test_transform_with_invalid_tool_calls_field(self, adapter):
        """Test handling of invalid tool_calls field from model"""
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Some content",
                        "tool_calls": "invalid_string",
                    }
                }
            ]
        }
        result = await adapter.transform_response(response)

        msg = result["choices"][0]["message"]
        # Should handle gracefully - either fix or warn
        assert "tool_calls" in msg
