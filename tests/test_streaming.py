import pytest
from streaming import ToolCallParser
from utils import strip_think as _strip_think, escape_sse as _escape_sse


class TestToolCallParser:
    def test_idle_text_accumulates(self):
        parser = ToolCallParser()
        outputs = parser.feed("Hello world")
        assert outputs == []
        assert parser.text_buffer == "Hello world"

    def test_flush_text_returns_buffer(self):
        parser = ToolCallParser()
        parser.feed("Hello world")
        flushed = parser.flush_text()
        assert flushed == "Hello world"
        assert parser.text_buffer == ""

    def test_basic_tool_call_single_chunk(self):
        parser = ToolCallParser()
        outputs = parser.feed("""<tool_call>
  <tool name="get_weather">
    <param name="location">Tokyo</param>
  </tool>
</tool_call>""")

        assert outputs == []
        assert len(parser.tool_calls) == 1
        assert parser.tool_calls[0]["function"]["name"] == "get_weather"
        import json

        assert json.loads(parser.tool_calls[0]["function"]["arguments"]) == {
            "location": "Tokyo"
        }

    def test_text_before_tool_call(self):
        parser = ToolCallParser()
        outputs = parser.feed(
            'Hello.<tool_call><tool name="get_weather"><param name="location">Tokyo</param></tool></tool_call>'
        )

        assert "Hello." in outputs
        assert len(parser.tool_calls) == 1

    def test_text_after_tool_call(self):
        parser = ToolCallParser()
        outputs = parser.feed(
            '<tool_call><tool name="get_weather"><param name="location">Tokyo</param></tool></tool_call> world!'
        )
        assert len(outputs) == 0
        flushed = parser.flush_text()
        assert "world!" in flushed

    def test_multiple_tool_calls(self):
        parser = ToolCallParser()
        outputs = parser.feed(
            '<tool_call><tool name="get_weather"><param name="location">Tokyo</param></tool></tool_call>'
            '<tool_call><tool name="get_time"><param name="timezone">Asia/Tokyo</param></tool></tool_call>'
        )

        assert len(parser.tool_calls) == 2
        assert parser.tool_calls[0]["function"]["name"] == "get_weather"
        assert parser.tool_calls[1]["function"]["name"] == "get_time"

    def test_think_block_stripped(self):
        parser = ToolCallParser()
        outputs = parser.feed("Hello<think>thinking...</think>world")
        assert outputs == ["Hello"]
        flushed = parser.flush_text()
        assert flushed == "world"
        assert "<think>" not in flushed
        assert "</think>" not in flushed

    def test_think_at_end(self):
        parser = ToolCallParser()
        outputs = parser.feed("Hello world<think>thinking...</think>")
        assert outputs == ["Hello world"]
        flushed = parser.flush_text()
        assert flushed == ""
        assert "<think>" not in flushed

    def test_multiple_think_blocks(self):
        parser = ToolCallParser()
        outputs = parser.feed(
            "<think>first</think>Hi<think>second</think>there</think>"
        )
        assert outputs == ["Hi"]
        flushed = parser.flush_text()
        assert flushed == "there"

    def test_chunked_tool_call(self):
        parser = ToolCallParser()
        outputs = parser.feed('<tool_call><tool name="get_weather">')
        assert len(parser.tool_calls) == 0
        outputs += parser.feed(
            '<param name="location">Tokyo</param></tool></tool_call>'
        )

        assert len(parser.tool_calls) == 1
        import json

        assert json.loads(parser.tool_calls[0]["function"]["arguments"]) == {
            "location": "Tokyo"
        }

    def test_chunked_at_tag_boundary(self):
        parser = ToolCallParser()
        outputs = parser.feed(
            '<tool_call><tool name="get_weather"><param name="location">Tokyo</param></tool>'
        )
        assert len(parser.tool_calls) == 1
        outputs += parser.feed("</tool_call> world!")

        assert len(parser.tool_calls) == 1
        flushed = parser.flush_text()
        assert "world!" in flushed

    def test_multi_param_tool_call(self):
        parser = ToolCallParser()
        parser.feed(
            '<tool_call><tool name="book_flight">'
            '<param name="from">SFO</param>'
            '<param name="to">LAX</param>'
            '<param name="date">2024-06-15</param>'
            "</tool></tool_call>"
        )

        import json

        args = json.loads(parser.tool_calls[0]["function"]["arguments"])
        assert args == {"from": "SFO", "to": "LAX", "date": "2024-06-15"}

    def test_reset_clears_state(self):
        parser = ToolCallParser()
        parser.feed(
            'Hello<think>think</think><tool_call><tool name="get_weather"><param name="location">Tokyo</param></tool></tool_call>'
        )
        parser.reset()

        assert parser.state.name == "IDLE"
        assert parser.text_buffer == ""
        assert parser.tool_calls == []

    def test_mixed_text_think_and_tool(self):
        parser = ToolCallParser()
        outputs = parser.feed(
            'Hi<think>thinking...</think><tool_call><tool name="calc"><param name="expr">2+2</param></tool></tool_call> Done.'
        )
        assert "Hi" in outputs
        assert len(parser.tool_calls) == 1
        flushed = parser.flush_text()
        assert "Done." in flushed

    def test_tool_call_with_whitespace(self):
        parser = ToolCallParser()
        parser.feed(
            "<tool_call>\n"
            '  <tool  name="get_weather"  >\n'
            '    <param  name="location"  >Tokyo</param>\n'
            "  </tool>\n"
            "</tool_call>"
        )
        import json

        args = json.loads(parser.tool_calls[0]["function"]["arguments"])
        assert args == {"location": "Tokyo"}

    def test_empty_content_no_output(self):
        parser = ToolCallParser()
        outputs = parser.feed("")
        assert outputs == []
        flushed = parser.flush_text()
        assert flushed == ""

    def test_adjacent_tool_calls_no_text(self):
        parser = ToolCallParser()
        parser.feed(
            '<tool_call><tool name="a"><param name="x">1</param></tool></tool_call>'
            '<tool_call><tool name="b"><param name="y">2</param></tool></tool_call>'
        )
        assert len(parser.tool_calls) == 2
        assert parser.tool_calls[0]["function"]["name"] == "a"
        assert parser.tool_calls[1]["function"]["name"] == "b"


class TestStripThink:
    def test_strips_single_think(self):
        assert _strip_think("Hi<think>hello</think>world") == "Hiworld"

    def test_strips_multiple_think(self):
        assert _strip_think("A<think>a</think>B<think>b</think>C") == "ABC"

    def test_no_think(self):
        assert _strip_think("Hello world") == "Hello world"

    def test_empty(self):
        assert _strip_think("<think></think>") == ""


class TestEscapeSSE:
    def test_escapes_newlines(self):
        assert _escape_sse("hello\nworld") == "hello\\nworld"

    def test_escapes_quotes(self):
        assert _escape_sse('hello"world') == 'hello\\"world'

    def test_escapes_backslashes(self):
        assert _escape_sse("hello\\world") == "hello\\\\world"

    def test_escapes_carriage_return(self):
        assert _escape_sse("hello\rworld") == "hello\\rworld"

    def test_combined(self):
        result = _escape_sse('hello\nworld\\test"foo\rbar')
        assert "\\n" in result
        assert '\\"' in result
        assert "\\\\" in result
