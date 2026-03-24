import pytest
from transform import parse_xml_tool_calls, transform_response


class TestParseXmlToolCalls:
    def test_single_tool_call(self):
        content = """Hello, let me check the weather.<tool_call>
  <tool name="get_weather">
    <param name="location">Tokyo</param>
  </tool>
</tool_call> I'll get that for you."""
        cleaned, tool_calls = parse_xml_tool_calls(content)

        assert "Hello" in cleaned
        assert "I'll get that for you" in cleaned
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        import json

        assert json.loads(tool_calls[0]["function"]["arguments"]) == {
            "location": "Tokyo"
        }

    def test_multiple_tool_calls(self):
        content = """<tool_call>
  <tool name="get_weather">
    <param name="location">Tokyo</param>
  </tool>
</tool_call> and <tool_call>
  <tool name="get_time">
    <param name="timezone">Asia/Tokyo</param>
  </tool>
</tool_call>"""
        cleaned, tool_calls = parse_xml_tool_calls(content)

        assert len(tool_calls) == 2
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert tool_calls[1]["function"]["name"] == "get_time"
        import json

        assert json.loads(tool_calls[0]["function"]["arguments"]) == {
            "location": "Tokyo"
        }
        assert json.loads(tool_calls[1]["function"]["arguments"]) == {
            "timezone": "Asia/Tokyo"
        }

    def test_tool_call_with_multiple_params(self):
        content = """<tool_call>
  <tool name="book_flight">
    <param name="from">SFO</param>
    <param name="to">LAX</param>
    <param name="date">2024-06-15</param>
  </tool>
</tool_call>"""
        cleaned, tool_calls = parse_xml_tool_calls(content)

        assert len(tool_calls) == 1
        import json

        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args == {"from": "SFO", "to": "LAX", "date": "2024-06-15"}

    def test_think_block_stripped(self):
        content = """<think>
        let me think about this...
        the weather in Tokyo is sunny
       </think>
        The weather is sunny."""
        cleaned, tool_calls = parse_xml_tool_calls(content)

        assert "<think>" not in cleaned
        assert "</think>" not in cleaned
        assert "The weather is sunny." in cleaned
        assert len(tool_calls) == 0

    def test_think_block_inside_tool_call_text(self):
        content = """<think> thinking...
       </think>
        <tool_call>
          <tool name="get_weather">
            <param name="location">Tokyo</param>
          </tool>
        </tool_call>
       <think> more thinking after
       </think>"""
        cleaned, tool_calls = parse_xml_tool_calls(content)

        assert "<think>" not in cleaned
        assert "</think>" not in cleaned
        assert len(tool_calls) == 1

    def test_no_tool_calls(self):
        content = """Hello, this is just regular text with no tool calls."""
        cleaned, tool_calls = parse_xml_tool_calls(content)

        assert cleaned == content.strip()
        assert len(tool_calls) == 0

    def test_tool_call_id_auto_generated(self):
        content = """<tool_call>
  <tool name="get_weather">
    <param name="location">Tokyo</param>
  </tool>
</tool_call>"""
        _, tool_calls = parse_xml_tool_calls(content)

        # ID should be UUID-based format: call_<8-char-hex>
        assert tool_calls[0]["id"].startswith("call_")
        assert len(tool_calls[0]["id"]) == 13  # "call_" + 8 hex chars
        assert tool_calls[0]["type"] == "function"

    def test_whitespace_handling(self):
        content = """<tool_call>
    <tool  name="get_weather"   >
        <param  name="location"  >Tokyo</param>
    </tool>
</tool_call>"""
        cleaned, tool_calls = parse_xml_tool_calls(content)

        assert len(tool_calls) == 1
        import json

        assert json.loads(tool_calls[0]["function"]["arguments"]) == {
            "location": "Tokyo"
        }


class TestTransformResponse:
    def test_transforms_tool_calls_in_message(self):
        response = {
            "id": "chatcmpl-123",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": """Hello.<tool_call>
  <tool name="get_weather">
    <param name="location">Tokyo</param>
  </tool>
</tool_call> Done.""",
                    }
                }
            ],
        }
        result = transform_response(response)

        assert "tool_calls" in result["choices"][0]["message"]
        assert result["choices"][0]["message"]["content"] == "Hello. Done."
        assert len(result["choices"][0]["message"]["tool_calls"]) == 1

    def test_passes_through_when_no_tool_calls(self):
        response = {
            "id": "chatcmpl-123",
            "choices": [{"message": {"role": "assistant", "content": "Hello world"}}],
        }
        result = transform_response(response)

        assert result == response

    def test_passes_through_when_no_content(self):
        response = {
            "id": "chatcmpl-123",
            "choices": [{"message": {"role": "assistant", "content": ""}}],
        }
        result = transform_response(response)

        assert result == response

    def test_passes_through_when_no_choices(self):
        response = {"id": "chatcmpl-123", "choices": []}
        result = transform_response(response)

        assert result == response
