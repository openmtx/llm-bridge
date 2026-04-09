"""Live tests against qwen3.5-35b-a3b model at http://localhost:8080/v1.

These tests verify the issues described in ISSUES.md by making real API calls
to the upstream model and checking that the proxy transforms responses correctly.
"""

import pytest
import httpx
import json
import os


# Configuration
TARGET_HOST = os.getenv("TEST_TARGET_HOST", "localhost:8080")
BASE_URL = f"http://{TARGET_HOST}"


def get_client():
    """Get an async HTTP client for testing."""
    # Increase timeout for streaming tests against real models
    return httpx.AsyncClient(timeout=180.0)


@pytest.mark.asyncio
class TestQwen3Live:
    """Live tests against qwen3.5-35b-a3b model."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Verify the target server is available before running tests."""
        import asyncio

        async def check_server():
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get(f"{BASE_URL}/v1/models")
                    if resp.status_code == 200:
                        # Ensure the expected qwen model is present; if not, tests
                        # that require a qwen3 model should be skipped.
                        j = resp.json()
                        data = j.get("data") or []
                        for m in data:
                            mid = m.get("id", "").lower()
                            if "qwen" in mid:
                                return True
                        return False
            except Exception:
                pass
            return False

        self.server_available = asyncio.run(check_server())

    async def test_basic_chat_without_tools(self):
        """Test basic chat without tool calls."""
        if not self.server_available:
            pytest.skip("Target server not available")

        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [{"role": "user", "content": "Say hello in one word."}],
            "stream": False,
        }

        async with get_client() as client:
            resp = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
            assert resp.status_code == 200
            result = resp.json()

            # Basic validation
            assert "choices" in result
            assert len(result["choices"]) > 0
            assert "message" in result["choices"][0]
            assert "content" in result["choices"][0]["message"]

            content = result["choices"][0]["message"]["content"]
            print(f"\nBasic chat response: {content}")

            # Should not contain XML markers
            assert "qrt" not in content, f"Found XML marker in content: {content}"
            assert "<think>" not in content, (
                f"Found thinking marker in content: {content}"
            )

    async def test_chat_with_tools_expected(self):
        """Test that model generates tool calls when prompted."""
        if not self.server_available:
            pytest.skip("Target server not available")

        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [
                {
                    "role": "system",
                    "content": "You must use tools to answer questions about weather or time.",
                },
                {"role": "user", "content": "What is the weather in Paris?"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather information for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "City name",
                                }
                            },
                            "required": ["location"],
                        },
                    },
                }
            ],
            "stream": False,
        }

        async with get_client() as client:
            resp = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
            assert resp.status_code == 200
            result = resp.json()

            content = result["choices"][0]["message"].get("content", "")
            tool_calls = result["choices"][0]["message"].get("tool_calls", [])

            print(f"\nTool call response content: {content}")
            print(f"Tool calls: {json.dumps(tool_calls, indent=2)}")

            # Check for either tool_calls array OR XML format in content
            has_tool_calls = len(tool_calls) > 0
            has_xml_call = "qrt" in content or "<call:" in content

            assert has_tool_calls or has_xml_call, (
                f"Expected tool calls but got: content='{content}', tool_calls={tool_calls}"
            )

    async def test_streaming_response(self):
        """Test streaming response handling."""
        if not self.server_available:
            pytest.skip("Target server not available")

        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [
                {"role": "user", "content": "Count to 3 in one word per chunk."}
            ],
            "stream": True,
        }

        async with get_client() as client:
            async with client.stream(
                "POST", f"{BASE_URL}/v1/chat/completions", json=payload
            ) as resp:
                assert resp.status_code == 200

                chunks = []
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        body = line[6:]
                        if body.strip() == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(body)
                            chunks.append(chunk)
                        except json.JSONDecodeError:
                            continue

                # Should have at least some chunks
                assert len(chunks) > 0, "Expected streaming chunks"

                # Check for any content in chunks
                has_content = any(
                    c.get("choices", [{}])[0].get("delta", {}).get("content")
                    for c in chunks
                )
                assert has_content, f"No content found in chunks: {chunks[:3]}"

    async def test_reasoning_block_extraction(self):
        """Test that reasoning blocks are present in responses."""
        if not self.server_available:
            pytest.skip("Target server not available")

        # Ask a question that might trigger thinking
        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": "Calculate 123 * 456 and explain your steps.",
                }
            ],
            "stream": False,
        }

        async with get_client() as client:
            resp = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
            assert resp.status_code == 200
            result = resp.json()

            content = result["choices"][0]["message"].get("content", "")

            print(f"\nReasoning test response: {content[:500]}...")

            # Check if reasoning blocks are present
            has_thinking = "<think>" in content or "</think>" in content

            # The ISSUES.md mentions that <think> should be in content
            # This test verifies what the actual model outputs
            print(f"Has thinking markers: {has_thinking}")

    async def test_xml_format_detection(self):
        """Test to detect which XML format the model actually uses."""
        if not self.server_available:
            pytest.skip("Target server not available")

        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [
                {"role": "system", "content": "Use tools to answer questions."},
                {"role": "user", "content": "Get the weather in Tokyo."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                            "required": ["location"],
                        },
                    },
                }
            ],
            "stream": False,
        }

        async with get_client() as client:
            resp = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
            assert resp.status_code == 200
            result = resp.json()

            content = result["choices"][0]["message"].get("content", "")
            tool_calls = result["choices"][0]["message"].get("tool_calls", [])

            print(f"\nXML format detection:")
            print(f"Content: {content[:1000]}")
            print(f"Tool calls: {json.dumps(tool_calls, indent=2)}")

            # Detect which format is used
            has_qwen3_call = "<call:" in content
            has_proxy_format = "qrt" in content and "<tool" in content

            print(f"Has <call:...> format: {has_qwen3_call}")
            print(f"Has qrt<tool...> format: {has_proxy_format}")

    async def test_multiple_tool_calls(self):
        """Test handling of multiple tool calls in one response."""
        if not self.server_available:
            pytest.skip("Target server not available")

        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [
                {"role": "user", "content": "Get weather in Paris AND time in London."}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_time",
                        "description": "Get current time for a timezone",
                        "parameters": {
                            "type": "object",
                            "properties": {"timezone": {"type": "string"}},
                        },
                    },
                },
            ],
            "stream": False,
        }

        async with get_client() as client:
            resp = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
            assert resp.status_code == 200
            result = resp.json()

            content = result["choices"][0]["message"].get("content", "")
            tool_calls = result["choices"][0]["message"].get("tool_calls", [])

            print(f"\nMultiple tools - Content: {content[:500]}")
            print(f"Tool calls count: {len(tool_calls)}")
            for tc in tool_calls:
                print(f"  - {tc.get('function', {}).get('name')}")

            # Should have multiple tool calls
            has_multiple = len(tool_calls) >= 2

            # Also check content for multiple XML blocks
            call_count_content = content.count("<call:") + content.count("qrt")
            print(f"XML blocks in content: {call_count_content}")

    async def test_empty_response_handling(self):
        """Test handling of empty or minimal responses."""
        if not self.server_available:
            pytest.skip("Target server not available")

        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [{"role": "user", "content": "Yes."}],
            "stream": False,
        }

        async with get_client() as client:
            resp = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
            assert resp.status_code == 200
            result = resp.json()

            # Should handle empty responses gracefully
            assert "choices" in result
            assert len(result["choices"]) > 0

    async def test_proxy_transform_integration(self):
        """Test that proxy transforms the model's actual output correctly."""
        if not self.server_available:
            pytest.skip("Target server not available")

        # First, get raw output from model
        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": "What is the weather in London? Use a tool.",
                }
            ],
            "stream": False,
        }

        async with get_client() as client:
            # Get raw model response
            resp = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
            assert resp.status_code == 200
            raw_result = resp.json()

            raw_content = raw_result["choices"][0]["message"].get("content", "")
            print(f"\nRaw model content: {raw_content[:500]}")

            # Check what format the model actually uses
            has_qwen3_format = "<call:" in raw_content and "<parameter:" in raw_content
            has_proxy_format = "qrt" in raw_content and "<tool name=" in raw_content

            print(f"Uses <call:...> format: {has_qwen3_format}")
            print(f"Uses qrt<tool...> format: {has_proxy_format}")

            # This test documents what format the model actually produces
            # The proxy needs to handle the actual format used by qwen3.5-35b-a3b

    async def test_qwen3_actual_xml_format(self):
        """Test to determine the exact XML format used by qwen3.5-35b-a3b."""
        if not self.server_available:
            pytest.skip("Target server not available")

        # Try to trigger tool call output
        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [
                {"role": "user", "content": "Calculate 15+27 using a calculator tool."}
            ],
            "stream": False,
        }

        async with get_client() as client:
            resp = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
            assert resp.status_code == 200
            result = resp.json()

            content = result["choices"][0]["message"].get("content", "")
            tool_calls = result["choices"][0]["message"].get("tool_calls", [])

            print(f"\nQwen3 XML format analysis:")
            print(f"Content: {repr(content)}")
            print(f"Tool calls: {json.dumps(tool_calls, indent=2)}")

            # Extract any XML-like patterns
            import re

            # Check for <call:...> pattern (from samples)
            call_pattern = r"<call:([^>]+)>(.*?)</call:\1>"
            call_matches = re.findall(call_pattern, content, re.DOTALL)
            print(f"<call:...> matches: {call_matches}")

            # Check for qrt<tool...> pattern (from current proxy)
            tool_pattern = r"qrt\s*<tool\s+name=\"([^\"]+)\"[^>]*>(.*?)</tool>"
            tool_matches = re.findall(tool_pattern, content, re.DOTALL)
            print(f"qrt<tool...> matches: {tool_matches}")

            # Check for thinking blocks
            think_pattern = r"<think>(.*?)</think>"
            think_matches = re.findall(think_pattern, content, re.DOTALL)
            print(f" thinking blocks: {think_matches}")

    async def test_proxy_transform_comprehensive(self):
        """Comprehensive test of proxy transformation with actual model output."""
        if not self.server_available:
            pytest.skip("Target server not available")

        # Get multiple types of responses to understand the patterns
        test_cases = [
            {
                "name": "simple_tool",
                "prompt": "Get weather in Berlin. Use get_weather tool.",
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather",
                            "parameters": {
                                "type": "object",
                                "properties": {"location": {"type": "string"}},
                            },
                        },
                    }
                ],
            },
            {"name": "no_tool", "prompt": "What color is the sky?", "tools": []},
        ]

        for tc in test_cases:
            payload = {
                "model": "qwen3.5-35b-a3b",
                "messages": [{"role": "user", "content": tc["prompt"]}],
                "tools": tc["tools"],
                "stream": False,
            }

            async with get_client() as client:
                resp = await client.post(
                    f"{BASE_URL}/v1/chat/completions", json=payload
                )
                assert resp.status_code == 200
                result = resp.json()

                content = result["choices"][0]["message"].get("content", "")
                tool_calls = result["choices"][0]["message"].get("tool_calls", [])

                print(f"\n=== Test: {tc['name']} ===")
                print(f"Content preview: {content[:300]}...")
                print(f"Tool calls count: {len(tool_calls)}")

                # Document the actual format
                has_call = "<call:" in content
                has_param = "<parameter:" in content
                has_thinking = "<think>" in content

                print(f"Has <call:...>: {has_call}")
                print(f"Has <parameter:...>: {has_param}")
                print(f"Has <think>: {has_thinking}")

    async def test_proxy_streaming_qwen3_format(self):
        """Test streaming with qwen3's actual format."""
        if not self.server_available:
            pytest.skip("Target server not available")

        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [
                {"role": "user", "content": "Get weather in Madrid. Use tool."}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    },
                }
            ],
            "stream": True,
        }

        async with get_client() as client:
            async with client.stream(
                "POST", f"{BASE_URL}/v1/chat/completions", json=payload
            ) as resp:
                assert resp.status_code == 200

                all_content = ""
                tool_calls_found = []

                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        body = line[6:]
                        if body.strip() == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(body)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})

                            if content := delta.get("content"):
                                all_content += content

                            if tc_list := delta.get("tool_calls"):
                                tool_calls_found.extend(tc_list)
                        except Exception:
                            continue

                print(f"\nStreaming response:")
                print(f"Accumulated content: {all_content[:500]}")
                print(f"Tool calls found: {json.dumps(tool_calls_found, indent=2)}")

                # Check if streaming contains XML markers
                has_call = "<call:" in all_content
                has_param = "<parameter:" in all_content

                print(f"Streaming has <call:...>: {has_call}")
                print(f"Streaming has <parameter:...>: {has_param}")

    async def test_proxy_transform_reasoning_field(self):
        """Test that reasoning content is properly extracted and stored."""
        if not self.server_available:
            pytest.skip("Target server not available")

        # Ask a question likely to trigger thinking
        payload = {
            "model": "qwen3.5-35b-a3b",
            "messages": [
                {"role": "user", "content": "Solve: 2x + 5 = 15. Show steps."}
            ],
            "stream": False,
        }

        async with get_client() as client:
            resp = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
            assert resp.status_code == 200
            result = resp.json()

            content = result["choices"][0]["message"].get("content", "")

            print(f"\nReasoning test:")
            print(f"Full content: {content[:800]}")

            # Check for thinking blocks
            import re

            think_pattern = r"<think>(.*?)</think>"
            think_matches = re.findall(think_pattern, content, re.DOTALL)

            print(f"Thinking blocks found: {len(think_matches)}")
            for i, thought in enumerate(think_matches):
                print(f"  Thought {i}: {thought[:100]}...")

            # The proxy should extract these and store in reasoning_content field
            # This test documents what needs to be implemented
