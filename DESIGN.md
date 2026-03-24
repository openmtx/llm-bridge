# Design: Qwen3 OpenAI-Proxy

## Overview

This document provides a detailed technical design of the proxy that translates Qwen3's non-standard output format into OpenAI-compatible responses.

## Problem Domain

### Qwen3 Output Format

Qwen3 models emit responses with two non-standard patterns:

1. **XML Tool Call Format**
   ```xml
   <call:get_weather>
     <parameter:location>Paris</parameter:location>
     <parameter:units>celsius</parameter:units>
   </call:get_weather>
   ```

2. **Thinking Block Format**
   ```
   </think>
   Reasoning process here...
  </think>
   ```

### OpenAI API Expectations

```json
{
  "message": {
    "content": "The weather in Paris is sunny.",
    "reasoning_content": "I need to use the get_weather tool...",
    "tool_calls": [
      {
        "id": "call_abc123",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"location\": \"Paris\", \"units\": \"celsius\"}"
        }
      }
    ]
  }
}
```

## Architecture

### Component Diagram

```
┌─────────────────┐
│   FastAPI App   │
├─────────────────┤
│  API Key Auth   │
│  Model Detection│
│  Adapter Select │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌────────┐ ┌──────────┐
│Adapter │ │  Upstream│
│Selector│ │  Server  │
└────┬───┘ └────┬─────┘
     │          │
     └────┬─────┘
          ▼
    ┌──────────────┐
    │ Response     │
    │ Transformer  │
    └──────────────┘
```

### Data Flow

1. **Request Arrival**
   - Client sends OpenAI-compatible request to proxy
   - Proxy validates API key (if configured)

2. **Model Detection**
   ```
   Priority Order:
   1. payload.model (highest priority)
   2. x-model / openai-model header
   3. Cached detection (per Authorization token, TTL)
   4. Upstream /v1/models endpoint
   5. Fallback: None (use default adapter)
   ```

3. **Adapter Selection**
   - Models with "qwen" or "qwq" in name → `Qwen3Adapter`
   - All other models → `DefaultAdapter`

4. **Response Transformation**

   **Non-Streaming:**
   ```
   Raw Response → Extract Reasoning → Extract Tool Calls → Clean Content → Return
   ```

   **Streaming:**
   ```
   SSE Stream → Parse Chunks → State Machine → Transform → Forward
   ```

## Component Details

### ModelAdapter Interface

```python
class ModelAdapter:
    name: str = "default"
    
    async def transform_response(response: dict) -> dict:
        """Transform non-streaming response."""
        raise NotImplementedError
    
    async def stream_and_transform(...) -> AsyncGenerator[str, None]:
        """Yield transformed SSE chunks."""
        raise NotImplementedError
```

### Qwen3Adapter Implementation

#### XML Parsing

```python
TOOL_CALL_PATTERN = re.compile(
    r'<call:(?P<name>.*?)>(?P<args_xml>.*?)</call:\1>',
    re.DOTALL
)
PARAM_PATTERN = re.compile(
    r'<parameter:(?P<key>.*?)>(?P<val>.*?)</parameter:\1>',
    re.DOTALL
)
```

#### Reasoning Extraction

```python
THINK_PATTERN = re.compile(r'<think>(.*?)</think>', re.DOTALL)
```

#### Response Transformation Steps

1. Extract `<think>...</think>` blocks → store in `reasoning_content`
2. Extract `<call:...>` blocks → build `tool_calls` array
3. Remove XML from content string
4. Return transformed response

### Qwen3StreamingParser

#### State Machine

```
TEXT → ( Found "<think>" ) → THINKING
TEXT → ( Found "<call:" ) → TOOL_CALL
THINKING → ( Found "</think>" ) → TEXT
TOOL_CALL → ( Found "</call:name>" ) → TEXT
```

#### Buffer Management

- Maintains a character-level buffer
- Processes input character by character
- Handles partial tags across chunks
- Flushes buffered text when complete tags are found

### Model Detection

```python
def get_adapter_for_model(model_name: str | None) -> ModelAdapter:
    if not model_name:
        return _DEFAULT_ADAPTER
    
    # Exact match
    if model_name in _ADAPTER_REGISTRY:
        return _ADAPTER_REGISTRY[model_name]
    
    # Case-insensitive match
    for key, adapter in _ADAPTER_REGISTRY.items():
        if key.lower() == model_name.lower():
            return adapter
    
    # Pattern matching
    if "qwen" in model_name.lower() or "qwq" in model_name.lower():
        return _ADAPTER_REGISTRY.get("qwen3", _DEFAULT_ADAPTER)
    
    return _DEFAULT_ADAPTER
```

## API Endpoints

### GET /health

```json
{
  "status": "healthy",
  "proxy_version": "1.0.0"
}
```

### GET /v1/models

Returns models from upstream server. Falls back to empty list if unavailable.

### POST /v1/chat/completions

**Request:**
```json
{
  "model": "qwen3.5-9b",
  "messages": [...],
  "tools": [...],
  "stream": true/false
}
```

**Response (Non-Streaming):**
```json
{
  "id": "chatcmpl-xxx",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "qwen3.5-9b",
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "...",
      "reasoning_content": "...",
      "tool_calls": [...]
    },
    "finish_reason": "stop"
  }],
  "usage": {...}
}
```

**Response (Streaming):**
```
data: {"choices":[{"delta":{"role":"assistant","content":null}}]}
data: {"choices":[{"delta":{"reasoning_content":"Thinking..."}}]}
data: {"choices":[{"delta":{"tool_calls":[...]}}]}
data: [DONE]
```

### POST /v1/completions & POST /v1/embeddings

Pass-through endpoints (no transformation).

## Error Handling

| Scenario | Response |
|----------|----------|
| Missing API key | 401 Unauthorized |
| Invalid API key | 401 Unauthorized |
| Upstream unavailable | 502 Bad Gateway |
| Invalid request body | 400 Bad Request |

## Performance Considerations

- **HTTP Keep-Alive**: Shared `httpx.AsyncClient` for upstream connections
- **Model Detection Cache**: TTL-based caching (default 60s) per Authorization token
- **Streaming**: Character-level parsing for safe tag boundary handling
- **Memory**: Per-request state (~1KB for parser buffer)

## Security

- API keys stored in environment variables or files (not committed)
- Constant-time comparison to prevent timing attacks
- No logging of sensitive data
- Timeout protection on upstream requests (600s)

## Testing Strategy

### Unit Tests (57 tests)
- Response transformation logic
- Streaming parser state machine
- Tool call extraction
- Edge cases and error handling

### Live Tests (12 tests)
- Actual model output verification
- Format detection (`<call:...>` vs `qrt<tool...>`)
- Reasoning block presence
- Streaming behavior with real model

## Future Enhancements

1. **Multiple Model Support**: Load multiple models dynamically
2. **Rate Limiting**: Add middleware for request throttling
3. **Metrics**: Prometheus endpoint for observability
4. **Caching**: Redis cache for model detection across instances
5. **Plugin System**: External adapter registration
