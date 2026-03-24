# Task: Qwen3 OpenAI-Proxy Implementation

## Problem Statement

The llama.cpp server with Qwen3 models (e.g., `qwen3.5-35b-a3b`) outputs responses in a non-OpenAI-compatible format that includes:

1. **XML Tool Calls** - Tool calls are embedded as XML within the content field instead of using the structured `tool_calls` array:
   ```xml
   <call:get_weather>
     <parameter:location>Paris</parameter:location>
   </call:get_weather>
   ```

2. **Thinking Blocks** - Reasoning content is embedded inline with `<think>...</think>` markers:
   ```
   <think>
   User wants weather for Paris. I should use get_weather.
  </think>
   ```

3. **Streaming Fragmentation** - When streaming, XML tags and thinking blocks arrive in fragments, potentially breaking client-side parsing.

### Expected vs Actual Behavior

| Feature | OpenAI Expectation | Qwen3 Reality |
|---------|-------------------|---------------|
| Tool Calls | `message.tool_calls` array | XML in `message.content` |
| Reasoning | Hidden or `reasoning_content` field | Inline `<think>...</think>` tags |
| Streaming | Clean chunks | Tag fragments in tokens |

## Solution

Implement a proxy that sits between OpenAI-compatible clients and the llama.cpp server to:

1. **Extract XML tool calls** from content and convert them to OpenAI's `tool_calls` array format
2. **Strip thinking blocks** and preserve reasoning in a `reasoning_content` field
3. **Handle streaming** with a state machine that safely parses partial tags across chunks

### Architecture

```
Client (OpenAI SDK) 
    ↓
Proxy (FastAPI)
    ↓
llama.cpp Server (CUDA)
```

### Key Components

| Component | Responsibility |
|-----------|----------------|
| `Qwen3Adapter` | Handles Qwen3's `<call:...><parameter:...>` format |
| `DefaultAdapter` | Handles existing `qrt<tool...>` format for backward compatibility |
| Model Detection | Automatically selects adapter based on model name pattern |
| Streaming Parser | State machine for parsing XML in SSE streams |

## Implementation

### Files Modified/Created

| File | Purpose |
|------|---------|
| `proxy/models.py` | Added `Qwen3Adapter`, `ModelInfo`, `Qwen3StreamingParser` |
| `proxy/main.py` | Updated model detection, removed `TARGET_MODEL` dependency |
| `proxy/tests/test_qwen3_live.py` | Live tests against qwen3.5-9b/35b-a3b models |

### API Endpoints

| Endpoint | Behavior |
|----------|----------|
| `GET /health` | Health check (no auth required) |
| `GET /v1/models` | Fetch models from upstream server |
| `POST /v1/chat/completions` | Transform responses using appropriate adapter |
| `POST /v1/completions` | Pass-through (no transformation) |
| `POST /v1/embeddings` | Pass-through (no transformation) |

### Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `TARGET_HOST` | `server:8080` | Upstream llama.cpp server address |
| `PROXY_PORT` | `8000` | Proxy listening port |
| `PROXY_API_KEY` | *none* | Single API key for authentication |
| `PROXY_API_FILE` | *none* | File with newline-separated API keys |
| `MODEL_CACHE_TTL` | `60` | Model detection cache TTL (seconds) |

## Testing

Run all tests:
```bash
cd proxy
. .venv/bin/activate
pytest -v tests/
```

Run live tests against running models:
```bash
pytest -v tests/test_qwen3_live.py
```

## Verification

The proxy has been tested and verified to be OpenAI compatible with:
- `qwen3.5-9b` model (loaded on server)
- `qwen3.5-35b-a3b` model (loaded on server)

All responses conform to the OpenAI Chat Completions API schema.
