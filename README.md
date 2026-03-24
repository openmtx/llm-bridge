# Llama.cpp OpenAI-Compatible Proxy

A proxy server that translates Qwen3's non-standard tool-calling format into OpenAI-compatible responses.

## Quick Start

### Prerequisites

- Python 3.12+
- Docker and Docker Compose (optional)

### Running the Proxy

#### With Docker Compose

```bash
cd /home/kzhao/Docker/docker-llamacpp-cuda
docker-compose up -d
```

The proxy will be available at `http://localhost:8000`.

#### Locally

```bash
cd proxy
./scripts/setup_venv.sh
. .venv/bin/activate
python main.py
```

The proxy listens on port 8000 by default.

## Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `TARGET_HOST` | `server:8080` | Upstream llama.cpp server address |
| `PROXY_PORT` | `8000` | Proxy listening port |
| `PROXY_API_KEY` | *none* | Single API key for authentication |
| `PROXY_API_FILE` | *none* | File with newline-separated API keys |
| `MODEL_CACHE_TTL` | `60` | Model detection cache TTL (seconds) |

### API Key Configuration

API keys can be configured via environment variable:

```bash
PROXY_API_KEY=sk-your-api-key-here
```

Or via file (one key per line):

```bash
PROXY_API_FILE=/path/to/api_keys.txt
```

## Usage

### Basic Chat Completion

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": false
  }'
```

### Streaming

```bash
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

### Tool Calling

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b",
    "messages": [{"role": "user", "content": "Get weather in Paris"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get weather for a location",
        "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}
      }
    }]
  }'
```

## Python SDK Example

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="sk-your-api-key"
)

response = client.chat.completions.create(
    model="qwen3.5-9b",
    messages=[
        {"role": "user", "content": "What is the weather in Paris?"}
    ],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a location",
            "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}
        }
    }]
)

print(response.choices[0].message.content)
print(response.choices[0].message.tool_calls)
```

## Implementation

### Architecture

```
Client (OpenAI SDK)
    ↓
Proxy (FastAPI) ← API Key Auth, Model Detection
    ↓
llama.cpp Server (CUDA)
```

### Components

- **Qwen3Adapter**: Handles Qwen3's XML tool call format
- **DefaultAdapter**: Handles standard OpenAI format
- **Model Detection**: Automatic adapter selection based on model name
- **Streaming Parser**: State machine for safe tag parsing

### Code Structure

```
proxy/
├── main.py              # FastAPI app, routing, middleware
├── models.py            # Model adapters and detection
├── transform.py         # Response transformation logic
├── streaming.py         # Streaming parser state machine
├── utils.py             # Shared utilities
├── tests/               # Test suite
│   ├── test_transform.py
│   ├── test_streaming.py
│   ├── test_stream_and_transform.py
│   ├── test_integration.py
│   └── test_qwen3_live.py
├── scripts/
│   └── setup_venv.sh
└── Dockerfile
```

## Testing

### Unit Tests

```bash
cd proxy
. .venv/bin/activate
pytest -v tests/
```

All 57 unit tests pass.

### Live Tests

Live tests require a running llama.cpp server with Qwen3 models:

```bash
pytest -v tests/test_qwen3_live.py
```

12 live tests verify:
- XML format detection
- Reasoning block extraction
- Streaming behavior
- OpenAI compatibility

## Documentation

| Document | Description |
|----------|-------------|
| [TASK.md](./TASK.md) | Problem statement and solution overview |
| [DESIGN.md](./DESIGN.md) | Detailed technical design |
| [IMPLEMENTATION.md](./IMPLEMENTATION.md) | Implementation details |

## Model Support

The proxy automatically detects and handles different model formats:

| Model | Format | Adapter |
|-------|--------|---------|
| `qwen3.5-9b` | `<call:...><parameter:...>` | Qwen3Adapter |
| `qwen3.5-35b-a3b` | `<call:...><parameter:...>` | Qwen3Adapter |
| Other models | Default format | DefaultAdapter |

## Development

### Setup

```bash
cd proxy
./scripts/setup_venv.sh
. .venv/bin/activate
```

### Running Tests

```bash
pytest -v tests/
```

## License

MIT
