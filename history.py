import sqlite3
import json
import uuid
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from typing import Any, Optional
import os

DB_PATH = Path(os.getenv("LOG_DB_PATH", "/app/logs/conversations.db"))


def init_db():
    """Create tables if they don't exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                model TEXT,
                model_detected TEXT,
                adapter_used TEXT,
                endpoint TEXT,
                is_streaming INTEGER,
                request_body TEXT,
                status TEXT,
                error_message TEXT,
                duration_ms REAL
            );
            
            CREATE TABLE IF NOT EXISTS responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                is_streaming INTEGER,
                chunk_index INTEGER,
                raw_delta TEXT,
                transformed_delta TEXT,
                tool_calls_detail TEXT,
                has_tool_calls INTEGER,
                has_reasoning_content INTEGER,
                event_type TEXT,
                FOREIGN KEY (request_id) REFERENCES requests(id)
            );
            
            CREATE TABLE IF NOT EXISTS tool_calls_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL,
                message_index INTEGER,
                tool_call_id TEXT,
                tool_name TEXT,
                arguments TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (request_id) REFERENCES requests(id)
            );
            
            CREATE INDEX IF NOT EXISTS idx_responses_request 
                ON responses(request_id);
            CREATE INDEX IF NOT EXISTS idx_requests_created 
                ON requests(created_at);
            CREATE INDEX IF NOT EXISTS idx_requests_model 
                ON requests(model);
            
            CREATE INDEX IF NOT EXISTS idx_tool_calls_request 
                ON tool_calls_log(request_id);
        """)


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def log_request(
    request_id: str,
    payload: dict,
    headers: dict,
    is_streaming: bool,
    endpoint: str = "/v1/chat/completions",
):
    """Log incoming request."""
    created_at = datetime.utcnow().isoformat()
    model = payload.get("model")
    request_body = json.dumps(_sanitize_payload(payload))

    with get_connection() as conn:
        conn.execute(
            """INSERT INTO requests (id, created_at, model, endpoint, is_streaming, request_body, status)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                request_id,
                created_at,
                model,
                endpoint,
                1 if is_streaming else 0,
                request_body,
                "started",
            ),
        )


def log_model_detection(
    request_id: str, model: Optional[str], adapter_name: str, detection_method: str
):
    """Log model detection result."""
    with get_connection() as conn:
        conn.execute(
            """UPDATE requests SET model_detected = ?, adapter_used = ? WHERE id = ?""",
            (model, adapter_name, request_id),
        )


def log_response(
    request_id: str,
    response: dict,
    is_streaming: bool,
    transform_time_ms: Optional[float] = None,
):
    """Log non-streaming response."""
    created_at = datetime.utcnow().isoformat()
    msg = response.get("choices", [{}])[0].get("message", {})
    has_tool_calls = bool(msg.get("tool_calls"))
    has_reasoning = bool(msg.get("reasoning_content"))
    transformed = json.dumps(msg)

    # Extract tool_calls details if present
    tool_calls_detail = None
    if has_tool_calls:
        tool_calls = msg.get("tool_calls", [])
        if isinstance(tool_calls, list):
            tool_calls_detail = json.dumps(tool_calls)

    with get_connection() as conn:
        conn.execute(
            """INSERT INTO responses (request_id, created_at, is_streaming, transformed_delta, tool_calls_detail, has_tool_calls, has_reasoning_content)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                request_id,
                created_at,
                1 if is_streaming else 0,
                transformed,
                tool_calls_detail,
                1 if has_tool_calls else 0,
                1 if has_reasoning else 0,
            ),
        )
        conn.execute(
            """UPDATE requests SET status = 'completed', duration_ms = ? WHERE id = ?""",
            (transform_time_ms, request_id),
        )


def log_streaming_chunk(
    request_id: str, chunk_index: int, raw_delta: dict, transformed_delta: dict
):
    """Log streaming chunk."""
    created_at = datetime.utcnow().isoformat()
    has_tool_calls = bool(transformed_delta.get("tool_calls"))
    has_reasoning = bool(transformed_delta.get("reasoning_content"))

    # Extract tool_calls details
    tool_calls_detail = None
    if has_tool_calls:
        tc = transformed_delta.get("tool_calls", [])
        if isinstance(tc, list):
            tool_calls_detail = json.dumps(tc)

    with get_connection() as conn:
        conn.execute(
            """INSERT INTO responses (request_id, created_at, is_streaming, chunk_index, raw_delta, transformed_delta, tool_calls_detail, has_tool_calls, has_reasoning_content)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                request_id,
                created_at,
                1,
                chunk_index,
                json.dumps(raw_delta),
                json.dumps(transformed_delta),
                tool_calls_detail,
                1 if has_tool_calls else 0,
                1 if has_reasoning else 0,
            ),
        )


def log_streaming_event(
    request_id: str, event_type: str, data: Any, chunk_index: Optional[int] = None
):
    """Log key streaming events (detection, errors, etc.)."""
    created_at = datetime.utcnow().isoformat()

    # Also log tool_calls detail if this is a tool_call event
    tool_calls_detail = None
    if event_type == "tool_call_detected" and isinstance(data, dict):
        if "tool_calls" in data:
            tool_calls_detail = json.dumps(data["tool_calls"])

    with get_connection() as conn:
        conn.execute(
            """INSERT INTO responses (request_id, created_at, is_streaming, chunk_index, transformed_delta, tool_calls_detail, event_type)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                request_id,
                created_at,
                1,
                chunk_index,
                json.dumps({"event": event_type, "data": data}),
                tool_calls_detail,
                event_type,
            ),
        )


def log_request_tool_calls(request_id: str, messages: list, message_index: int):
    """Log tool_calls from request messages for debugging."""
    created_at = datetime.utcnow().isoformat()

    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            continue

        # Handle both list and string formats
        if isinstance(tool_calls, str):
            # Already a JSON string - log as-is
            tc_list = (
                json.loads(tool_calls)
                if tool_calls.startswith("[")
                else [{"raw": tool_calls}]
            )
        elif isinstance(tool_calls, list):
            tc_list = tool_calls
        else:
            continue

        for tc in tc_list:
            tool_call_id = tc.get("id", "")
            func = tc.get("function", {})
            tool_name = func.get("name", "")
            arguments = func.get("arguments", "{}")

            # If arguments is a string, try to parse it
            if isinstance(arguments, str):
                try:
                    arguments = json.dumps(json.loads(arguments))
                except:
                    pass  # Keep as string

            with get_connection() as conn:
                conn.execute(
                    """INSERT INTO tool_calls_log (request_id, message_index, tool_call_id, tool_name, arguments, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        request_id,
                        message_index,
                        tool_call_id,
                        tool_name,
                        arguments,
                        created_at,
                    ),
                )


def log_error(request_id: str, error_message: str, error_type: str = "error"):
    """Log error during request processing."""
    with get_connection() as conn:
        conn.execute(
            """UPDATE requests SET status = ?, error_message = ? WHERE id = ?""",
            (error_type, error_message, request_id),
        )


def log_completion(request_id: str, duration_ms: float, status: str = "completed"):
    """Log request completion."""
    with get_connection() as conn:
        conn.execute(
            """UPDATE requests SET status = ?, duration_ms = ? WHERE id = ?""",
            (status, duration_ms, request_id),
        )


def _sanitize_payload(payload: dict) -> dict:
    """Remove sensitive data from payload."""
    sanitized = payload.copy()
    if "messages" in sanitized:
        sanitized["messages"] = [_sanitize_message(m) for m in sanitized["messages"]]
    if "tools" in sanitized:
        sanitized["tools"] = f"[{len(sanitized['tools'])} tools]"  # Just count
    if "api_key" in sanitized:
        sanitized["api_key"] = "[redacted]"
    return sanitized


def _sanitize_message(msg: dict) -> dict:
    """Sanitize a single message."""
    sanitized = msg.copy()
    # Truncate long content
    if "content" in sanitized and isinstance(sanitized["content"], str):
        content = sanitized["content"]
        if len(content) > 1000:
            sanitized["content"] = content[:1000] + "... [truncated]"
    # Truncate tool calls
    if "tool_calls" in sanitized:
        tc = sanitized["tool_calls"]
        if isinstance(tc, list):
            sanitized["tool_calls"] = f"[{len(tc)} tool_calls]"
    return sanitized
