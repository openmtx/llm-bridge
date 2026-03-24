import re


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks from text.

    Uses a DOTALL regex to remove any think blocks, matching the other
    implementations in the repo.
    """
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)


def escape_sse(s: str) -> str:
    """Escape characters for inclusion in a quoted JSON string (if needed).

    This is a utility kept for compatibility with older code paths and tests.
    Prefer emitting JSON via json.dumps instead of manual escaping.
    """
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )
