"""Best-effort repair of malformed JSON from LLM output.

LLMs frequently produce almost-valid JSON with predictable errors:
trailing commas, single quotes, unquoted keys, truncated output,
JS-style comments. This module fixes the common cases before parsing.
"""

from __future__ import annotations

import json
import re


def repair_json_string(text: str) -> str:
    """Apply heuristic fixes to a JSON-ish string. Returns cleaned text."""
    # Remove JS-style single-line comments
    text = re.sub(r'//[^\n]*', '', text)
    # Remove JS-style block comments
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)

    # Replace single quotes around keys/values with double quotes
    # (only if they look like JSON structure, not inside strings)
    text = re.sub(r"(?<=[\[{,:\s])'([^']*)'(?=[\]},:.\s])", r'"\1"', text)

    # Remove trailing commas before } or ]
    text = re.sub(r',\s*([}\]])', r'\1', text)

    # Fix unquoted keys: { key: ... } -> { "key": ... }
    text = re.sub(r'(?<=[{,])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r' "\1":', text)

    # If the JSON is truncated (no closing }), try to close it
    open_braces = text.count('{') - text.count('}')
    open_brackets = text.count('[') - text.count(']')
    if open_braces > 0 or open_brackets > 0:
        # Trim back to last complete value (after last comma or colon + value)
        # Then close all open brackets/braces
        # First, strip any trailing partial value (incomplete string, etc.)
        text = re.sub(r',\s*"[^"]*$', '', text)  # trailing incomplete key
        text = re.sub(r',\s*$', '', text)  # trailing comma
        text = text.rstrip()
        text += ']' * max(0, open_brackets) + '}' * max(0, open_braces)

    return text


def parse_llm_json(text: str) -> dict:
    """Extract and parse JSON from LLM output with repair fallback.

    1. Strip markdown fences if present.
    2. Find the outermost {...} block.
    3. Try strict parse.
    4. On failure, apply repairs and retry.
    """
    text = text.strip()

    # Strip markdown fences
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    # Find outermost JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        # Last resort: maybe the model output JSON without braces
        # or the output was truncated before closing
        brace_start = text.find('{')
        if brace_start >= 0:
            fragment = text[brace_start:]
            repaired = repair_json_string(fragment)
            return json.loads(repaired)
        raise ValueError("No JSON object found in text")

    raw = match.group(0)

    # Try strict parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Try with repairs
    repaired = repair_json_string(raw)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON repair failed: {exc}") from exc
