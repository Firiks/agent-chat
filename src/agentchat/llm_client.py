"""Shared openai-SDK helpers: a LiteLLM-backed client and response text extraction."""

import httpx
from openai import AsyncOpenAI

from agentchat.config import get_settings
from agentchat.constants import MODEL_TIMEOUT_SECONDS
from agentchat.errors import AppError


def create_openai_client(gateway_key: str | None, timeout: int = MODEL_TIMEOUT_SECONDS) -> AsyncOpenAI:
    """An openai client on the LiteLLM proxy /v1 with one user's virtual key."""
    if not gateway_key:
        raise AppError("No LiteLLM key for this user.")
    settings = get_settings()
    http_client = httpx.AsyncClient(timeout=timeout, verify=settings.litellm_verify)
    return AsyncOpenAI(
        base_url=settings.litellm_base_url.rstrip("/") + "/v1",
        api_key=gateway_key,
        http_client=http_client,  # type: ignore[arg-type]  # stubs expect the SDK's vendored httpx; same class at runtime
    )


def pluck_output_text(response_dict: dict) -> str:
    """Concatenates text of all output message items of a Responses API body."""
    parts = []
    for item in response_dict.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") in ("output_text", "text") and content.get("text"):
                parts.append(str(content["text"]))
    return "".join(parts)


def extract_function_calls(response_dict: dict) -> list:
    """function_call items of a Responses body as {call_id, name, arguments(dict)}."""
    import json

    calls = []
    for item in response_dict.get("output", []):
        if item.get("type") != "function_call":
            continue
        arguments = item.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments else {}
            except ValueError:
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        calls.append({
            "call_id": str(item.get("call_id") or item.get("id") or ""),
            "name": str(item.get("name") or ""),
            "arguments": arguments,
        })
    return calls
