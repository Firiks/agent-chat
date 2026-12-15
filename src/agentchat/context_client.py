"""Context callback client: the context builders stay in the main application; this
service asks it for the record's data per send (contract in README.md / spec)."""

from agentchat.config import get_settings
from agentchat.errors import ContextError


async def get_context(context_type: str, context_id: str, user_id: int) -> dict:
    """Returns {allowed, records, files}; raises ContextError when unreachable.
    `context_type == constants.FREE_CONTEXT_TYPE` never calls this."""
    settings = get_settings()
    if not settings.main_app_base_url:
        raise ContextError("MAIN_APP_BASE_URL is not configured")

    base = settings.main_app_base_url.rstrip("/")
    url = f"{base}/internal/agent-chat/context/{context_type}/{context_id}"
    headers = {"Authorization": f"Bearer {settings.main_app_token}"}

    import httpx

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(url, headers=headers, params={"user_id": user_id})
    except httpx.HTTPError as error:
        raise ContextError(f"Context callback failed: {error}") from error

    if response.status_code == 404:
        raise ContextError(f"No context for {context_type}/{context_id}", 404)
    if response.status_code >= 400:
        raise ContextError(f"Context callback failed (HTTP {response.status_code})", response.status_code)

    try:
        payload = response.json()
    except ValueError as error:
        raise ContextError("Context callback returned non-JSON") from error

    usable = isinstance(payload, dict) and isinstance(payload.get("allowed"), bool)
    usable = usable and isinstance(payload.get("records"), list) and isinstance(payload.get("files"), list)
    if not usable:
        raise ContextError("Context callback returned an unusable payload")
    return payload
