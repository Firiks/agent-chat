"""LiteLLM proxy management API: virtual keys, model groups, token counting, health.
(ports LiteLLMApiService; model calls themselves go through the openai SDK in app.llm)"""

import httpx

from agentchat.config import Settings, get_settings
from agentchat.errors import LiteLLMError

KEY_TYPE_LLM_API = "default"  # LiteLLM default key type allows the configured routes


class LiteLLMGateway:
    def __init__(self, settings: Settings | None = None):
        settings = settings or get_settings()
        if not settings.litellm_base_url or not settings.litellm_api_key:
            raise LiteLLMError("LiteLLM is not configured (LITELLM_BASE_URL / LITELLM_API_KEY).")
        self._base = settings.litellm_base_url.rstrip("/")
        self._api_key = settings.litellm_api_key
        self._timeout = settings.litellm_timeout
        self._verify = settings.litellm_verify

    def key_alias_for_user(self, user_id: int) -> str:
        return get_settings().litellm_key_alias_prefix + str(user_id)

    async def generate_key(
        self,
        user_id: int,
        models: list[str] | None = None,
        max_budget: float | None = None,
        budget_duration: str | None = None,
        rpm_limit: int | None = None,
    ) -> dict:
        """Mints a virtual key; the plaintext 'key' is returned exactly once and must be
        stored by the caller, or delete_key() called when storing fails."""
        payload: dict[str, object] = {
            "key_alias": self.key_alias_for_user(user_id),
            "max_budget": max_budget,
            "budget_duration": budget_duration,
            "rpm_limit": rpm_limit,
            "metadata": {"agent_chat_user_id": user_id},
            "key_type": KEY_TYPE_LLM_API,
        }
        if models:
            payload["models"] = list(models)

        data = await self._request("POST", "/key/generate", json_body=payload)
        if not isinstance(data.get("key"), str) or not data["key"]:
            raise LiteLLMError("LiteLLM key generation returned no key")
        return data

    async def update_key(self, key_alias: str, changes: dict) -> dict:
        payload = {**changes, "key_alias": key_alias}
        return await self._request("POST", "/key/update", json_body=payload)

    async def block_key(self, key_alias: str) -> None:
        await self.update_key(key_alias, {"blocked": True})

    async def unblock_key(self, key_alias: str) -> None:
        await self.update_key(key_alias, {"blocked": False})

    async def delete_key(self, key_aliases: str | list[str]) -> None:
        """Idempotent cleanup: missing aliases are not an error."""
        aliases = [key_aliases] if isinstance(key_aliases, str) else list(key_aliases)
        if not aliases:
            return
        await self._request("POST", "/key/delete", json_body={"key_aliases": aliases}, accept_404=True)

    async def key_info(self, key: str) -> dict:
        data = await self._request("GET", "/key/info", params={"key": key})
        return data.get("info", data)

    async def list_models(self) -> list[dict]:
        data = await self._request("GET", "/v1/models")
        return [m for m in data.get("data", []) if isinstance(m, dict) and isinstance(m.get("id"), str)]

    async def model_group_info(self, model_group: str | None = None) -> list[dict]:
        """Capability flags and limits as configured on the proxy; source of the seed sync."""
        params = {"model_group": model_group} if model_group else None
        data = await self._request("GET", "/model_group/info", params=params)
        return data.get("data", [])

    async def count_input_tokens(self, responses_params: dict) -> int:
        """Same body as the real /v1/responses call, counted without calling the model."""
        data = await self._request("POST", "/v1/responses/input_tokens", json_body=responses_params)
        if not isinstance(data.get("input_tokens"), (int, float)):
            raise LiteLLMError("LiteLLM input_tokens response has no input_tokens")
        return int(data["input_tokens"])

    async def is_alive(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=self._timeout, verify=self._verify) as client:
                response = await client.get(self._base + "/health/liveliness")
            return response.is_success
        except httpx.HTTPError:
            return False

    async def _request(
        self,
        method: str,
        path: str,
        json_body: dict | None = None,
        params: dict | None = None,
        accept_404: bool = False,
    ) -> dict:
        headers = {"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"}
        async with httpx.AsyncClient(timeout=self._timeout, verify=self._verify) as client:
            response = await client.request(
                method, self._base + path, headers=headers, json=json_body, params=params
            )

        failed = response.status_code >= 400
        if failed and response.status_code == 404 and accept_404:
            return {}
        if failed:
            body = self._safe_json(response)
            detail = body.get("error", {}).get("message") if isinstance(body.get("error"), dict) else None
            detail = detail or body.get("detail")
            suffix = f": {detail}" if isinstance(detail, str) else ""
            raise LiteLLMError(
                f"LiteLLM {method} {path} failed (HTTP {response.status_code}){suffix}",
                response.status_code,
            )

        data = self._safe_json(response)
        if not data and response.content:
            raise LiteLLMError(f"LiteLLM {method} {path}: non-JSON response", response.status_code)
        return data

    @staticmethod
    def _safe_json(response: httpx.Response) -> dict:
        try:
            parsed = response.json()
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
