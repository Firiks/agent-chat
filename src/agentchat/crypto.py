"""Encryption at rest for stored LiteLLM virtual keys (Fernet, key from APP_ENCRYPTION_KEY)."""

from functools import lru_cache

from cryptography.fernet import Fernet

from agentchat.config import get_settings
from agentchat.errors import AppError


@lru_cache
def _fernet() -> Fernet:
    key = get_settings().app_encryption_key
    if not key:
        raise AppError("APP_ENCRYPTION_KEY is not configured (generate one with: python -c "
                       "\"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\")")
    return Fernet(key.encode())


def encrypt_secret(value: str) -> str:
    return _fernet().encrypt(value.encode()).decode()


def decrypt_secret(token: str | None) -> str | None:
    if not token:
        return None
    return _fernet().decrypt(token.encode()).decode()
