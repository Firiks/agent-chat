"""Langfuse tracing (self-hosted, see docker-compose). The SDK no-ops every call when
LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY are unset, so no gating is needed here."""

from langfuse import Langfuse, propagate_attributes

client = Langfuse()

__all__ = ["client", "propagate_attributes"]
