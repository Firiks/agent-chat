"""Async SQLAlchemy engine and session factory for this service's own database."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from agentchat.config import get_settings

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


class Base(DeclarativeBase):
    pass


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = create_async_engine(get_settings().database_url, pool_pre_ping=True)
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(get_engine(), expire_on_commit=False)
    return _session_factory


@asynccontextmanager
async def async_session() -> AsyncIterator[AsyncSession]:
    """`async with async_session() as session:` with commit/rollback handled."""
    session = get_session_factory()()
    try:
        yield session
        await session.commit()
    except BaseException:
        await session.rollback()
        raise
    finally:
        await session.close()


async def init_db() -> None:
    """shortcut: create_all at startup; add Alembic when the first breaking change
    must roll out without dropping data (see .superpowers/spec.md)."""
    import agentchat.models  # noqa: F401  (registers the tables on Base.metadata)

    async with get_engine().begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
