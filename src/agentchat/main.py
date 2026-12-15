"""FastAPI entrypoint: uvicorn agentchat.main:app --workers 1 (single process by design,
chat locks and the job queue are in-process — see spec)."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from agentchat.api import router
from agentchat.container import get_gateway, get_service
from agentchat.db import init_db
from agentchat.errors import AppError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    jobs = get_service()._jobs  # noqa: SLF001 (single owner of the queue is the service wiring)
    jobs.start()
    try:
        yield
    finally:
        await jobs.stop()


app = FastAPI(title="agent-chat", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(AppError)
async def app_error_handler(_request: Request, exc: AppError):
    return JSONResponse(status_code=exc.status_code, content={"message": exc.message})


@app.get("/health")
async def health():
    return {"ok": True, "gateway": await get_gateway().is_alive()}
