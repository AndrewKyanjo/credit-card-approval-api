"""FastAPI application factory with lifespan-driven model loading."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import API_DESCRIPTION, API_TITLE, API_VERSION
from app.services.inference import inference_service

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — load / release resources
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup: load the ML model.  Shutdown: graceful teardown (if needed)."""
    logger.info("Starting Credit Decision Service …")

    # -- Startup -----------------------------------------------------------
    try:
        inference_service.load()
    except FileNotFoundError as exc:
        logger.error("Startup failed: %s", exc)
        raise

    # Store on app.state so route handlers can access it without globals.
    app.state.inference_service = inference_service
    logger.info("Startup complete — ready to serve predictions.")

    yield  # application runs here

    # -- Shutdown ----------------------------------------------------------
    logger.info("Shutting down Credit Decision Service.")


# ---------------------------------------------------------------------------
# App instance
# ---------------------------------------------------------------------------
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
)

app.include_router(router)
