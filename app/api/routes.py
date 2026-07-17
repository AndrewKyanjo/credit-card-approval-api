"""API route definitions."""

import logging
from typing import Any

from fastapi import APIRouter, Request

from app.schemas.credit import CreditApplication, CreditDecisionResponse
from app.services.inference import InferenceService

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/", tags=["health"])
async def health_check() -> dict[str, str]:
    """Lightweight liveness probe."""
    return {"status": "healthy", "service": "credit-decision-service"}


@router.post(
    "/predict",
    response_model=CreditDecisionResponse,
    tags=["inference"],
    summary="Evaluate a credit-card application",
)
async def predict_credit_approval(
    request: Request,
    application: CreditApplication,
) -> CreditDecisionResponse:
    """Run the XGBoost classifier on the supplied feature vector.

    Returns the binary approval decision along with the model's confidence
    (probability of class 1 — approved).
    """
    service: InferenceService = request.app.state.inference_service
    logger.debug("Received prediction request for features: %s", application)
    result = service.predict(application)
    logger.debug("Prediction result: %s", result)
    return result
