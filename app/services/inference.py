"""Model inference service.

Loads the XGBoost model once at application start-up and exposes a stateless
``predict`` helper that the route handlers call.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import MODEL_PATH
from app.schemas.credit import CreditApplication, CreditDecisionResponse

logger = logging.getLogger(__name__)

# The exact feature order the model expects, derived from the training data.
FEATURE_COLUMNS: list[str] = [f"A{i}" for i in range(1, 15)]  # A1 … A14


class InferenceService:
    """Encapsulates an XGBoost classifier and exposes a prediction method."""

    def __init__(self) -> None:
        self._model: Any = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load(self) -> None:
        """Load the serialised model from disk.

        Raises
        ------
        FileNotFoundError
            If ``model.pkl`` does not exist at the configured path.
        """
        import joblib

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                "Run notebooks/train_model.py first to generate it."
            )

        self._model = joblib.load(MODEL_PATH)
        logger.info("XGBoost model loaded successfully from %s", MODEL_PATH)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, data: CreditApplication) -> CreditDecisionResponse:
        """Run inference on a single credit application.

        Parameters
        ----------
        data : CreditApplication
            The validated request body containing features A1-A14.

        Returns
        -------
        CreditDecisionResponse
            The binary prediction and associated probability.

        Raises
        ------
        RuntimeError
            If the model has not been loaded yet.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call `.load()` first.")

        # Build a single-row DataFrame with columns in the expected order.
        input_dict = data.model_dump()
        ordered_values = [input_dict[col] for col in FEATURE_COLUMNS]
        df = pd.DataFrame([ordered_values], columns=FEATURE_COLUMNS)

        # XGBoost predictions
        predicted_class: int = int(self._model.predict(df)[0])
        probabilities: np.ndarray = self._model.predict_proba(df)[0]

        # probability of the positive class (index 1)
        prob_class_1: float = float(probabilities[1])

        return CreditDecisionResponse(
            approved=bool(predicted_class == 1),
            probability=round(prob_class_1, 6),
        )


# ------------------------------------------------------------------
# Singleton used across the application.
# Initialised during the FastAPI lifespan and stored in app.state.
# ------------------------------------------------------------------
inference_service = InferenceService()
