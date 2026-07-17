"""Application configuration settings."""

from pathlib import Path

# Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent

# Directory where the serialised model lives
MODEL_DIR: Path = Path(__file__).resolve().parent.parent / "ml_artifacts"
MODEL_PATH: Path = MODEL_DIR / "model.pkl"

# ---------------------------------------------------------------------------
# API metadata
# ---------------------------------------------------------------------------
API_TITLE: str = "Credit Decision Service"
API_DESCRIPTION: str = (
    "Serves an XGBoost binary classifier that evaluates credit-card "
    "applications and returns an approval decision with a confidence score."
)
API_VERSION: str = "1.0.0"
