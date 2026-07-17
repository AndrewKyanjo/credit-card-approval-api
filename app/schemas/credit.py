"""Pydantic schemas for request / response validation."""

from pydantic import BaseModel, Field


class CreditApplication(BaseModel):
    """The 14 numerical/encoded features required by the XGBoost model."""

    A1: float = Field(..., description="Feature A1")
    A2: float = Field(..., description="Feature A2")
    A3: float = Field(..., description="Feature A3")
    A4: float = Field(..., description="Feature A4")
    A5: float = Field(..., description="Feature A5")
    A6: float = Field(..., description="Feature A6")
    A7: float = Field(..., description="Feature A7")
    A8: float = Field(..., description="Feature A8")
    A9: float = Field(..., description="Feature A9")
    A10: float = Field(..., description="Feature A10")
    A11: float = Field(..., description="Feature A11")
    A12: float = Field(..., description="Feature A12")
    A13: float = Field(..., description="Feature A13")
    A14: float = Field(..., description="Feature A14")


class CreditDecisionResponse(BaseModel):
    """The model's prediction result."""

    approved: bool = Field(..., description="Whether the application is approved (True) or rejected (False)")
    probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability of approval (class 1)",
    )
