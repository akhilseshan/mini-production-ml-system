from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class ChurnPredictionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    tenure: float = Field(..., ge=0, le=120, description="Months with company")
    MonthlyCharges: float = Field(..., ge=0, le=1000, description="Monthly bill")
    TotalCharges: float | None = Field(
        default=None, ge=0, le=50000, description="Cumulative charges (optional)"
    )

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal["0", "1"] = "0"
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    PhoneService: Literal["Yes", "No"]
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: str = "Electronic check"


class ChurnPredictionResponse(BaseModel):
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_prediction: int = Field(..., ge=0, le=1)
    risk_tier: Literal["Low", "Medium", "High"]
    decision_threshold: float
    model_name: str
    fallback_used: bool = False
