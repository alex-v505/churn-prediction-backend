"""Pydantic request/response contracts exposed by the public API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

YesNo = Literal["Yes", "No"]
YesNoInternet = Literal["Yes", "No", "No internet service"]


class CustomerFeatures(BaseModel):
    """Raw customer attributes required to score churn risk.

    Mirrors the schema of the IBM Telco Customer Churn dataset this service
    was trained on.
    """

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1] = Field(..., description="1 if the customer is a senior citizen")
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(..., ge=0, le=100, description="Months the customer has stayed")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoInternet
    OnlineBackup: YesNoInternet
    DeviceProtection: YesNoInternet
    TechSupport: YesNoInternet
    StreamingTV: YesNoInternet
    StreamingMovies: YesNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        }
    }


class ChurnPredictionResponse(BaseModel):
    churn_probability: float = Field(..., ge=0, le=1)
    churn_prediction: bool
    risk_tier: Literal["low", "medium", "high"]
    model_version: str


class BatchChurnPredictionRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class BatchChurnPredictionItem(ChurnPredictionResponse):
    index: int


class BatchChurnPredictionResponse(BaseModel):
    results: list[BatchChurnPredictionItem]


class ModelInfoResponse(BaseModel):
    model_version: str
    trained_at: str
    algorithm: str
    metrics: dict
    feature_columns: list[str]


class CustomerRecord(BaseModel):
    customerID: str
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float
    Churn: int


class CustomerListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[CustomerRecord]


class ChurnSummaryResponse(BaseModel):
    total_customers: int
    churn_rate: float = Field(..., ge=0, le=1)
    average_tenure_months: float
    average_monthly_charges: float
    churn_rate_by_contract: dict[str, float]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_name: str
    app_env: str
    model_loaded: bool


AnalyticsDimension = Literal[
    "Contract",
    "InternetService",
    "PaymentMethod",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PaperlessBilling",
    "MultipleLines",
    "gender",
]


class DimensionBreakdownItem(BaseModel):
    category: str
    customer_count: int
    churn_rate: float = Field(..., ge=0, le=1)


class DimensionBreakdownResponse(BaseModel):
    dimension: AnalyticsDimension
    items: list[DimensionBreakdownItem]


class TenureBucketItem(BaseModel):
    bucket: str
    customer_count: int
    churn_rate: float = Field(..., ge=0, le=1)


class TenureDistributionResponse(BaseModel):
    items: list[TenureBucketItem]


class MonthlyChargesBinItem(BaseModel):
    range_label: str
    customer_count: int


class MonthlyChargesDistributionResponse(BaseModel):
    items: list[MonthlyChargesBinItem]


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float = Field(..., ge=0, le=1)


class FeatureImportanceResponse(BaseModel):
    model_version: str
    items: list[FeatureImportanceItem]


class AtRiskCustomerItem(BaseModel):
    customerID: str
    churn_probability: float = Field(..., ge=0, le=1)
    risk_tier: Literal["low", "medium", "high"]
    tenure: int
    contract: str
    monthly_charges: float
    actual_churn: int


class AtRiskCustomersResponse(BaseModel):
    items: list[AtRiskCustomerItem]
