from typing import Literal

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    day_of_week: Literal[
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ]
    hour: int = Field(ge=0, le=23)
    month: int = Field(ge=1, le=12)
    crime_type: str = Field(min_length=1, max_length=80)


class RiskArea(BaseModel):
    rank: int
    area: str
    risk_level: str
    risk_level_code: int
    risk_score: float = Field(description="Expected model risk class on a 0–3 scale, not a probability.")
    confidence: float = Field(description="Actual maximum class probability from the selected model.")
    likely_crime: str
    latitude: float
    longitude: float
    crime_count: int


class PredictionResponse(BaseModel):
    overall_risk: str
    overall_risk_code: int
    selected_conditions: dict
    top_risky_areas: list[RiskArea]
    model: str
    inference_time_ms: float
    inference_note: str
