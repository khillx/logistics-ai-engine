from pydantic import BaseModel, Field
from typing import Optional


class ScenarioInput(BaseModel):
    query: str = Field(..., description="Natural language description of the logistics disruption")
    downtime_hours: int = Field(..., ge=0, description="Expected warehouse downtime in hours")
    distance_miles: int = Field(..., ge=0, description="Distance to nearest alternate facility in miles")
    spare_capacity: int = Field(..., ge=0, le=100, description="Spare capacity at alternate facility (percentage)")
    cost: int = Field(..., ge=0, description="Estimated rerouting cost in USD")


class RecommendationOutput(BaseModel):
    recommended_plan: str
    ml_confidence: float
    reasoning: str
    supporting_context: list[str]
