from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import sys
import os

# Ensure the app/ directory is on the path when running via uvicorn
sys.path.insert(0, os.path.dirname(__file__))

from schemas import ScenarioInput, RecommendationOutput
from retrieval import retrieve_context
from ranking import rank_action, get_feature_importances
from llm_reasoning import generate_reasoning

app = FastAPI(
    title="Logistics AI Engine",
    description=(
        "Decision-support API that combines semantic retrieval, ML-based action ranking, "
        "and structured natural-language reasoning for logistics disruption scenarios."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Frontend"])
def root():
    return FileResponse("frontend.html")


@app.post("/recommend", response_model=RecommendationOutput, tags=["Recommendations"])
def recommend(scenario: ScenarioInput):
    """
    Submit a logistics disruption scenario and receive an AI-powered recommendation.

    - **query**: Free-text description of the situation (used for semantic retrieval).
    - **downtime_hours**: How long the affected warehouse is expected to be offline.
    - **distance_miles**: Distance to the nearest alternative facility.
    - **spare_capacity**: Available capacity at that facility (%).
    - **cost**: Estimated cost of rerouting in USD.
    """
    try:
        context = retrieve_context(scenario.query)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {exc}")

    try:
        action, confidence = rank_action([
            scenario.downtime_hours,
            scenario.distance_miles,
            scenario.spare_capacity,
            scenario.cost,
        ])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ranking error: {exc}")

    extra = {
        "downtime_hours": f"{scenario.downtime_hours}h",
        "cost": f"${scenario.cost:,}",
    }

    return generate_reasoning(action, confidence, context, extra)


@app.get("/model/feature-importances", tags=["Model"])
def feature_importances():
    """Return the Random Forest feature importance scores."""
    try:
        return get_feature_importances()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}
    