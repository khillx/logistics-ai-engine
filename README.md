# Logistics AI Engine

A Python decision-support system combining semantic retrieval (RAG), ML-based action ranking, and structured natural-language reasoning for logistics disruption scenarios.

### Components

| Module | Responsibility |
|---|---|
| `app/main.py` | FastAPI app, route definitions, CORS |
| `app/retrieval.py` | Semantic search over `documents.json` using FAISS |
| `app/ranking.py` | Random Forest classifier, feature importance |
| `app/llm_reasoning.py` | Structured reasoning output with action-specific templates |
| `app/schemas.py` | Pydantic request/response models |
| `app/frontend.html` | Interactive browser UI (no backend required for demo) |

---

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the API

```bash
cd app
uvicorn main:app --reload
```

## API Reference

### `POST /recommend`

Submit a disruption scenario, receive an AI-powered recommendation.

**Request body:**
```json
{
  "query": "Warehouse offline after power failure, need to assess rerouting options.",
  "downtime_hours": 6,
  "distance_miles": 120,
  "spare_capacity": 30,
  "cost": 5000
}
```

**Response:**
```json
{
  "recommended_plan": "reroute",
  "ml_confidence": 0.96,
  "reasoning": "Operational metrics indicate a high-disruption scenario...",
  "supporting_context": [
    "If a warehouse is unavailable for more than 4 hours, reroute...",
    "Preferred rerouting plans minimize both delay and transportation cost..."
  ]
}
```

### `GET /model/feature-importances`

Returns the Random Forest feature importance scores:
```json
{
  "downtime_hours": 0.4821,
  "distance_miles": 0.2134,
  "spare_capacity": 0.1987,
  "cost": 0.1058
}
```

---

## Data

### `data/documents.json`
Policy documents indexed for semantic retrieval. Add or edit entries to expand the knowledge base — the FAISS index is rebuilt on startup.

### `data/scenarios.csv`
Labeled training data for the classifier. Columns: `downtime_hours`, `distance_miles`, `spare_capacity`, `cost`, `best_action` (`reroute` | `wait`).


## Project Structure

```
logistics-ai-engine/
├── app/
│   ├── main.py            # FastAPI application
│   ├── retrieval.py       # FAISS semantic search
│   ├── ranking.py         # ML classifier
│   ├── llm_reasoning.py   # Reasoning templates
│   ├── schemas.py         # Pydantic models
│   └── frontend.html      # Interactive UI
├── data/
│   ├── documents.json     # Policy knowledge base
│   └── scenarios.csv      # Training data
├── requirements.txt
└── README.md
```
