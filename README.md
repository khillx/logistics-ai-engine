# Logistics AI Engine

A Python decision-support system combining **semantic retrieval (RAG)**, **ML-based action ranking**, and **structured natural-language reasoning** for logistics disruption scenarios.

---

## Architecture

```
POST /recommend
      │
      ├─ retrieve_context()   → FAISS + SentenceTransformer (all-MiniLM-L6-v2)
      ├─ rank_action()        → RandomForestClassifier trained on scenarios.csv
      └─ generate_reasoning() → Template-based structured output
```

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

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the API

```bash
cd app
uvicorn main:app --reload
```

API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Open the frontend

Open `app/frontend.html` in your browser for an interactive demo UI (runs locally with built-in inference logic).

---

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

---

## Extending the System

**Add new actions:**
1. Add labeled rows to `scenarios.csv` with a new `best_action` value.
2. Add a reasoning template to `llm_reasoning.py` under `_REASONING_TEMPLATES`.

**Swap the retrieval model:**
Change the `SentenceTransformer` model name in `retrieval.py` — any model on HuggingFace Hub works.

**Swap the classifier:**
Replace `RandomForestClassifier` in `ranking.py` with any scikit-learn estimator that implements `predict` and `predict_proba`.

---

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
