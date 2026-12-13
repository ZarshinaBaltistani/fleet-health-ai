# Fleet Health AI: Intelligent Maintenance Dashboard for Aircraft Engines

A full-stack AI application that monitors a fleet of turbofan engines. It
forecasts when each engine will need maintenance, detects abnormal sensor
behaviour, writes automated health reports with an LLM, and lets engineers
search maintenance logs in plain English.

**Stack:** Python · FastAPI · React · SQL (SQLite) · Scikit-learn · LLMs
(OpenAI-compatible / Ollama) · sentence embeddings · vector search · pytest

![Dashboard](docs/dashboard.png)

## What it does

| Feature | How it works |
|---|---|
| **KPI dashboard** | React page with fleet KPIs (health %, critical engines, average remaining life, recent anomalies), a remaining-life distribution chart and an engine table with filters. All KPIs are computed with SQL queries. |
| **Forecasting** | A Random Forest predicts each engine's remaining useful life (RUL) in flight cycles from rolling-window sensor features. |
| **Anomaly detection** | An Isolation Forest flags sudden sensor spikes by looking at deviations from each engine's own rolling trend, separate from slow wear. |
| **Automated reporting** | One click writes an engine health report (status, evidence, recommended action) or a fleet summary for management, downloadable as Markdown. |
| **Intelligent search (RAG)** | Maintenance logs are turned into embeddings and stored in a vector index. A question retrieves the most similar logs, and the LLM answers using only those logs, citing log IDs. |
| **REST API** | FastAPI with automatic OpenAPI docs at `/docs`, input validation with Pydantic and 7 pytest tests. |

## Architecture

```
NASA C-MAPSS sensor data ──► pipeline.py ──► ML models ──► SQLite database
                                             (RUL forecast,   (engines, sensor_readings,
                                              anomalies)        maintenance_logs)
                                                                   │
React dashboard ◄── FastAPI REST API ◄─────────────────────────────┘
                         │
                         ├── search.py: embeddings + vector index over logs
                         └── llm.py: prompts for reports and grounded answers
```

## Run on Google Colab (easiest, no installation)

The notebook [`Fleet_Health_AI_Colab.ipynb`](Fleet_Health_AI_Colab.ipynb) builds and runs the
whole project in Colab, using the real NASA data downloaded through the Kaggle API.

1. On Kaggle, open **Settings → API Tokens → Generate New Token** and copy the token
   (it starts with `KGAT_`).
2. In Colab, open the notebook (**File → Upload notebook**), click the 🔑 **Secrets**
   icon, add a secret named `KAGGLE_API_TOKEN` with your token, and switch
   **Notebook access** on.
3. Choose **Runtime → Run all**. Step 8 prints a public dashboard link created with a
   free [Cloudflare quick tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/).
   Wait about 15 seconds, then open it.

The link only works while the Colab session is running. Expected results: 100 engines,
RMSE about 19.72 cycles, and `7 passed` for the tests.

## Run it on your own computer

```bash
git clone https://github.com/ZarshinaBaltistani/fleet-health-ai.git
cd fleet-health-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the dashboard and http://127.0.0.1:8000/docs
for the API. The database is built automatically on first start.

**Real data:** download NASA C-MAPSS (Kaggle: "NASA CMAPSS") and put
`train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/`, then run
`python -m app.pipeline`. Without these files the app generates a synthetic
fleet with the same format so it runs out of the box.

**LLM:** optional. Copy `.env.example` to `.env` and point it at a free local
model through [Ollama](https://ollama.com) or any OpenAI-compatible API.
Without it, a rule-based writer produces the reports.

**Tests:** `pytest -q`

## API

| Method | Endpoint | Returns |
|---|---|---|
| GET | `/api/kpis` | Fleet KPIs and remaining-life distribution |
| GET | `/api/engines?status=critical` | Engines sorted by predicted remaining life |
| GET | `/api/engines/{unit}` | Sensor history, anomalies, drifting sensors, logs |
| GET | `/api/engines/{unit}/report` | Automated engine health report |
| GET | `/api/report/fleet` | Automated fleet summary (`.md` version available) |
| GET | `/api/search?q=...` | Semantic search over maintenance logs |
| POST | `/api/ask` | Retrieval-augmented answer with cited logs |

## Results

| Model | Data | Result |
|---|---|---|
| Random Forest RUL forecast | NASA C-MAPSS FD001 test set (100 engines) | RMSE: 19.72 cycles |

_(The RMSE is shown in the dashboard header and printed by `python -m app.pipeline`.)_

## Design choices

- **RUL capped at 125 cycles:** early in life engines show no wear, so the
  model is not asked to predict the unpredictable.
- **Scaler fitted on training engines only**, so no information leaks from the
  fleet being scored.
- **Anomalies are deviations from trend**, not wear. Wear is the forecaster's
  job; the anomaly detector catches spikes, faulty sensors and transient events.
- **LLM sees only retrieved logs** and must cite log IDs, which limits
  hallucination and makes answers checkable.
- **Graceful fallbacks:** no LLM → rule-based reports; no embedding model →
  TF-IDF vectors. The app always runs.

## Data note

Engine sensor data is NASA C-MAPSS (or a synthetic fleet in the same format).
C-MAPSS has no text, so maintenance logs are synthetic, generated to match
each engine's condition.

## Project structure

```
app/
  config.py     settings and thresholds
  data.py       C-MAPSS loading, synthetic fleet and maintenance logs
  ml.py         RUL forecasting and anomaly detection
  db.py         SQLite schema and KPI queries
  search.py     embeddings and vector index
  llm.py        prompts, reports, RAG answers, fallbacks
  pipeline.py   data -> models -> database
  main.py       FastAPI app
frontend/
  index.html    React dashboard (no build step needed)
tests/
  test_api.py   API tests
```

## Author

**Zarshina Baltistani**, MS Data Science, NUST ·
[GitHub](https://github.com/ZarshinaBaltistani) ·
[LinkedIn](https://linkedin.com/in/zarshina-baltistani)
