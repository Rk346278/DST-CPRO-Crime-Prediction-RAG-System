# DST-CPRO: Dynamic Spatio-Temporal Crime Hotspot Prediction, Patrol Optimization & Conversational RAG

An end-to-end urban crime intelligence platform combining **cross-city machine learning** (XGBoost & Random Forest trained with strictly causal trailing temporal densities), **spherical Haversine DBSCAN hotspot clustering**, **NetworkX A\* multi-unit patrol route optimization**, and a **crime-type-specific Conversational RAG AI Safety Assistant** powered by Google Gemini, OpenStreetMap Overpass API, ChromaDB, and Wikipedia.

---

## Core Modules

1. **ML Crime Risk Prediction (`ml/`, `backend/services/prediction_service.py`)**
   - Uses 10 causal spatio-temporal features (cyclical hour harmonics, day/month/weekend indicators, crime type encoding, 7d/14d/30d trailing relative crime densities) to prevent temporal target leakage.
   - Evaluates risk scores (`0–100`) and 4 operational risk tiers (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) across **Assault**, **Burglary**, **Fraud**, **Robbery**, **Theft**, and **Vehicle Theft**.
2. **Patrol Route Optimization (`backend/services/route_service.py`)**
   - Multi-attribute priority scoring (`P_i = α R_i + β S_i + γ V_i`) and NetworkX A* shortest-path patrol dispatch across a 2,500-node topological Bengaluru grid.
3. **Crime-Specific Multi-Source RAG & AI Safety Assistant (`backend/services/retrieval_service.py`, `backend/services/advisory_service.py`)**
   - Combines live ML prediction breakdowns + cross-crime comparisons with **ChromaDB** metadata-filtered retrieval over:
     - **Crime-Type Tactical Playbooks** (threat mechanics, targeted prevention, and emergency protocols for `Theft`, `Robbery`, `Vehicle Theft`, `Burglary`, `Assault`, and `Fraud`),
     - **OpenStreetMap Overpass API** (nearby police stations, hospitals, transit hubs, arterial roads),
     - **Wikipedia MediaWiki API** (concise geographic orientation).
   - Supports multi-turn conversational follow-up doubts and automatic crime-type/locality resolution.
4. **Interactive React + Vite Dashboard (`frontend/`)**
   - Real-time simulation controls, Leaflet hotspot & patrol route map, dynamic risk ranking table, model analytics charts, and the ChatGPT-style **DST-CPRO AI Safety Assistant**.

---

## Setup & Running Locally

### 1. Environment Variables
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 2. Backend (FastAPI)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
API docs: `http://localhost:8000/docs`

### 3. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Dashboard UI: `http://localhost:5173/`
