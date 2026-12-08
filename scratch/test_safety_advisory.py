"""Comprehensive test suite for DST-CPRO AI Safety Advisory module."""

import json
import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.advisory_service import AdvisoryService
from backend.services.retrieval_service import WikipediaRetrievalService


def test_wikipedia_retrieval():
    print("\n--- Test 1: Wikipedia Retrieval Service ---", flush=True)
    retrieval = WikipediaRetrievalService(timeout_seconds=2.0)
    data = retrieval.fetch_locality_sync("Electronic City", city="Bangalore")
    print("Result for 'Electronic City':", flush=True)
    print("  Title:", data.get("title"), flush=True)
    print("  Summary length:", len(data.get("summary", "")), flush=True)
    print("  Found flag:", data.get("found"), flush=True)
    print("  Source:", data.get("source_url"), flush=True)
    assert data.get("summary") is not None
    assert len(data.get("summary")) > 10
    print("  -> PASSED: Wikipedia retrieval returned valid content/fallback.", flush=True)


def test_endpoint_and_ml_integration():
    print("\n--- Test 2 & 3: FastAPI Lifespan, ML Extension & Endpoint Flow ---", flush=True)
    with TestClient(app) as client:
        # Check health
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200, f"Health failed: {health_resp.text}"
        print("Health status:", health_resp.json(), flush=True)

        pred_service = getattr(app.state, "prediction_service", None)
        assert pred_service is not None, "PredictionService not loaded in app state"

        # Test ML location prediction extension
        known_pred = pred_service.predict_for_location(
            location_name="Electronic City",
            crime_type="THEFT",
            day_of_week="Friday",
            hour=22,
            month=8,
        )
        print("ML prediction for 'Electronic City':", flush=True)
        print("  Location:", known_pred["location_name"], flush=True)
        print("  Risk Score:", known_pred["risk_score"], flush=True)
        print("  Risk Level:", known_pred["risk_level"], flush=True)
        print("  Model:", known_pred["model"], flush=True)
        assert 0.0 <= known_pred["risk_score"] <= 100.0
        assert known_pred["risk_level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        print("  -> PASSED: ML prediction generates valid score from existing XGBoost model.", flush=True)

        # Test validation failure: risk_score out of range (> 100)
        invalid_resp = client.post(
            "/api/safety-advisory",
            json={"location_name": "Electronic City", "risk_score": 150.0},
        )
        assert invalid_resp.status_code == 422, f"Expected 422, got {invalid_resp.status_code}"
        print("  -> PASSED: Input validation rejected risk_score=150 with HTTP 422.", flush=True)

        # Test validation failure: empty location
        empty_resp = client.post(
            "/api/safety-advisory",
            json={"location_name": "", "risk_score": 50.0},
        )
        assert empty_resp.status_code == 422
        print("  -> PASSED: Input validation rejected empty location with HTTP 422.", flush=True)

        # Test without GEMINI_API_KEY (placeholder key) -> Expect 503
        os.environ["GEMINI_API_KEY"] = "your_gemini_api_key_here"
        app.state.advisory_service = AdvisoryService()
        key_missing_resp = client.post(
            "/api/safety-advisory",
            json={"location_name": "Electronic City", "risk_score": 75.0},
        )
        assert key_missing_resp.status_code == 503, f"Expected 503 for unset key, got: {key_missing_resp.status_code}"
        print("  -> PASSED: Graceful 503 returned when GEMINI_API_KEY is placeholder.", flush=True)

        # Test with Mock Gemini service simulating google-genai generation
        class MockAdvisoryService(AdvisoryService):
            def _call_gemini_sync(self, prompt: str, api_key: str) -> str:
                return json.dumps({
                    "situational_context": "Electronic City is a major tech zone with high commuter traffic and quiet perimeter lanes.",
                    "precautions": [
                        "Use established cab pickup zones near Phase 1 gates after 9 PM.",
                        "Avoid poorly lit service stretches along Hosur Road corridor.",
                        "Stay alert at crowded bus interchange points during peak transit hours."
                    ]
                })

        mock_service = MockAdvisoryService(api_key="test_mock_api_key")
        app.state.advisory_service = mock_service

        # Test A: Backward-compatible request with risk_score provided
        resp_a = client.post(
            "/api/safety-advisory",
            json={"location_name": "Electronic City", "risk_score": 78.5},
        )
        assert resp_a.status_code == 200, f"Call failed: {resp_a.text}"
        data_a = resp_a.json()
        print("\nResponse for backward-compatible request (risk_score provided):", flush=True)
        print("  Location:", data_a["location_name"], flush=True)
        print("  Risk Score:", data_a["risk_score"], flush=True)
        print("  Risk Level:", data_a["risk_level"], flush=True)
        print("  Precautions:", data_a["precautions"], flush=True)
        assert data_a["risk_score"] == 78.5
        assert len(data_a["precautions"]) >= 3

        # Test B: Extended request (risk_score omitted, inferred from ML pipeline)
        resp_b = client.post(
            "/api/safety-advisory",
            json={
                "location_name": "Electronic City",
                "crime_type": "THEFT",
                "day": "Friday",
                "hour": 22,
                "month": 8,
            },
        )
        assert resp_b.status_code == 200, f"Call failed: {resp_b.text}"
        data_b = resp_b.json()
        print("\nResponse for extended request (risk_score inferred from ML):", flush=True)
        print("  Location:", data_b["location_name"], flush=True)
        print("  Inferred Risk Score:", data_b["risk_score"], flush=True)
        print("  Risk Level:", data_b["risk_level"], flush=True)
        print("  Prediction Context:", data_b.get("prediction_context"), flush=True)
        print("  Precautions:", data_b["precautions"], flush=True)
        assert data_b["risk_score"] > 0
        assert data_b["prediction_context"]["model"] == "XGBoost Classifier (Chicago-trained)"
        print("  -> PASSED: Extended request inferred ML risk score and returned complete advisory.", flush=True)


if __name__ == "__main__":
    test_wikipedia_retrieval()
    test_endpoint_and_ml_integration()
    print("\n==========================================", flush=True)
    print("ALL TESTS PASSED SUCCESSFULLY!", flush=True)
    print("==========================================", flush=True)
