"""Fast, isolated unit & endpoint test for AI Safety Advisory module."""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.routes.api import router
from backend.schemas.advisory import SafetyAdvisoryRequest, SafetyAdvisoryResponse
from backend.services.advisory_service import AdvisoryService
from backend.services.retrieval_service import WikipediaRetrievalService


def test_safety_advisory():
    print("1. Testing WikipediaRetrievalService...")
    retriever = WikipediaRetrievalService(timeout_seconds=2.0)
    data = retriever.fetch_locality_sync("Electronic City", city="Bangalore")
    print(f"   -> Result title: {data.get('title')}, summary length: {len(data.get('summary', ''))}")
    assert len(data.get("summary", "")) > 10, "Wikipedia summary should not be empty"

    print("\n2. Testing FastAPI endpoint with test app...")
    test_app = FastAPI()
    test_app.include_router(router)

    # Mock prediction service with our new predict_for_location method
    class MockPredictionService:
        crime_types = ["THEFT", "ROBBERY", "BURGLARY", "ASSAULT"]

        def predict_for_location(self, location_name, crime_type=None, day_of_week=None, hour=None, month=None):
            return {
                "location_name": location_name,
                "risk_score": 74.2,
                "risk_level": "CRITICAL",
                "risk_level_code": 3,
                "latitude": 12.84,
                "longitude": 77.66,
                "crime_type": crime_type or "THEFT",
                "day_of_week": day_of_week or "Friday",
                "hour": hour or 22,
                "month": month or 8,
                "model": "XGBoost Classifier (Chicago-trained)",
            }

    class MockAdvisoryService(AdvisoryService):
        def _call_gemini_sync(self, prompt: str, api_key: str) -> str:
            assert "Electronic City" in prompt
            assert "74.2" in prompt or "78.5" in prompt
            return json.dumps({
                "situational_context": "Electronic City is a sprawling IT hub with high commuter volume and secluded peripheral service roads.",
                "precautions": [
                    "Use official cab pickup points at main Phase 1 gates after 9 PM.",
                    "Avoid unlit service lanes along the elevated expressway corridor.",
                    "Remain alert at crowded bus stands during peak transit changes."
                ]
            })

    test_app.state.prediction_service = MockPredictionService()
    test_app.state.advisory_service = MockAdvisoryService(api_key="mock_key")

    with TestClient(test_app) as client:
        # Test A: Backward compatibility (risk_score provided)
        payload_a = {
            "location_name": "Electronic City",
            "risk_score": 78.5,
            "city": "Bangalore"
        }
        res_a = client.post("/api/safety-advisory", json=payload_a)
        print(f"   -> Test A status: {res_a.status_code}")
        assert res_a.status_code == 200, res_a.text
        body_a = res_a.json()
        print(f"      Response: risk_score={body_a['risk_score']}, risk_level={body_a['risk_level']}")
        print(f"      Precautions: {body_a['precautions']}")
        assert body_a["risk_score"] == 78.5
        assert len(body_a["precautions"]) >= 3

        # Test B: Extended context (risk_score omitted, inferred via predict_for_location)
        payload_b = {
            "location_name": "Electronic City",
            "crime_type": "THEFT",
            "day": "Friday",
            "hour": 22,
            "month": 8,
            "city": "Bangalore"
        }
        res_b = client.post("/api/safety-advisory", json=payload_b)
        print(f"   -> Test B status: {res_b.status_code}")
        assert res_b.status_code == 200, res_b.text
        body_b = res_b.json()
        print(f"      Response: risk_score={body_b['risk_score']}, risk_level={body_b['risk_level']}")
        print(f"      Prediction context: {body_b.get('prediction_context')}")
        assert body_b["risk_score"] == 74.2
        assert "sources" in body_b
        assert "retrieval_status" in body_b

        # Test C: Validation error (risk_score > 100)
        res_c = client.post("/api/safety-advisory", json={"location_name": "Electronic City", "risk_score": 120.0})
        print(f"   -> Test C status (invalid risk_score=120): {res_c.status_code}")
        assert res_c.status_code == 422

        # Test D: Unconfigured API key returns 503
        unconfigured_service = AdvisoryService(api_key="your_gemini_api_key_here")
        test_app.state.advisory_service = unconfigured_service
        res_d = client.post("/api/safety-advisory", json=payload_a)
        print(f"   -> Test D status (unconfigured key): {res_d.status_code}")
        assert res_d.status_code == 503

    print("\nALL FAST TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    test_safety_advisory()
