"""Comprehensive test suite for Advanced Multi-Source RAG Safety Advisory module."""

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
from backend.services.retrieval_service import (
    DocumentChunker,
    MultiSourceRetrievalManager,
    OpenStreetMapRetrievalService,
    WikipediaRetrievalService,
)


def test_document_cleaning_and_chunking():
    print("--- Test 1: Document Cleaning & Chunking ---")
    raw_text = (
        "<h1>Electronic City</h1><p>Electronic City is an information technology hub in Bangalore, India [1][edit]. "
        "It was founded by R. K. Baliga [2]. It is one of India's largest electronic/IT industrial parks [citation needed].</p>"
    )
    cleaned = DocumentChunker.clean_text(raw_text)
    print("Cleaned text:", cleaned)
    assert "[1]" not in cleaned
    assert "<h1>" not in cleaned
    assert "[citation needed]" not in cleaned

    chunks = DocumentChunker.chunk_document(
        text=cleaned,
        source_type="wikipedia",
        title="Electronic City",
        url="https://en.wikipedia.org/wiki/Electronic_City",
        locality="Electronic City",
        retrieval_timestamp="2026-11-16T23:00:00Z",
        chunk_size=80,
        chunk_overlap=20,
    )
    print(f"Generated {len(chunks)} chunks.")
    assert len(chunks) >= 2
    for c in chunks:
        assert "metadata" in c
        assert c["metadata"]["source_type"] == "wikipedia"
        assert c["metadata"]["locality"] == "Electronic City"
        assert "retrieval_timestamp" in c["metadata"]
    print("-> PASSED: Document cleaning and chunking with metadata verified.")


def test_openstreetmap_retrieval():
    print("\n--- Test 2: OpenStreetMap Infrastructure Retrieval ---")
    osm = OpenStreetMapRetrievalService(timeout_seconds=2.0)
    res = osm.fetch_infrastructure_sync("Electronic City", lat=12.8402, lon=77.6598)
    print("OSM Result Title:", res["title"])
    print("OSM Source Type:", res["source_type"])
    print("OSM Text:", res["text"])
    assert res["source_type"] == "openstreetmap"
    assert "Electronic City" in res["text"]
    assert "Police" in res["text"]
    assert "Hospital" in res["text"] or "Emergency" in res["text"]
    assert "Transit" in res["text"] or "Road" in res["text"]
    print("-> PASSED: OpenStreetMap infrastructure retrieval verified.")


def test_multisource_manager_and_caching():
    print("\n--- Test 3: Multi-Source Retrieval Manager & Caching ---")
    mgr = MultiSourceRetrievalManager(cache_ttl_seconds=3600)

    # First call: Ingestion & indexing
    data1 = mgr.retrieve_multi_source_sync("Electronic City", city="Bangalore", crime_type="THEFT")
    print("Call 1 Retrieval Status:", data1["retrieval_status"])
    print("Call 1 Sources Count:", len(data1["sources"]))
    print("Call 1 Chunks Count:", len(data1["chunks"]))
    assert len(data1["sources"]) == 2
    assert any(s["source_type"] == "wikipedia" for s in data1["sources"])
    assert any(s["source_type"] == "openstreetmap" for s in data1["sources"])
    assert len(data1["chunks"]) > 0

    # Second call: Caching verification
    data2 = mgr.retrieve_multi_source_sync("Electronic City", city="Bangalore", crime_type="THEFT")
    print("Call 2 Retrieval Status:", data2["retrieval_status"])
    assert data2["retrieval_status"] == "CACHED"
    print("-> PASSED: Multi-source aggregation and caching verified.")


def test_grounded_rag_endpoint():
    print("\n--- Test 4: Grounded RAG Endpoint & Exact Response Schema ---")
    app = FastAPI()
    app.include_router(router)

    class MockPredictionService:
        crime_types = ["THEFT", "ROBBERY", "BURGLARY"]

        def predict_for_location(self, location_name, crime_type=None, day_of_week=None, hour=None, month=None):
            return {
                "location_name": location_name,
                "risk_score": 76.8,
                "risk_level": "CRITICAL",
                "risk_level_code": 3,
                "latitude": 12.84,
                "longitude": 77.66,
                "crime_type": crime_type or "THEFT",
                "day_of_week": day_of_week or "Friday",
                "hour": hour or 21,
                "month": month or 6,
                "model": "XGBoost Classifier (Chicago-trained)",
            }

    prompt_captured = {}

    class MockGroundedAdvisoryService(AdvisoryService):
        def _call_gemini_sync(self, prompt: str, api_key: str) -> str:
            prompt_captured["text"] = prompt
            return json.dumps({
                "situational_context": "Electronic City is a sprawling IT hub along Hosur Road with elevated expressways and dedicated transit stations, characterized by a statistical High risk profile for theft during late hours.",
                "precautions": [
                    "Use designated app-based ride pickup points near Infosys Gate and Phase 1 campuses rather than unlit service lanes.",
                    "Stick to the main Hosur Road (NH 44) arterial stretch and avoid secluded perimeter link roads late at night.",
                    "Note the location of Electronic City Police Station near the central flyover junction in case of emergency.",
                    "Remain alert when navigating crowded bus interchanges at Tollgate during evening rush hours."
                ]
            })

    app.state.prediction_service = MockPredictionService()
    app.state.advisory_service = MockGroundedAdvisoryService(api_key="mock_key")

    with TestClient(app) as client:
        # Request with extended context
        payload = {
            "location_name": "Electronic City",
            "crime_type": "THEFT",
            "day": "Friday",
            "hour": 22,
            "month": 8,
            "city": "Bangalore"
        }
        res = client.post("/api/safety-advisory", json=payload)
        print("Endpoint HTTP Status:", res.status_code)
        assert res.status_code == 200, res.text
        data = res.json()

        # Check prompt grounding
        assert "STREAM 1: ML STATISTICAL RISK PREDICTION" in prompt_captured["text"]
        assert "STREAM 2: VERIFIED PHYSICAL INFRASTRUCTURE" in prompt_captured["text"]
        assert "STREAM 3: INSTRUCTIONS & STRICT GROUNDING CONSTRAINTS" in prompt_captured["text"]
        assert "NEVER invent crime statistics" in prompt_captured["text"]
        print("  -> Prompt strictly segregates ML, infrastructure facts, and constraints.")

        # Verify exact response schema structure
        expected_keys = {
            "location_name",
            "risk_score",
            "risk_level",
            "precautions",
            "situational_context",
            "sources",
            "retrieval_status",
        }
        assert set(data.keys()) == expected_keys, f"Mismatch in response keys: {set(data.keys())} vs {expected_keys}"
        print("  -> Response keys exactly match required schema:")
        for k in sorted(data.keys()):
            val = data[k]
            if isinstance(val, list):
                print(f"     {k}: list of {len(val)} items")
            else:
                print(f"     {k}: {val}")

        # Check sources array structure
        for src in data["sources"]:
            assert "title" in src
            assert "source_type" in src
            assert "url" in src
            assert "retrieval_timestamp" in src
        print("  -> Sources array verified with title, source_type, url, and retrieval_timestamp.")
        assert len(data["precautions"]) >= 3
        print("  -> 3-4 actionable precautions returned.")

    print("\nALL ADVANCED MULTI-SOURCE RAG TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    test_document_cleaning_and_chunking()
    test_openstreetmap_retrieval()
    test_multisource_manager_and_caching()
    test_grounded_rag_endpoint()
