"""End-to-end test suite for DST-CPRO Conversational RAG Safety Assistant."""

import json
import requests

BASE_URL = "http://127.0.0.1:8000/api"

def test_conversational_rag():
    print("=== Testing DST-CPRO AI Safety Assistant Conversational RAG ===\n")
    
    # Turn 1: Initial query
    print("--- Turn 1: Initial Question ---")
    payload1 = {
        "message": "What precautions should I take when visiting Whitefield tonight?",
        "location_name": "Whitefield",
        "risk_score": 75.0,
        "risk_level": "HIGH",
        "crime_type": "THEFT",
        "day": "Friday",
        "hour": 22,
        "month": 8
    }
    r1 = requests.post(f"{BASE_URL}/chat", json=payload1, timeout=25)
    assert r1.status_code == 200, f"Turn 1 failed: {r1.status_code} - {r1.text}"
    d1 = r1.json()
    print("Location:", d1["location_name"])
    print("Risk Level:", d1["risk_level"])
    print("Sources count:", len(d1["sources"]))
    print("Reply excerpt:\n", d1["reply"][:250], "...\n")
    assert d1["location_name"] == "Whitefield"
    assert len(d1["reply"]) > 100
    assert not d1["reply"].startswith("{"), "Reply should be natural markdown, not JSON"

    # Turn 2: Follow-up question on hospitals (retaining context)
    print("--- Turn 2: Follow-up on Hospitals ---")
    payload2 = {
        "message": "Are there any nearby hospitals?",
        "conversation_history": [
            {"role": "user", "content": payload1["message"]},
            {"role": "assistant", "content": d1["reply"]}
        ],
        "location_name": "Whitefield",
        "risk_score": 75.0,
        "risk_level": "HIGH",
        "crime_type": "THEFT",
        "day": "Friday",
        "hour": 22,
        "month": 8
    }
    r2 = requests.post(f"{BASE_URL}/chat", json=payload2, timeout=25)
    assert r2.status_code == 200, f"Turn 2 failed: {r2.status_code} - {r2.text}"
    d2 = r2.json()
    print("Location:", d2["location_name"])
    print("Reply excerpt:\n", d2["reply"][:250], "...\n")
    assert d2["location_name"] == "Whitefield"
    # Should mention verified hospitals from OSM
    assert any(h.lower() in d2["reply"].lower() for h in ["hospital", "manipal", "vydehi", "sathya sai"])

    # Turn 3: Follow-up on solo travel
    print("--- Turn 3: Follow-up on Solo Travel ---")
    payload3 = {
        "message": "What if I travel alone?",
        "conversation_history": [
            {"role": "user", "content": payload1["message"]},
            {"role": "assistant", "content": d1["reply"]},
            {"role": "user", "content": payload2["message"]},
            {"role": "assistant", "content": d2["reply"]}
        ],
        "location_name": "Whitefield",
        "risk_score": 75.0,
        "risk_level": "HIGH",
        "crime_type": "THEFT",
        "day": "Friday",
        "hour": 22,
        "month": 8
    }
    r3 = requests.post(f"{BASE_URL}/chat", json=payload3, timeout=25)
    assert r3.status_code == 200, f"Turn 3 failed: {r3.status_code} - {r3.text}"
    d3 = r3.json()
    print("Location:", d3["location_name"])
    print("Reply excerpt:\n", d3["reply"][:250], "...\n")
    assert d3["location_name"] == "Whitefield"
    assert len(d3["reply"]) > 100

    print("ALL 3 CONVERSATIONAL TURNS PASSED PERFECTLY!")

if __name__ == "__main__":
    test_conversational_rag()
