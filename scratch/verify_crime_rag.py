import asyncio
import json
import os
from dotenv import load_dotenv

load_dotenv(override=False)

from backend.services.prediction_service import PredictionService
from backend.services.retrieval_service import MultiSourceRetrievalManager
from backend.services.advisory_service import AdvisoryService


async def main():
    print("1. Initializing PredictionService...")
    pred_svc = PredictionService.create()

    print("2. Testing get_location_ml_context for Indiranagar / Vehicle Theft...")
    ml_ctx = pred_svc.get_location_ml_context(
        location_name="Indiranagar",
        crime_type="Vehicle Theft",
        day_of_week="Saturday",
        hour=23,
        month=8,
    )
    print(f"   Primary Risk: {ml_ctx['risk_score']}/100 ({ml_ctx['risk_level']}), Confidence: {ml_ctx['confidence']}")
    print(f"   Highest Predicted Crime: {ml_ctx['highest_predicted_crime']}")
    print("   Cross-Crime Comparison:", [(c["crime_type"], c["risk_score"]) for c in ml_ctx["crime_type_comparison"]])

    print("\n3. Testing filtered ChromaDB retrieval for Vehicle Theft vs Fraud in Indiranagar...")
    rm = MultiSourceRetrievalManager()
    res_vt = await rm.retrieve_multi_source(
        location_name="Indiranagar",
        crime_type="Vehicle Theft",
        user_query="Where can I safely park my two wheeler at night?",
        lat=ml_ctx["latitude"],
        lon=ml_ctx["longitude"],
    )
    print(f"   Status={res_vt['retrieval_status']}, Chunks={len(res_vt['chunks'])}")
    for c in res_vt["chunks"]:
        print(f"     - [{c['metadata']['source_type']}] ({c['metadata'].get('locality')}, {c['metadata'].get('crime_type', '')}): {c['text'][:90]}...")

    res_fraud = await rm.retrieve_multi_source(
        location_name="Indiranagar",
        crime_type="Fraud",
        user_query="How to avoid UPI QR scam?",
        lat=ml_ctx["latitude"],
        lon=ml_ctx["longitude"],
    )
    print(f"   Fraud Query Status={res_fraud['retrieval_status']}, Chunks={len(res_fraud['chunks'])}")
    for c in res_fraud["chunks"]:
        print(f"     - [{c['metadata']['source_type']}] ({c['metadata'].get('locality')}, {c['metadata'].get('crime_type', '')}): {c['text'][:90]}...")

    # Assert strict metadata isolation
    assert all(
        c["metadata"].get("crime_type") == "vehicle theft"
        for c in res_vt["chunks"] if c["metadata"]["source_type"] == "crime_playbook"
    ), "Vehicle Theft playbook leak!"
    assert all(
        c["metadata"].get("crime_type") == "fraud"
        for c in res_fraud["chunks"] if c["metadata"]["source_type"] == "crime_playbook"
    ), "Fraud playbook leak!"
    assert all(
        c["metadata"].get("locality") == "indiranagar"
        for c in res_vt["chunks"] if c["metadata"]["source_type"] in ("openstreetmap", "wikipedia")
    ), "Locality metadata leak!"

    print("\n4. Testing live multi-turn crime-specific RAG chatbot...")
    adv = AdvisoryService(retrieval_manager=rm)
    # Turn 1: Opening question for Vehicle Theft predicted in Indiranagar
    t1 = await adv.chat(
        message="What precautions should I take here tonight?",
        conversation_history=[],
        location_name="Indiranagar",
        crime_type="Vehicle Theft",
        day="Saturday",
        hour=23,
        month=8,
        prediction_service=pred_svc,
    )
    print(f"\n--- TURN 1 (Crime={t1['crime_type']}, Score={t1['risk_score']}, Level={t1['risk_level']}) ---")
    print(t1["reply"][:600] + ("..." if len(t1["reply"]) > 600 else ""))

    # Turn 2: Follow-up doubt without repeating location or crime type
    history = [
        {"role": "user", "content": "What precautions should I take here tonight?"},
        {"role": "assistant", "content": t1["reply"]},
    ]
    t2 = await adv.chat(
        message="What exact steps should I take if my scooter goes missing? And which police station should I go to?",
        conversation_history=history,
        location_name=t1["location_name"],
        risk_score=t1["risk_score"],
        risk_level=t1["risk_level"],
        crime_type=t1["crime_type"],
        day="Saturday",
        hour=23,
        month=8,
        prediction_service=pred_svc,
    )
    print(f"\n--- TURN 2 FOLLOW-UP DOUBT (Crime={t2['crime_type']}, Loc={t2['location_name']}) ---")
    print(t2["reply"][:600] + ("..." if len(t2["reply"]) > 600 else ""))

    # Turn 3: Switch crime doubt to Fraud / UPI scam in follow-up
    history.extend([
        {"role": "user", "content": "What exact steps should I take if my scooter goes missing? And which police station should I go to?"},
        {"role": "assistant", "content": t2["reply"]},
    ])
    t3 = await adv.chat(
        message="Also what if someone tries a UPI or QR scam here? Which crime has the highest risk right now?",
        conversation_history=history,
        location_name=t2["location_name"],
        risk_score=t2["risk_score"],
        risk_level=t2["risk_level"],
        crime_type=t2["crime_type"],
        day="Saturday",
        hour=23,
        month=8,
        prediction_service=pred_svc,
    )
    print(f"\n--- TURN 3 CRIME-SWITCH DOUBT (Crime={t3['crime_type']}, Score={t3['risk_score']}) ---")
    print(t3["reply"][:650] + ("..." if len(t3["reply"]) > 650 else ""))
    print("\nALL VERIFICATIONS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
