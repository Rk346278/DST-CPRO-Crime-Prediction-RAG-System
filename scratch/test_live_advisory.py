import asyncio
import json
from backend.services.advisory_service import AdvisoryService

async def main():
    service = AdvisoryService()
    print("Testing live AdvisoryService with Gemini API...")
    res = await service.generate_safety_advisory(
        location_name="Electronic City",
        risk_score=78.5,
        crime_type="THEFT",
        day="Friday",
        hour=22,
        month=8,
    )
    print("\nSUCCESS! Generated Advisory:")
    print("Location:", res.get("location_name"))
    print("Risk Level:", res.get("risk_level"))
    print("Situational Context:", res.get("situational_context"))
    print("Precautions:")
    for i, p in enumerate(res.get("precautions", []), 1):
        print(f"  {i}. {p}")
    print("Sources:", [s.get("title") for s in res.get("sources", [])])
    print("Retrieval Status:", res.get("retrieval_status"))

if __name__ == "__main__":
    asyncio.run(main())
