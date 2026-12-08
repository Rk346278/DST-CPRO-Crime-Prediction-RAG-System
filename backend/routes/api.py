from fastapi import APIRouter, HTTPException, Request

from backend.schemas.advisory import (
    SafetyAdvisoryRequest,
    SafetyAdvisoryResponse,
    SafetyChatRequest,
    SafetyChatResponse,
)
from backend.schemas.prediction import PredictionRequest, PredictionResponse
from backend.services.advisory_service import AdvisoryService

router = APIRouter(prefix="/api")


def _prediction_service(request: Request):
    service = getattr(request.app.state, "prediction_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Prediction model is unavailable.")
    return service


def _data_service(request: Request):
    service = getattr(request.app.state, "data_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Cached Bangalore data is unavailable.")
    return service


def _advisory_service(request: Request) -> AdvisoryService:
    service = getattr(request.app.state, "advisory_service", None)
    if service is None:
        service = AdvisoryService()
    return service


@router.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_loaded": getattr(request.app.state, "prediction_service", None) is not None, "data_loaded": getattr(request.app.state, "data_service", None) is not None}


@router.get("/summary")
def summary(request: Request) -> dict:
    return _data_service(request).summary()


@router.get("/bangalore/hotspots")
def bangalore_hotspots(request: Request) -> dict:
    return {"hotspots": _data_service(request).hotspot_rows()}


@router.get("/hotspots")
def hotspots(request: Request) -> dict:
    """Convenience alias for the Bangalore hotspot resource."""
    return bangalore_hotspots(request)


@router.get("/crime-types")
def crime_types(request: Request) -> dict:
    return {"crime_types": _prediction_service(request).crime_types}


@router.get("/analytics")
def analytics(request: Request) -> dict:
    return _data_service(request).analytics()


@router.get("/model-performance")
def model_performance(request: Request) -> dict:
    return _data_service(request).model_performance()


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> dict:
    service = _prediction_service(request)
    if payload.crime_type not in service.crime_types:
        raise HTTPException(status_code=422, detail="Choose a crime type returned by /api/crime-types.")
    return service.predict(payload)


@router.post("/patrol-routes")
def patrol_routes(payload: PredictionRequest, request: Request) -> dict:
    # First get predictions
    service = _prediction_service(request)
    if payload.crime_type not in service.crime_types:
        raise HTTPException(status_code=422, detail="Choose a crime type returned by /api/crime-types.")
    prediction = service.predict(payload)
    
    # Then compute optimal routes to hotspots
    route_service = getattr(request.app.state, "route_service", None)
    if not route_service:
        raise HTTPException(status_code=503, detail="Route service is unavailable.")
        
    return route_service.calculate_patrol_route(prediction["top_risky_areas"])


@router.post("/safety-advisory", response_model=SafetyAdvisoryResponse)
@router.post("/v1/safety-advisory", response_model=SafetyAdvisoryResponse, include_in_schema=False)
async def safety_advisory(payload: SafetyAdvisoryRequest, request: Request) -> dict:
    """Generate civilian safety precautions using Wikipedia retrieval and Gemini API (RAG)."""
    service = _advisory_service(request)
    prediction_service = getattr(request.app.state, "prediction_service", None)
    return await service.generate_safety_advisory(
        location_name=payload.location_name,
        risk_score=payload.risk_score,
        city=payload.city,
        crime_type=payload.crime_type,
        day=payload.day,
        hour=payload.hour,
        month=payload.month,
        prediction_service=prediction_service,
    )


@router.post("/chat", response_model=SafetyChatResponse)
@router.post("/safety-assistant", response_model=SafetyChatResponse, include_in_schema=False)
async def chat_safety_assistant(payload: SafetyChatRequest, request: Request) -> dict:
    """Conversational RAG endpoint for DST-CPRO AI Safety Assistant."""
    service = _advisory_service(request)
    prediction_service = getattr(request.app.state, "prediction_service", None)
    return await service.chat(
        message=payload.message,
        conversation_history=payload.conversation_history,
        location_name=payload.location_name,
        risk_score=payload.risk_score,
        risk_level=payload.risk_level,
        crime_type=payload.crime_type,
        day=payload.day,
        hour=payload.hour,
        month=payload.month,
        city=payload.city,
        prediction_service=prediction_service,
    )

