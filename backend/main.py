"""FastAPI entry point; models and Bangalore-derived caches load once at startup."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.api import router
from backend.services.advisory_service import AdvisoryService
from backend.services.data_service import DataService
from backend.services.prediction_service import PredictionService
from backend.services.route_service import RouteService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.prediction_service = PredictionService.create()
    app.state.data_service = DataService()
    app.state.route_service = RouteService.create()
    app.state.advisory_service = AdvisoryService()
    yield


app = FastAPI(
    title="Bangalore Crime Intelligence API",
    version="0.1.0",
    description="Chicago-trained cross-city crime risk inference for synthetic Bangalore data.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
