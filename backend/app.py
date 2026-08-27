"""
app.py
======
FastAPI backend for the Loan Approval Prediction System.

Run locally:
    uvicorn app:app --reload --port 8000

Endpoints:
    GET  /         -> API status
    GET  /health    -> health check (model loaded?)
    POST /predict   -> run a prediction for one applicant
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import predict
from schemas import (
    LoanApplicationRequest,
    PredictionResponse,
    HealthResponse,
    RootResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("loan_api")

API_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model exactly once, at startup.
    try:
        predict.load_artifacts()
    except predict.ModelNotLoadedError as exc:
        logger.error("Startup model load failed: %s", exc)
    yield


app = FastAPI(
    title="Loan Approval Prediction API",
    description="Production API serving an AdaBoost-based loan approval model.",
    version=API_VERSION,
    lifespan=lifespan,
)

# Allow the Streamlit frontend (and local dev) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your deployed frontend origin in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please try again later."},
    )


@app.get("/", response_model=RootResponse, tags=["Status"])
async def root():
    """Basic API status."""
    return RootResponse(
        message="Loan Approval Prediction API is running",
        status="ok",
        version=API_VERSION,
    )


@app.get("/health", response_model=HealthResponse, tags=["Status"])
async def health():
    """Health check used by load balancers / uptime monitors."""
    return HealthResponse(status="healthy", model_loaded=predict.is_ready())


@app.get("/model-info", tags=["Status"])
async def model_info():
    """Returns model metadata (accuracy, ROC-AUC, categories) for the frontend."""
    if not predict.is_ready():
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return predict.get_metadata()


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_loan(application: LoanApplicationRequest):
    """Predicts loan approval for a single applicant.

    Returns 503 if the model failed to load at startup, and 422 automatically
    (via Pydantic) for malformed/missing input fields.
    """
    if not predict.is_ready():
        raise HTTPException(
            status_code=503,
            detail="Model is not available. Please contact the administrator.",
        )

    try:
        payload = application.model_dump()
        # Enum fields need their .value for the pandas frame builder.
        for key, val in payload.items():
            if hasattr(val, "value"):
                payload[key] = val.value
        result = predict.predict(payload)
        return PredictionResponse(**result)
    except predict.ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid input: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed unexpectedly.") from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
