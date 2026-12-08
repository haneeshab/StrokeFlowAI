"""
main.py
--------
Entry point for the FastAPI backend.
"""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.routes.ecg import router as ecg_router
from app.routes.prediction import router as prediction_router
from config.settings import get_settings

settings = get_settings()
logger = logging.getLogger("stroke_flow")


@asynccontextmanager
async def lifespan(_: FastAPI):
    environment_label = settings.environment.title()
    logger.warning(
        "\n==================================\n"
        "StrokeFlow %s Server\n"
        "Running on Port %s\n"
        "==================================",
        environment_label,
        settings.port,
    )
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Educational tabular classifier demonstration. Scores are uncalibrated. "
        "The experimental ECG endpoint validates inputs only and does not affect "
        "stroke predictions or provide clinical interpretations."
    ),
    debug=settings.debug,
    lifespan=lifespan,
)

app.include_router(prediction_router)
app.include_router(ecg_router)


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    _: Request, exc: RequestValidationError
) -> JSONResponse:
    errors = [
        {
            "loc": list(error["loc"]),
            "msg": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/")
def root():
    return {
        "message": "StrokeFlow API is running. Visit /docs to test the /predict endpoint."
    }


@app.get("/health")
def health_check():
    """Liveness endpoint for this deployment environment."""
    return {"status": "healthy", "environment": settings.environment}
