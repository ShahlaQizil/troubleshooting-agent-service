"""FastAPI service exposing the troubleshooting agent.

Endpoints:
    GET  /health    liveness + which backend and KB are loaded
    POST /diagnose  run a problem description through retrieval + the agent
    GET  /metrics   rolling drift / coverage signal for monitoring

Every request is logged as structured JSON and guarded so a single bad request
cannot take the service down -- the reliability focus carried over from the
course's logging and error-handling work.
"""
from __future__ import annotations

import logging
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.agent import TroubleshootingAgent, build_backend
from app.logging_config import configure_logging
from app.retrieval import KnowledgeBase
from app.schemas import (
    DiagnoseRequest,
    DiagnoseResponse,
    HealthResponse,
    MetricsResponse,
)
from monitoring.drift import DriftMonitor

configure_logging(os.getenv("TROUBLESHOOTER_LOG_LEVEL", "INFO"))
logger = logging.getLogger("troubleshooter.api")

app = FastAPI(title="Intelligent Troubleshooting Agent", version="1.0.0")

# Built once at startup and reused across requests.
_kb = KnowledgeBase.from_file()
_agent = TroubleshootingAgent(_kb, backend=build_backend())
_kb_vocab = {t for sol in _kb.solutions for t in sol.symptom_tokens}
_monitor = DriftMonitor(_kb_vocab)

logger.info(
    "Service started.",
    extra={"context": {"backend": _agent.backend.name, "kb_size": len(_kb.solutions)}},
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok", backend=_agent.backend.name, kb_size=len(_kb.solutions)
    )


@app.post("/diagnose", response_model=DiagnoseResponse)
def diagnose(request: DiagnoseRequest) -> DiagnoseResponse:
    try:
        result = _agent.diagnose(request.query)
    except Exception:
        logger.exception("Diagnose failed.", extra={"context": {"query": request.query}})
        raise HTTPException(status_code=500, detail="Internal error while diagnosing.")

    _monitor.record(request.query, result.escalate)
    report = _monitor.report()
    if report.drift_detected:
        logger.warning(
            "Coverage drift detected -- knowledge base may need new entries.",
            extra={"context": report.__dict__},
        )

    logger.info(
        "Diagnose handled.",
        extra={
            "context": {
                "backend": result.backend,
                "top_solution_id": result.top_solution_id,
                "confidence": result.confidence,
                "escalate": result.escalate,
            }
        },
    )
    return DiagnoseResponse(**result.__dict__)


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    return MetricsResponse(**_monitor.report().__dict__)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):  # pragma: no cover
    logger.exception("Unhandled error.")
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
