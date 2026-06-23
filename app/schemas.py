"""Request/response models for the API."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class DiagnoseRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000,
                       description="Free-text description of the technical problem.")


class DiagnoseResponse(BaseModel):
    answer: str
    backend: str
    escalate: bool
    top_solution_id: Optional[str] = None
    confidence: float
    steps: List[str] = []
    candidates: List[str] = []


class HealthResponse(BaseModel):
    status: str
    backend: str
    kb_size: int


class MetricsResponse(BaseModel):
    samples: int
    no_match_rate: float
    oov_rate: float
    drift_detected: bool
