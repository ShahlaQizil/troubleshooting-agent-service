"""Lightweight input-monitoring for the deployed agent.

In production the biggest silent failure for a retrieval agent is *coverage
drift*: users start asking about problems the knowledge base does not cover, so
retrieval quietly returns nothing useful. We track that directly.

Two signals over a rolling window of recent requests:
  - no_match_rate: fraction of queries that produced an escalation / no match.
  - oov_rate:      fraction of query tokens never seen in the knowledge base
                   vocabulary (a proxy for the topic moving away from the KB).

When either exceeds its threshold the monitor flags drift, which the service
logs as a warning -- the cue that the knowledge base needs new entries.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable

from app.retrieval import tokenize


@dataclass
class DriftReport:
    samples: int
    no_match_rate: float
    oov_rate: float
    drift_detected: bool


class DriftMonitor:
    def __init__(
        self,
        kb_vocabulary: Iterable[str],
        window: int = 200,
        no_match_threshold: float = 0.4,
        oov_threshold: float = 0.6,
    ):
        self._vocab = set(kb_vocabulary)
        self._no_match: Deque[bool] = deque(maxlen=window)
        self._oov: Deque[float] = deque(maxlen=window)
        self.no_match_threshold = no_match_threshold
        self.oov_threshold = oov_threshold

    def record(self, query: str, escalated: bool) -> None:
        self._no_match.append(escalated)
        tokens = tokenize(query)
        if tokens:
            unseen = sum(1 for t in tokens if t not in self._vocab)
            self._oov.append(unseen / len(tokens))

    def report(self) -> DriftReport:
        n = len(self._no_match)
        no_match_rate = (sum(self._no_match) / n) if n else 0.0
        oov_rate = (sum(self._oov) / len(self._oov)) if self._oov else 0.0
        # Require a minimum sample size before alarming on a cold start.
        drift = n >= 20 and (
            no_match_rate > self.no_match_threshold or oov_rate > self.oov_threshold
        )
        return DriftReport(
            samples=n,
            no_match_rate=round(no_match_rate, 4),
            oov_rate=round(oov_rate, 4),
            drift_detected=drift,
        )
