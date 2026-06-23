"""Retrieval layer for the troubleshooting agent.

This is the "retrieve" half of the RAG pipeline. It scores knowledge-base
solutions against a free-text problem description using symptom-keyword overlap
weighted by each solution's base confidence, and returns the top candidates.

The agent layer is only allowed to ground its answer on what this layer
returns, so a recommendation can never include steps that are not in the
knowledge base.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

_TOKEN_RE = re.compile(r"[a-z0-9']+")

DEFAULT_KB_PATH = Path(__file__).with_name("knowledge_base.json")


def tokenize(text: str) -> List[str]:
    """Lowercase a string and split it into word tokens."""
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class Solution:
    """A single entry from the knowledge base."""

    id: str
    category: str
    symptoms: List[str]
    message: str
    steps: List[str]
    estimated_time_minutes: int
    base_confidence: float

    @property
    def symptom_tokens(self) -> set:
        tokens: set = set()
        for symptom in self.symptoms:
            tokens.update(tokenize(symptom))
        return tokens


@dataclass
class Retrieved:
    """A solution together with why it was selected."""

    solution: Solution
    score: float
    matched_symptoms: List[str] = field(default_factory=list)


class KnowledgeBase:
    """In-memory knowledge base with keyword retrieval."""

    def __init__(self, solutions: List[Solution]):
        if not solutions:
            raise ValueError("Knowledge base must contain at least one solution.")
        self.solutions = solutions

    @classmethod
    def from_file(cls, path: Path | str = DEFAULT_KB_PATH) -> "KnowledgeBase":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Knowledge base not found at {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        try:
            solutions = [Solution(**entry) for entry in raw["solutions"]]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Malformed knowledge base: {exc}") from exc
        return cls(solutions)

    def search(self, query: str, top_k: int = 3) -> List[Retrieved]:
        """Return up to top_k solutions ranked by relevance to the query.

        Score combines how many query tokens hit a solution's symptoms with the
        solution's own base confidence. Solutions with no overlap are dropped.
        """
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return []

        results: List[Retrieved] = []
        for solution in self.solutions:
            symptom_tokens = solution.symptom_tokens
            overlap = query_tokens & symptom_tokens
            if not overlap:
                continue

            # Normalize by sqrt of symptom-token count so broad entries (many
            # symptoms) do not automatically outrank specific ones.
            relevance = len(overlap) / math.sqrt(len(symptom_tokens))
            score = relevance * (0.5 + 0.5 * solution.base_confidence)

            matched = [
                symptom
                for symptom in solution.symptoms
                if query_tokens & set(tokenize(symptom))
            ]
            results.append(Retrieved(solution=solution, score=score, matched_symptoms=matched))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
