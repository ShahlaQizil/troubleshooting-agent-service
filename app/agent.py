"""Agent layer: the "augment + generate" half of the RAG pipeline.

Given the solutions returned by the retrieval layer, the agent produces a
user-facing answer. The generation backend is swappable via the
TROUBLESHOOTER_LLM_BACKEND environment variable:

    template     deterministic, no model, no network (default, used in CI)
    anthropic    Claude API, grounded strictly on the retrieved solutions
    transformers local instruct model (e.g. Phi-4-mini), grounded the same way

Every backend grounds its answer ONLY on the retrieved solutions, so the agent
cannot invent steps that are not in the knowledge base. If a configured backend
fails to load or errors at request time, the agent logs the failure and falls
back to the template backend instead of crashing the request.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional

from .retrieval import KnowledgeBase, Retrieved

logger = logging.getLogger("troubleshooter.agent")

# Reused verbatim from the course agent prompt so the deployed service keeps the
# same supportive, professional persona.
SYSTEM_PROMPT = (
    "You are an intelligent troubleshooting agent for an internal IT and "
    "equipment support desk. A user describes a technical problem and you "
    "respond with the most likely solution and clear remediation steps. Your "
    "tone is supportive, empathetic, and professional. You must ground every "
    "recommendation strictly in the candidate solutions you are given; never "
    "invent steps. If none of the candidates fit, say so and advise escalation "
    "to a human technician."
)

# Confidence below this is treated as "no reliable match" -> escalate.
ESCALATION_THRESHOLD = float(os.getenv("TROUBLESHOOTER_ESCALATION_THRESHOLD", "0.15"))


@dataclass
class AgentAnswer:
    """Structured result returned by the agent."""

    answer: str
    backend: str
    escalate: bool
    top_solution_id: Optional[str] = None
    confidence: float = 0.0
    steps: List[str] = field(default_factory=list)
    candidates: List[str] = field(default_factory=list)


def _format_context(retrieved: List[Retrieved]) -> str:
    """Render retrieved solutions as grounding context for an LLM prompt."""
    blocks = []
    for i, r in enumerate(retrieved, start=1):
        steps = "\n".join(f"   - {s}" for s in r.solution.steps)
        blocks.append(
            f"Candidate {i} (id={r.solution.id}, category={r.solution.category}, "
            f"~{r.solution.estimated_time_minutes} min):\n"
            f"   {r.solution.message}\n{steps}"
        )
    return "\n\n".join(blocks)


class Backend:
    """Base class: turn retrieved context + query into answer text."""

    name = "base"

    def generate(self, query: str, retrieved: List[Retrieved]) -> str:  # pragma: no cover
        raise NotImplementedError


class TemplateBackend(Backend):
    """Deterministic composer. No model, no network -- safe default for CI."""

    name = "template"

    def generate(self, query: str, retrieved: List[Retrieved]) -> str:
        top = retrieved[0]
        steps = "\n".join(f"  {i}. {s}" for i, s in enumerate(top.solution.steps, 1))
        return (
            "I'm sorry you're running into this. Based on what you described, the "
            f"most likely fix is:\n\n{top.solution.message}\n\n{steps}\n\n"
            f"This usually takes about {top.solution.estimated_time_minutes} "
            "minute(s). Did these steps resolve the issue? If not, let me know and "
            "I'll try a different approach."
        )


class AnthropicBackend(Backend):
    """Claude-backed generation, grounded on the retrieved candidates."""

    name = "anthropic"

    def __init__(self) -> None:
        import anthropic  # imported lazily so the dependency is optional

        self._client = anthropic.Anthropic()
        # Default to the latest capable Claude model for this AI application.
        self._model = os.getenv("TROUBLESHOOTER_ANTHROPIC_MODEL", "claude-opus-4-8")

    def generate(self, query: str, retrieved: List[Retrieved]) -> str:
        context = _format_context(retrieved)
        message = self._client.messages.create(
            model=self._model,
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"User problem:\n{query}\n\n"
                        f"Candidate solutions from the knowledge base:\n{context}\n\n"
                        "Reply with the single best candidate, rephrased "
                        "empathetically, including its steps. Do not add steps "
                        "that are not in the candidates."
                    ),
                }
            ],
        )
        return "".join(block.text for block in message.content if block.type == "text").strip()


class TransformersBackend(Backend):
    """Local instruct model (the course's Phi-4-mini approach), grounded on context."""

    name = "transformers"

    def __init__(self) -> None:
        from transformers import pipeline  # imported lazily

        model_name = os.getenv("TROUBLESHOOTER_HF_MODEL", "microsoft/Phi-4-mini-instruct")
        self._pipe = pipeline(
            "text-generation", model=model_name, torch_dtype="auto", device_map="auto"
        )

    def generate(self, query: str, retrieved: List[Retrieved]) -> str:
        context = _format_context(retrieved)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"User problem:\n{query}\n\nCandidate solutions:\n{context}\n\n"
                    "Recommend the best candidate with its steps, grounded only in "
                    "the candidates above."
                ),
            },
        ]
        out = self._pipe(messages, max_new_tokens=400, do_sample=True, temperature=0.7, top_p=0.9)
        return out[0]["generated_text"][-1]["content"].strip()


_BACKENDS = {
    "template": TemplateBackend,
    "anthropic": AnthropicBackend,
    "transformers": TransformersBackend,
}


def build_backend(name: Optional[str] = None) -> Backend:
    """Construct the configured backend, falling back to template on failure."""
    name = (name or os.getenv("TROUBLESHOOTER_LLM_BACKEND", "template")).lower()
    factory = _BACKENDS.get(name)
    if factory is None:
        logger.warning("Unknown backend '%s'; falling back to template.", name)
        return TemplateBackend()
    try:
        return factory()
    except Exception as exc:  # missing dependency, no API key, model load error
        logger.warning("Backend '%s' unavailable (%s); falling back to template.", name, exc)
        return TemplateBackend()


class TroubleshootingAgent:
    """Wires retrieval + generation into a single diagnose() call."""

    def __init__(self, kb: KnowledgeBase, backend: Optional[Backend] = None, top_k: int = 3):
        self.kb = kb
        self.backend = backend or build_backend()
        self.top_k = top_k

    def diagnose(self, query: str) -> AgentAnswer:
        retrieved = self.kb.search(query, top_k=self.top_k)

        if not retrieved or retrieved[0].score < ESCALATION_THRESHOLD:
            confidence = retrieved[0].score if retrieved else 0.0
            return AgentAnswer(
                answer=(
                    "I couldn't confidently match your problem to a known "
                    "solution. I'd recommend escalating this to a human "
                    "technician so it gets the right attention."
                ),
                backend=self.backend.name,
                escalate=True,
                confidence=round(confidence, 4),
                candidates=[r.solution.id for r in retrieved],
            )

        top = retrieved[0]
        try:
            text = self.backend.generate(query, retrieved)
        except Exception as exc:
            logger.warning("Backend '%s' failed at request time (%s); using template.",
                           self.backend.name, exc)
            text = TemplateBackend().generate(query, retrieved)

        return AgentAnswer(
            answer=text,
            backend=self.backend.name,
            escalate=False,
            top_solution_id=top.solution.id,
            confidence=round(top.score, 4),
            steps=top.solution.steps,
            candidates=[r.solution.id for r in retrieved],
        )
