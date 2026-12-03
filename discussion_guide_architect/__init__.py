"""discussion-guide-architect: CPR Phase II, Frame A (Test-Time Deliberation), tool 5.

Designs discussion guides where every section is justified by the assumption it could
disconfirm. The deterministic core (--no-llm) checks a guide's coverage, justifications,
questions and time budget, and builds a scaffold guide; the model layer designs the guide
with a deliberation trace per section, which the core then verifies.
"""

from __future__ import annotations

__version__ = "0.3.0"

from .engine import analyze
from .models import AI_PARADIGM, AI_PARADIGM_RATIONALE, EXPORT_SCHEMA, Finding, Report

__all__ = [
    "__version__",
    "AI_PARADIGM",
    "AI_PARADIGM_RATIONALE",
    "EXPORT_SCHEMA",
    "Finding",
    "Report",
    "analyze",
]
