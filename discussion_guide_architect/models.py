"""Data models and paradigm constants."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

TOOL_NAME = "discussion-guide-architect"
EXPORT_SCHEMA = "cpr.dga.export/1"

AI_PARADIGM = "LLM (reasoning)"
AI_PARADIGM_RATIONALE = (
    "Discussion guides usually fail by confirming: the sections walk participants through "
    "the team's existing beliefs and every answer reads as support. Designing a guide where "
    "each section exists because of what it could disconfirm is open-ended design reasoning: "
    "choosing which assumption a section puts at risk, what a participant would have to say "
    "or show for that assumption to weaken, and which alternative section designs were weaker "
    "and why. A reasoning model spending deliberate compute on that, and writing the "
    "deliberation down, is the right fit. The deterministic layer keeps it honest: it checks "
    "every section's justification against the assumptions the researcher supplied, lints "
    "every question, checks coverage and the time budget, and never decides whether an "
    "assumption is true."
)

SEVERITIES = ("high", "medium", "low")


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    message: str
    location: Optional[str] = None

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")


@dataclass
class Report:
    tool: str
    version: str
    findings: list[Finding] = field(default_factory=list)
    # Enrichment is additive and separate from computed values. None when --no-llm or on failure.
    enrichment: Optional[str] = None

    def counts(self) -> dict[str, int]:
        return {s: sum(1 for f in self.findings if f.severity == s) for s in SEVERITIES}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["counts"] = self.counts()
        return d
