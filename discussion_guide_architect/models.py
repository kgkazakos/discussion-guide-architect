"""Data models and paradigm constants."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

TOOL_NAME = "discussion-guide-architect"
EXPORT_SCHEMA = "cpr.dga.export/2"
# Exports this version can read. /1 has no proposals log and no decision provenance.
READABLE_SCHEMAS = ("cpr.dga.export/1", "cpr.dga.export/2")

AI_PARADIGM = "LLM (reasoning)"
AI_PARADIGM_RATIONALE = (
    "Discussion guides usually fail by confirming: the sections walk participants through "
    "the team's existing beliefs and every answer reads as support. Designing a guide where "
    "each section exists because of what it could disconfirm is open-ended design reasoning: "
    "choosing which assumption a section puts at risk, what a participant would have to say "
    "or show for that assumption to weaken, and which alternative section designs were weaker "
    "and why. A reasoning model spending deliberate compute on that, and writing a "
    "design rationale for each section, is the right fit. The deterministic layer keeps it honest: it checks "
    "every section's justification against the assumptions the researcher supplied, lints "
    "every question, checks coverage and the time budget, and never decides whether an "
    "assumption is true."
)

SEVERITIES = ("high", "medium", "low")
STAKES = ("high", "medium", "low")
STAKES_WEIGHT = {"high": 3, "medium": 2, "low": 1}
KINDS = ("warmup", "core", "wrapup")
ORIGINS = ("model", "human", "scaffold")
ORIGIN_LABEL = {"model": "model", "human": "yours", "scaffold": "scaffold"}
ACTIONS = ("accept", "revise", "reject")
EDITABLE_FIELDS = ("title", "questions", "disconfirming_signal", "minutes", "targets")
# Who wrote a revision: the researcher by hand, or the model at the researcher's instruction.
EDIT_SOURCES = ("researcher", "model")
PROPOSAL_SCOPES = ("section", "guide")
PROPOSAL_STATUSES = ("proposed", "accepted", "rejected")

SYNTHETIC_KEY = "_cpr_synthetic"
SYNTHETIC_THRESHOLD = 0.30
GROUNDING_FACTORS: dict[str, float] = {"seeded": 0.75, "partial": 0.5, "none": 0.0}
TIME_TOLERANCE = 0.10
DEFAULT_SESSION_MINUTES = 60  # scaffold only, when the brief gives no session length

RULES: dict[str, str] = {
    # Brief readiness
    "NO_ASSUMPTIONS": "The brief lists no assumptions to put at risk",
    "MISSING_ID": "An item has no id; a positional id was assigned",
    "DUPLICATE_ID": "Two items share an id",
    "MISSING_SESSION_LENGTH": "The brief gives no session length",
    "VAGUE_ASSUMPTION": "The assumption has nothing a session could observe",
    "SYNTHETIC_SHARE": "Synthetic share of prior evidence above the Ouroboros threshold",
    # Guide verifier
    "UNJUSTIFIED_SECTION": "Core section targets no assumption",
    "UNANCHORED_TARGET": "Section targets an assumption id that does not exist",
    "NO_DISCONFIRMING_SIGNAL": "Core section states no disconfirming signal",
    "NEGATION_ONLY_SIGNAL": "Disconfirming signal only negates the assumption",
    "EMPTY_SECTION": "Section has no questions",
    "UNCOVERED_ASSUMPTION": "No section targets the assumption",
    "THIN_HIGH_STAKES": "High-stakes assumption is targeted by one section only",
    "TIME_BUDGET": "Section minutes are off the session length",
    "SEQUENCE": "Warm-up is not first or wrap-up is not last",
    "PLACEHOLDER": "Scaffold placeholder left in the section",
    # Question lint
    "LEADING": "Leading question",
    "DOUBLE_BARRELLED": "Two asks in one question",
    "CLOSED_OPENER": "Core section opens with a closed question",
    "HYPOTHETICAL_FUTURE": "Asks about hypothetical future behaviour",
    "HYPOTHESIS_LEAK": "Question restates the assumption under test",
}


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
class Assumption:
    id: str
    statement: str
    stakes: str = "medium"
    source: Optional[str] = None


@dataclass
class EvidenceItem:
    id: str
    text: str
    syntheticity: float = 0.0


@dataclass
class Question:
    text: str
    probes: list[str] = field(default_factory=list)


@dataclass
class Alternative:
    design: str
    rejected_because: str = ""


@dataclass
class Trace:
    why: str = ""
    alternatives: list[Alternative] = field(default_factory=list)


@dataclass
class Section:
    id: str
    title: str
    kind: str = "core"
    minutes: Optional[float] = None
    targets: list[str] = field(default_factory=list)
    disconfirming_signal: str = ""
    questions: list[Question] = field(default_factory=list)
    trace: Optional[Trace] = None
    origin: str = "human"


@dataclass
class Guide:
    origin: str
    sections: list[Section] = field(default_factory=list)
    model: Optional[str] = None
    # Fields in the source the tool does not use (for a model: any score, confidence or verdict).
    dropped: list[str] = field(default_factory=list)
    # A model draft that ended early (stopped by the researcher, or the stream broke).
    incomplete: bool = False
    note: str = ""


@dataclass
class Brief:
    goal: str = ""
    audience: str = ""
    method: str = "semi-structured interview"
    session_minutes: Optional[float] = None
    # Optional ids carried into the friction events of the export.
    study_id: str = ""
    researcher_id: str = ""
    assumptions: list[Assumption] = field(default_factory=list)
    prior_evidence: list[EvidenceItem] = field(default_factory=list)
    draft: Optional[Guide] = None

    def assumption_ids(self) -> list[str]:
        return [a.id for a in self.assumptions]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("draft")  # the draft is exported as a checked guide, not twice
        return d


@dataclass
class GuideCheck:
    guide: Guide
    findings: list[Finding] = field(default_factory=list)
    # assumption id -> ids of the sections that target it. Descriptive counts only, no score.
    coverage: dict[str, list[str]] = field(default_factory=dict)
    total_minutes: float = 0.0

    def counts(self) -> dict[str, int]:
        return {s: sum(1 for f in self.findings if f.severity == s) for s in SEVERITIES}

    def section_findings(self, section_id: str) -> list[Finding]:
        return [f for f in self.findings
                if f.location == section_id or (f.location or "").startswith(section_id + ".")]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["counts"] = self.counts()
        return d


@dataclass
class Decision:
    section_id: str
    origin: str
    action: str
    edit: Optional[dict[str, Any]] = None
    note: str = ""
    # For a revise: who wrote it. "model" means a proposal the researcher asked for and accepted.
    edit_source: Optional[str] = None
    instruction: str = ""
    model: Optional[str] = None
    decided_at: Optional[str] = None

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {self.action!r}")
        if self.origin not in ORIGINS:
            raise ValueError(f"origin must be one of {ORIGINS}, got {self.origin!r}")
        if self.action == "revise" and not self.edit:
            raise ValueError(f"revise on {self.section_id} needs an edit")
        if self.action != "revise" and self.edit:
            raise ValueError(f"{self.action} on {self.section_id} carries an edit; use revise")
        bad = sorted(set(self.edit or {}) - set(EDITABLE_FIELDS))
        if bad:
            raise ValueError(f"cannot edit {bad}; editable fields are {list(EDITABLE_FIELDS)}")
        if self.action == "revise" and self.edit_source is None:
            self.edit_source = "researcher"
        if self.action != "revise":
            self.edit_source = None
        if self.edit_source is not None and self.edit_source not in EDIT_SOURCES:
            raise ValueError(f"edit_source must be one of {EDIT_SOURCES}, got {self.edit_source!r}")
        if self.edit_source == "model" and not self.instruction:
            raise ValueError(f"a model revision of {self.section_id} records the instruction that asked for it")


@dataclass
class Proposal:
    """A revision the model proposed at the researcher's instruction, checked by the engine.

    It changes nothing until the researcher accepts it. Rejecting a proposal leaves the
    section as it was; it is not a decision on the section.
    """

    id: str
    scope: str                      # "section" or "guide"
    instruction: str
    model: str
    origin: str                     # the guide the targeted sections belong to
    sections: list[Section] = field(default_factory=list)   # proposed versions, same ids
    rationale: str = ""
    findings_before: list[Finding] = field(default_factory=list)
    findings_after: list[Finding] = field(default_factory=list)
    status: str = "proposed"
    proposed_at: Optional[str] = None
    decided_at: Optional[str] = None

    def __post_init__(self) -> None:
        if self.scope not in PROPOSAL_SCOPES:
            raise ValueError(f"scope must be one of {PROPOSAL_SCOPES}, got {self.scope!r}")
        if self.status not in PROPOSAL_STATUSES:
            raise ValueError(f"status must be one of {PROPOSAL_STATUSES}, got {self.status!r}")

    @property
    def section_ids(self) -> list[str]:
        return [s.id for s in self.sections]


@dataclass
class Report:
    tool: str
    version: str
    brief: Brief
    readiness: list[Finding] = field(default_factory=list)
    synthetic_share: Optional[float] = None
    # Lead guide first: model, then the researcher's draft, then the scaffold.
    checks: list[GuideCheck] = field(default_factory=list)
    model: Optional[str] = None
    model_note: Optional[str] = None
    # The reasoning effort the model call actually sent (None when none was sent), and the
    # provider-reported token usage: {"calls", "input_tokens", "output_tokens", "reasoning_tokens"}.
    effort: Optional[str] = None
    usage: Optional[dict[str, int]] = None
    decisions: list[Decision] = field(default_factory=list)
    # The guide built from accepted and revised sections. None until the researcher decides.
    final: Optional[GuideCheck] = None
    # Every model proposal the researcher asked for, with its outcome.
    proposals: list[Proposal] = field(default_factory=list)

    @property
    def lead(self) -> Optional[GuideCheck]:
        return self.checks[0] if self.checks else None

    def check_for(self, origin: str) -> Optional[GuideCheck]:
        return next((c for c in self.checks if c.guide.origin == origin), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "version": self.version,
            "brief": self.brief.to_dict(),
            "readiness": [asdict(f) for f in self.readiness],
            "synthetic_share": self.synthetic_share,
            "checks": [c.to_dict() for c in self.checks],
            "model": self.model,
            "model_note": self.model_note,
            "effort": self.effort,
            "usage": self.usage,
            "decisions": [asdict(d) for d in self.decisions],
            "final": self.final.to_dict() if self.final else None,
            "proposals": [asdict(p) for p in self.proposals],
        }
