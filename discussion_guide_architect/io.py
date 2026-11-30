"""Loaders, renderers and the versioned export."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .engine import check_guide, decide, parse_guide, undecided
from .models import (
    AI_PARADIGM,
    EXPORT_SCHEMA,
    ORIGIN_LABEL,
    TOOL_NAME,
    Assumption,
    Brief,
    EvidenceItem,
    Finding,
    GuideCheck,
    Report,
)


def load_input(path: str | Path) -> dict[str, Any]:
    """Read a brief (or an export) from JSON or YAML. The top level must be an object."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text) if p.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected an object at the top level.")
    return data


def to_export(report: Report) -> dict[str, Any]:
    return {
        "schema": EXPORT_SCHEMA,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "paradigm": AI_PARADIGM,
        # No _cpr_synthetic block: a guide is a research instrument, not synthetic data
        # about people. Model-written sections carry origin "model" and the model id.
        "report": report.to_dict(),
    }


def is_export(doc: dict[str, Any]) -> bool:
    return doc.get("schema") == EXPORT_SCHEMA and isinstance(doc.get("report"), dict)


def report_from_export(doc: dict[str, Any]) -> Report:
    """Rebuild a report from an export, so decisions refer to the exact guides that were shown.

    Guides are verified again (the checks are deterministic) and decisions are re-applied.
    """
    if not is_export(doc):
        raise ValueError(f"Not a {EXPORT_SCHEMA} export.")
    r = doc["report"]
    b = r.get("brief") or {}
    brief = Brief(
        goal=b.get("goal", ""),
        audience=b.get("audience", ""),
        method=b.get("method", ""),
        session_minutes=b.get("session_minutes"),
        assumptions=[Assumption(**a) for a in b.get("assumptions", [])],
        prior_evidence=[EvidenceItem(**e) for e in b.get("prior_evidence", [])],
    )
    checks = []
    for c in r.get("checks", []):
        g = c["guide"]
        guide = parse_guide(g.get("sections", []), g["origin"], model=g.get("model"))
        guide.dropped = list(g.get("dropped", []))
        checks.append(check_guide(guide, brief))
    report = Report(
        tool=r.get("tool", TOOL_NAME), version=r.get("version", ""), brief=brief,
        readiness=[Finding(**f) for f in r.get("readiness", [])],
        synthetic_share=r.get("synthetic_share"), checks=checks,
        model=r.get("model"), model_note=r.get("model_note"),
    )
    return decide(report, r.get("decisions", [])) if r.get("decisions") else report


# --------------------------------------------------------------------------- text
def _counts(gc: GuideCheck) -> str:
    c = gc.counts()
    return f"{len(gc.findings)} findings (high {c['high']}, medium {c['medium']}, low {c['low']})"


def _guide_label(gc: GuideCheck) -> str:
    g = gc.guide
    if g.origin == "model":
        return f"Model guide ({g.model})"
    return "Your draft guide" if g.origin == "human" else "Scaffold guide (rule-based, no model)"


def render_guide(gc: GuideCheck, report: Report) -> list[str]:
    decided = {(d.origin, d.section_id): d.action for d in report.decisions}
    out = [f"{_guide_label(gc)}: {len(gc.guide.sections)} sections, {gc.total_minutes:g} min, {_counts(gc)}", ""]
    for s in gc.guide.sections:
        mins = f"{s.minutes:g} min" if s.minutes is not None else "no minutes"
        status = decided.get((s.origin, s.id), "undecided")
        targets = f" -> {', '.join(s.targets)}" if s.targets else ""
        out.append(f"[{s.kind}] {s.id} {s.title} ({mins}){targets}  [{ORIGIN_LABEL[s.origin]} · {status}]")
        if s.disconfirming_signal:
            out.append(f"    Disconfirms if: {s.disconfirming_signal}")
        for qi, q in enumerate(s.questions, start=1):
            out.append(f"    q{qi}. {q.text}")
            for p in q.probes:
                out.append(f"         - {p}")
        if s.trace and (s.trace.why or s.trace.alternatives):
            label = {"model": "Model reasoning", "human": "Your rationale", "scaffold": "Scaffold note"}[s.origin]
            out.append(f"    {label}: {s.trace.why}")
            for a in s.trace.alternatives:
                out.append(f"      considered: {a.design}" + (f" (rejected: {a.rejected_because})" if a.rejected_because else ""))
        for f in gc.section_findings(s.id):
            out.append(f"    ! [{f.severity}] {f.rule_id} @ {f.location}: {f.message}")
        out.append("")
    rest = [f for f in gc.findings if (f.location or "").split(".")[0] not in {s.id for s in gc.guide.sections}]
    if rest:
        out.append("Guide-level findings:")
        out += [f"  [{f.severity.upper():6}] {f.rule_id} @ {f.location}: {f.message}" for f in rest]
        out.append("")
    out.append("Coverage (assumption -> sections):")
    for aid, secs in gc.coverage.items():
        out.append(f"  {aid}: {', '.join(secs) if secs else '-'} ({len(secs)})")
    return out


def render_text(report: Report) -> str:
    out = [f"{report.tool} {report.version}"]
    b = report.brief
    if b.goal:
        out.append(f"Goal: {b.goal}")
    out.append(f"Session: {f'{b.session_minutes:g} min' if b.session_minutes else 'not given'} · "
               f"{len(b.assumptions)} assumptions")
    if report.model_note:
        out += ["", f"Note: {report.model_note}"]
    out.append("")
    if report.lead:
        out += render_guide(report.lead, report)
    if report.readiness:
        out += ["", "Brief readiness:"]
        out += [f"  [{f.severity.upper():6}] {f.rule_id} @ {f.location}: {f.message}" for f in report.readiness]
    if report.synthetic_share is not None:
        out.append(f"Synthetic share of prior evidence: {report.synthetic_share:.0%}")
    if len(report.checks) > 1:
        out += ["", "Other guides (verified with the same rules):"]
        out += [f"  {_guide_label(c)}: {len(c.guide.sections)} sections, {_counts(c)}" for c in report.checks[1:]]
    out.append("")
    pending = undecided(report)
    if report.final is None:
        out.append(f"Nothing is final: {len(pending)} sections await your decision (dga decide).")
    else:
        kept = len(report.final.guide.sections)
        out.append(f"Decided: {len(report.decisions)} decisions, {kept} sections in the final guide, "
                   f"{len(pending)} lead sections undecided. Final guide: {_counts(report.final)}")
    return "\n".join(out)


# --------------------------------------------------------------------------- fieldwork
def render_fieldwork(report: Report) -> str:
    """Fieldwork Markdown: only accepted or revised sections. Raises if none are decided."""
    if report.final is None or not report.final.guide.sections:
        raise ValueError("No accepted or revised sections yet. Decide on sections first (dga decide).")
    b = report.brief
    out = [f"# Discussion guide: {b.goal or 'untitled study'}", ""]
    meta = [f"Method: {b.method}"] if b.method else []
    if b.audience:
        meta.append(f"Audience: {b.audience}")
    meta.append(f"Session: {report.final.total_minutes:g} min planned"
                + (f" of {b.session_minutes:g}" if b.session_minutes else ""))
    out += [" · ".join(meta), ""]
    if b.assumptions:
        out += ["## Assumptions this guide puts at risk", ""]
        out += [f"- **{a.id}** ({a.stakes} stakes): {a.statement}" for a in b.assumptions]
        out.append("")
    for s in report.final.guide.sections:
        mins = f" ({s.minutes:g} min)" if s.minutes is not None else ""
        out += [f"## {s.title}{mins}", ""]
        if s.targets:
            out.append(f"Targets: {', '.join(s.targets)}  ")
        if s.disconfirming_signal:
            out.append(f"Listen for (disconfirms): {s.disconfirming_signal}")
        if s.targets or s.disconfirming_signal:
            out.append("")
        for qi, q in enumerate(s.questions, start=1):
            out.append(f"{qi}. {q.text}")
            out += [f"   - {p}" for p in q.probes]
        out.append("")
        if s.trace and (s.trace.why or s.trace.alternatives):
            label = "Model reasoning" if s.origin == "model" else "Rationale"
            out += [f"<details><summary>{label} ({ORIGIN_LABEL[s.origin]})</summary>", ""]
            if s.trace.why:
                out.append(s.trace.why)
            for a in s.trace.alternatives:
                out.append(f"- Considered: {a.design}" + (f". Rejected: {a.rejected_because}" if a.rejected_because else ""))
            out += ["", "</details>", ""]
    if report.final.findings:
        out += ["## Open checks", ""]
        out += [f"- {f.rule_id} @ {f.location}: {f.message}" for f in report.final.findings]
        out.append("")
    return "\n".join(out).rstrip() + "\n"
