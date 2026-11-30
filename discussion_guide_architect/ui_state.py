"""Decision state for the Streamlit UI, kept free of Streamlit so it can be tested directly.

The store maps (origin, section id) to the researcher's Decision. It holds decisions for
every guide source at once, so a final guide can mix sections from the model guide, the
researcher's draft and the scaffold.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

from .engine import decide
from .models import Decision, Guide, GuideCheck, Report, Section

Key = tuple[str, str]
OVERVIEW = "__overview__"
STATUS_MARK = {"undecided": "○", "accept": "✓", "revise": "✎", "reject": "✕"}
STATUS_WORD = {"undecided": "undecided", "accept": "accepted", "revise": "revised", "reject": "rejected"}


def key_of(section: Section) -> Key:
    return (section.origin, section.id)


def store_from_report(report: Report) -> dict[Key, Decision]:
    """Seed the store from a report's decisions (a reopened export keeps them)."""
    return {(d.origin, d.section_id): d for d in report.decisions}


def status(store: dict[Key, Decision], section: Section) -> str:
    d = store.get(key_of(section))
    return d.action if d else "undecided"


def record(store: dict[Key, Decision], section: Section, action: str,
           edit: Optional[dict[str, Any]] = None) -> dict[Key, Decision]:
    """Return a new store with the decision recorded. A revise that changes nothing is an accept."""
    if action == "revise" and not edit:
        action, edit = "accept", None
    out = dict(store)
    out.pop(key_of(section), None)  # re-deciding moves the decision to the end
    out[key_of(section)] = Decision(section_id=section.id, origin=section.origin, action=action,
                                    edit=edit if action == "revise" else None)
    return out


def clear(store: dict[Key, Decision], section: Section) -> dict[Key, Decision]:
    out = dict(store)
    out.pop(key_of(section), None)
    return out


def progress(store: dict[Key, Decision], guide: Guide) -> tuple[int, int]:
    """(decided, total) for one guide's sections."""
    return sum(1 for s in guide.sections if key_of(s) in store), len(guide.sections)


def rail_ids(guide: Guide, store: dict[Key, Decision], undecided_only: bool = False,
             keep: Optional[str] = None) -> list[str]:
    """Section ids for the rail, in guide order. With the filter on, decided sections are
    hidden, except `keep` (the active section) so the view never jumps away under you."""
    return [s.id for s in guide.sections
            if not undecided_only or key_of(s) not in store or s.id == keep]


def next_undecided(guide: Guide, store: dict[Key, Decision], current: Optional[str]) -> Optional[str]:
    """The next undecided section after `current`, wrapping round. None when all are decided."""
    ids = [s.id for s in guide.sections]
    start = ids.index(current) + 1 if current in ids else 0
    for sid in ids[start:] + ids[:start]:
        s = guide.sections[ids.index(sid)]
        if key_of(s) not in store:
            return sid
    return None


def decided_report(report: Report, store: dict[Key, Decision]) -> Report:
    """The report with the store's decisions applied, through the engine's `decide`.

    Decisions are ordered by guide source (as listed on the report) and then by section
    position, so the final guide follows the guides' own order, not the clicking order.
    """
    base = dataclasses.replace(report, decisions=[], final=None)
    if not store:
        return base
    pos: dict[Key, tuple[int, int]] = {}
    for ci, c in enumerate(report.checks):
        for si, s in enumerate(c.guide.sections):
            pos[key_of(s)] = (ci, si)
    ordered = sorted(store.values(), key=lambda d: pos.get((d.origin, d.section_id), (99, 0)))
    return decide(base, ordered)


def guide_level_findings(gc: GuideCheck) -> list:
    """Findings that belong to the guide as a whole (time budget, sequence, coverage), not a section."""
    ids = {s.id for s in gc.guide.sections}
    return [f for f in gc.findings if (f.location or "").split(".")[0] not in ids]


def questions_to_text(section: Section) -> str:
    lines = []
    for q in section.questions:
        lines.append(q.text)
        lines += [f"- {p}" for p in q.probes]
    return "\n".join(lines)


def text_to_questions(text: str) -> list[dict[str, Any]]:
    """One question per line; a line starting with '- ' is a probe of the question above it."""
    out: list[dict[str, Any]] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("- ") and out:
            out[-1]["probes"].append(stripped[2:].strip())
        else:
            out.append({"text": stripped, "probes": []})
    return out


def edit_from_form(section: Section, questions_text: str, signal: str) -> dict[str, Any]:
    """The edit a revise form describes: only the fields that actually changed."""
    edit: dict[str, Any] = {}
    qs = text_to_questions(questions_text)
    if [(q["text"], q["probes"]) for q in qs] != [(q.text, q.probes) for q in section.questions]:
        edit["questions"] = qs
    if section.kind == "core" and (signal or "").strip() != section.disconfirming_signal:
        edit["disconfirming_signal"] = (signal or "").strip()
    return edit
