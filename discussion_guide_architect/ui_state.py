"""Decision state for the Streamlit UI, kept free of Streamlit so it can be tested directly.

The store maps (origin, section id) to the researcher's Decision. It holds decisions for
every guide source at once, so a final guide can mix sections from the model guide, the
researcher's draft and the scaffold.
"""

from __future__ import annotations

import copy
import dataclasses
import difflib
import re
from typing import Any, Optional

from .engine import apply_edit, check_guide, decide, edit_between, rule_span
from .models import Decision, Finding, Guide, GuideCheck, Proposal, Report, Section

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
           edit: Optional[dict[str, Any]] = None, *, edit_source: Optional[str] = None,
           instruction: str = "", model: Optional[str] = None,
           decided_at: Optional[str] = None) -> dict[Key, Decision]:
    """Return a new store with the decision recorded. A revise that changes nothing is an accept.

    `edit_source="model"` records a revision the model wrote at the researcher's instruction.
    """
    if action == "revise" and not edit:
        action, edit = "accept", None
    out = dict(store)
    out.pop(key_of(section), None)  # re-deciding moves the decision to the end
    revise = action == "revise"
    out[key_of(section)] = Decision(
        section_id=section.id, origin=section.origin, action=action, edit=edit if revise else None,
        edit_source=(edit_source or "researcher") if revise else None,
        instruction=instruction if revise and edit_source == "model" else "",
        model=model if revise and edit_source == "model" else None, decided_at=decided_at)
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


def decided_report(report: Report, store: dict[Key, Decision],
                   proposals: Optional[list[Proposal]] = None) -> Report:
    """The report with the store's decisions applied, through the engine's `decide`.

    Decisions are ordered by guide source (as listed on the report) and then by section
    position, so the final guide follows the guides' own order, not the clicking order.
    """
    base = dataclasses.replace(report, decisions=[], final=None,
                               proposals=list(proposals) if proposals is not None else list(report.proposals))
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


# ----------------------------------------------------------------------------- shown text
def shown_section(store: dict[Key, Decision], section: Section) -> Section:
    """The section as the researcher now sees it: with their revision applied, if any."""
    d = store.get(key_of(section))
    return apply_edit(section, d.edit) if d and d.action == "revise" and d.edit else section


def shown_guide(gc: GuideCheck, store: dict[Key, Decision]) -> Guide:
    return dataclasses.replace(gc.guide, sections=[shown_section(store, s) for s in gc.guide.sections])


# ----------------------------------------------------------------------------- proposals
def next_proposal_id(proposals: list[Proposal]) -> str:
    return f"P{len(proposals) + 1}"


def pending(proposals: list[Proposal], scope: str, origin: str, section_id: Optional[str] = None) -> Optional[Proposal]:
    """The open proposal for a section (or for the guide), if there is one."""
    for p in reversed(proposals):
        if p.status == "proposed" and p.scope == scope and p.origin == origin and (
                section_id is None or section_id in p.section_ids):
            return p
    return None


def make_proposal(report: Report, gc: GuideCheck, store: dict[Key, Decision], scope: str,
                  sections: list[Section], rationale: str, instruction: str, model: str,
                  proposals: list[Proposal], now: Optional[str] = None) -> Proposal:
    """Wrap a model proposal with the verifier's findings before and after.

    Both sides are checked by the engine on the guide as the researcher sees it, so the
    comparison is like for like. For a section proposal the findings are that section's;
    for a guide proposal they are the whole guide's.
    """
    current = shown_guide(gc, store)
    by_id = {s.id: s for s in sections}
    after_guide = dataclasses.replace(current, sections=[by_id.get(s.id, s) for s in current.sections])
    before, after = check_guide(current, report.brief), check_guide(after_guide, report.brief)
    if scope == "section":
        sid = sections[0].id
        fb, fa = before.section_findings(sid), after.section_findings(sid)
    else:
        fb, fa = before.findings, after.findings
    return Proposal(id=next_proposal_id(proposals), scope=scope, instruction=instruction, model=model,
                    origin=gc.guide.origin, sections=copy.deepcopy(sections), rationale=rationale,
                    findings_before=list(fb), findings_after=list(fa), proposed_at=now)


def _replace(proposals: list[Proposal], p: Proposal) -> list[Proposal]:
    return [p if x.id == p.id else x for x in proposals]


def accept_proposal(store: dict[Key, Decision], proposals: list[Proposal], proposal: Proposal,
                    gc: GuideCheck, now: Optional[str] = None) -> tuple[dict[Key, Decision], list[Proposal]]:
    """Accept a proposal as a whole: each section it changes gets a revise decision written by
    the model at the researcher's instruction. Returns the new store and proposals log."""
    by_id = {s.id: s for s in gc.guide.sections}
    out = dict(store)
    for ps in proposal.sections:
        src = by_id[ps.id]
        out = record(out, src, "revise", edit_between(src, ps), edit_source="model",
                     instruction=proposal.instruction, model=proposal.model, decided_at=now)
    done = dataclasses.replace(proposal, status="accepted", decided_at=now)
    return out, _replace(proposals, done)


def reject_proposal(proposals: list[Proposal], proposal: Proposal, now: Optional[str] = None) -> list[Proposal]:
    """Reject a proposal. The section stays as it was, and stays undecided if it was."""
    return _replace(proposals, dataclasses.replace(proposal, status="rejected", decided_at=now))


def findings_delta(before: list[Finding], after: list[Finding]) -> list[tuple[str, Finding]]:
    """("gone" | "new" | "kept", finding), matched on rule id and location."""
    kb = {(f.rule_id, f.location) for f in before}
    ka = {(f.rule_id, f.location) for f in after}
    out = [("gone", f) for f in before if (f.rule_id, f.location) not in ka]
    out += [("new", f) for f in after if (f.rule_id, f.location) not in kb]
    out += [("kept", f) for f in after if (f.rule_id, f.location) in kb]
    return out


# ----------------------------------------------------------------------------- diff
_TOKEN = re.compile(r"\s+|[^\s]+")


def word_diff(a: str, b: str) -> list[tuple[str, str]]:
    """("same" | "del" | "ins", text) segments turning a into b, word by word."""
    ta, tb = _TOKEN.findall(a or ""), _TOKEN.findall(b or "")
    out: list[tuple[str, str]] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ta, b=tb, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(("same", "".join(ta[i1:i2])))
        else:
            if i2 > i1:
                out.append(("del", "".join(ta[i1:i2])))
            if j2 > j1:
                out.append(("ins", "".join(tb[j1:j2])))
    return out


def _lines(s: Section) -> list[tuple[str, str]]:
    rows = [("Title", s.title), ("Minutes", f"{s.minutes:g}" if s.minutes is not None else "")]
    if s.kind == "core" or s.disconfirming_signal:
        rows.append(("Disconfirms if", s.disconfirming_signal))
    for i, q in enumerate(s.questions, start=1):
        rows.append((f"q{i}", q.text))
        rows += [("probe", p) for p in q.probes]
    return rows


def section_diff(current: Section, proposed: Section) -> list[dict[str, Any]]:
    """Rows of a section diff: {"kind": same|changed|added|removed, "label", "segments"}."""
    a, b = _lines(current), _lines(proposed)
    rows: list[dict[str, Any]] = []
    sm = difflib.SequenceMatcher(a=[t for _, t in a], b=[t for _, t in b], autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            rows += [{"kind": "same", "label": b[j][0], "segments": [("same", b[j][1])]} for j in range(j1, j2)]
            continue
        pairs = min(i2 - i1, j2 - j1) if op == "replace" else 0
        for k in range(pairs):
            rows.append({"kind": "changed", "label": b[j1 + k][0], "segments": word_diff(a[i1 + k][1], b[j1 + k][1])})
        rows += [{"kind": "removed", "label": a[i][0], "segments": [("del", a[i][1])]} for i in range(i1 + pairs, i2)]
        rows += [{"kind": "added", "label": b[j][0], "segments": [("ins", b[j][1])]} for j in range(j1 + pairs, j2)]
    return rows


# ----------------------------------------------------------------------------- provenance
ORIGIN_CODE = {"model": "M", "scaffold": "S", "human": "Y"}
EDIT_CODE = {"researcher": "R", "model": "A"}
PROVENANCE_LEGEND = {"M": "model", "S": "scaffold", "Y": "yours", "R": "revised by you",
                     "A": "revised by the model at your instruction"}


def provenance(store: dict[Key, Decision], section: Section) -> tuple[str, list[str]]:
    """(section code, one code per shown question). Unchanged questions keep the section's origin."""
    base = ORIGIN_CODE[section.origin]
    d = store.get(key_of(section))
    if not (d and d.action == "revise" and d.edit):
        return base, [base] * len(section.questions)
    edited = EDIT_CODE[d.edit_source or "researcher"]
    shown = apply_edit(section, d.edit)
    original = {(q.text, tuple(q.probes)) for q in section.questions}
    return edited, [base if (q.text, tuple(q.probes)) in original else edited for q in shown.questions]


# ----------------------------------------------------------------------------- inline findings
_SEV_RANK = {"high": 0, "medium": 1, "low": 2}


def flag_segments(text: str, findings: list[Finding]) -> list[tuple[str, list[Finding]]]:
    """Split `text` into (piece, findings covering it). Phrase-level rules cover their
    phrase; every other finding covers the whole text."""
    if not findings:
        return [(text, [])]
    spans = []
    for f in findings:
        sp = rule_span(f.rule_id, text) or (0, len(text))
        spans.append((sp[0], sp[1], f))
    cuts = sorted({0, len(text), *[a for a, _, _ in spans], *[b for _, b, _ in spans]})
    out: list[tuple[str, list[Finding]]] = []
    for a, b in zip(cuts, cuts[1:]):
        if a == b:
            continue
        cover = sorted((f for x, y, f in spans if x <= a and b <= y), key=lambda f: _SEV_RANK[f.severity])
        if out and [id(f) for f in out[-1][1]] == [id(f) for f in cover]:
            out[-1] = (out[-1][0] + text[a:b], cover)
        else:
            out.append((text[a:b], cover))
    return out
