"""Model layer for discussion-guide-architect.

The model's guide is the product. A reasoning model designs a discussion guide from the
brief: each core section names the assumptions it puts at risk, what a participant would
say or do that weakens them, its questions and probes, its minutes, and a written design
rationale (why this section, which alternative designs were weaker and why). The engine, not
a model, then verifies the guide with the same rules it applies to a human draft. Any
score, confidence or verdict the model returns is dropped and listed.

The guide can also stream: one section per line, so each section is shown and checked as it
arrives. At the researcher's instruction the model proposes a revision of one section or of
the whole guide; the engine checks every proposal, and nothing changes until the researcher
accepts it.

If the model is unavailable or its reply is unusable, the report falls back to the
--no-llm scaffold and verifier, with a visible "model unavailable" note. This module never
reads back into or mutates any value the engine computed.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from .engine import EDITABLE_FIELDS, add_guide, edit_between, parse_guide
from .models import Finding, Guide, GuideCheck, Report, Section

DEFAULT_MODEL = "anthropic/claude-opus-5-5"  # reasoning is the product: default to the strongest reasoner
MODEL_ENV = "CPR_LLM_MODEL"
MAX_TOKENS = 8000


def resolve_model(model: Optional[str] = None) -> str:
    """Any litellm-routable id. Precedence: --model, then CPR_LLM_MODEL, then the default."""
    return model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL


@contextlib.contextmanager
def _silenced():
    """litellm prints banners to stdout/stderr that corrupt JSON output. Swallow them."""
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def _call_model(prompt: str, model: str) -> str:
    import litellm  # lazy: --no-llm paths never import it

    with _silenced():
        resp = litellm.completion(model=model, messages=[{"role": "user", "content": prompt}],
                                  max_tokens=MAX_TOKENS)
    msg = resp["choices"][0]["message"]
    content = msg.get("content") if hasattr(msg, "get") else getattr(msg, "content", None)
    if not content:
        refusal = msg.get("refusal") if hasattr(msg, "get") else getattr(msg, "refusal", None)
        raise ModelRefused(str(refusal or "empty reply"))
    return content


class ModelRefused(RuntimeError):
    """The provider returned no content (a refusal or an empty reply)."""


_SCHEMA_HINT = """{"sections": [
  {"id": "W", "kind": "warmup", "title": "...", "minutes": 5, "targets": [],
   "disconfirming_signal": "", "questions": [{"text": "...", "probes": ["..."]}],
   "trace": {"why": "...", "alternatives": []}},
  {"id": "S1", "kind": "core", "title": "...", "minutes": 15, "targets": ["A1"],
   "disconfirming_signal": "what a participant would say or do that weakens A1",
   "questions": [{"text": "...", "probes": ["...", "..."]}],
   "trace": {"why": "design rationale: why this section can disconfirm its targets",
             "alternatives": [{"design": "an alternative section design", "rejected_because": "..."}]}},
  {"id": "X", "kind": "wrapup", "title": "...", "minutes": 5, "targets": [], "disconfirming_signal": "",
   "questions": [{"text": "...", "probes": []}], "trace": {"why": "...", "alternatives": []}}
]}"""


def _design_rules(report: Report) -> list[str]:
    b = report.brief
    assumptions = [f"- {a.id} ({a.stakes} stakes): {a.statement}"
                   + (f" [source: {a.source}]" if a.source else "") for a in b.assumptions] or ["- none supplied"]
    evidence = [f"- {e.id}{' (synthetic ancestry)' if e.syntheticity > 0 else ''}: {e.text}"
                for e in b.prior_evidence]
    parts = [
        "You are helping a human researcher design a discussion guide. Design it so that every "
        "core section exists because of what it could disconfirm: it puts one or more of the "
        "assumptions below at risk, and it says what a participant would say or do that weakens "
        "them. Each section carries a short written design rationale so the researcher can judge "
        "it.\n",
        "Rules:",
        "- Every core section targets at least one assumption id from the list below, and only those ids.",
        "- Every assumption is targeted by at least one section; high-stakes assumptions by two, "
        "from different angles.",
        "- 'disconfirming_signal' names something observable in the session (a behaviour, a "
        "workaround, a recent incident, an account), not the assumption with 'not' added.",
        "- Questions ask about recent, specific past behaviour. One ask per question. No leading "
        "phrasing, no hypothetical future ('would you use', 'if we built'), and never restate "
        "the assumption to the participant. Open each core section with an open question.",
        "- Warm-up first, wrap-up last. Minutes across all sections sum to the session length.",
        "- 'trace.why' is the section's design rationale: why it can disconfirm its targets. "
        "'trace.alternatives' names one or two alternative section designs and why each would be "
        "weaker at disconfirming them.",
        "- Never invent evidence, participants, quotes, statistics or citations.",
        "- Do not say whether any assumption is true, and do not score or rank the guide. The "
        "researcher decides.\n",
        f"Goal: {b.goal or 'not stated'}",
        f"Audience: {b.audience or 'not stated'}",
        f"Method: {b.method}",
        f"Session length: {f'{b.session_minutes:g} minutes' if b.session_minutes else 'not stated (use 60)'}\n",
        "Assumptions:", *assumptions,
    ]
    if evidence:
        parts += ["", "Prior evidence (context only; do not quote it to participants):", *evidence]
    draft = report.check_for("human")
    if draft:
        parts += ["", "The researcher's own draft guide, with the rule-based findings it fired. "
                  "Design your guide as a revision of it: keep what works, fix what the findings name.",
                  json.dumps([_section_json(s) for s in draft.guide.sections], indent=1),
                  "Findings:", *([f"- {f.rule_id} @ {f.location}: {f.message}" for f in draft.findings] or ["- none"])]
    return parts


def build_prompt(report: Report) -> str:
    return "\n".join(_design_rules(report) + ["", "Return JSON only, in this shape:", _SCHEMA_HINT])


_LINE_HINT = (
    '{"id": "W", "kind": "warmup", "title": "...", "minutes": 5, "targets": [], "disconfirming_signal": "", '
    '"questions": [{"text": "...", "probes": ["..."]}], "trace": {"why": "...", "alternatives": []}}\n'
    '{"id": "S1", "kind": "core", "title": "...", "minutes": 15, "targets": ["A1"], '
    '"disconfirming_signal": "what a participant would say or do that weakens A1", '
    '"questions": [{"text": "...", "probes": ["..."]}], "trace": {"why": "design rationale: why this section can '
    'disconfirm its targets", "alternatives": [{"design": "an alternative section design", "rejected_because": "..."}]}}'
)


def build_stream_prompt(report: Report) -> str:
    """The same design rules, with one section per line so each can be shown as it arrives."""
    return "\n".join(_design_rules(report) + [
        "", "Output format: one JSON object per line, one line per section, in session order, warm-up "
        "first and wrap-up last. No surrounding array, no code fences, no text before or after. Each "
        "line looks like this:", _LINE_HINT])


def _section_json(s) -> dict[str, Any]:
    return {"id": s.id, "kind": s.kind, "title": s.title, "minutes": s.minutes, "targets": s.targets,
            "disconfirming_signal": s.disconfirming_signal,
            "questions": [{"text": q.text, "probes": q.probes} for q in s.questions]}


def parse_reply(text: str, model: str):
    """Parse the model's JSON reply into a model-origin Guide, or None if nothing usable came back."""
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    data: Any = json.loads(m.group(0))
    guide = parse_guide(data, "model", model=model)
    return guide if guide.sections else None


def enrich(report: Report, model: Optional[str] = None) -> Report:
    """Return a copy of the report with the engine-verified model guide leading.

    On any failure the returned report equals the input apart from `model_note`.
    """
    model = resolve_model(model)
    try:
        guide = parse_reply(_call_model(build_prompt(report), model), model)
    except ModelRefused as exc:
        guide, reason = None, f"no content: {str(exc)[:160]}"
    except Exception as exc:  # fall back to the --no-llm scaffold and verifier
        guide, reason = None, type(exc).__name__
    else:
        reason = "" if guide else "unusable reply"
    if guide is None:
        out = copy.deepcopy(report)
        out.model_note = f"model unavailable ({model}, {reason}); showing the --no-llm scaffold and verifier"
        return out
    out = add_guide(report, guide, first=True)
    out.model = model
    return out


# ----------------------------------------------------------------------------- streaming
@dataclass
class StreamEvent:
    """One step of a streamed draft: "progress" (text arriving for `section_id`), "section"
    (a complete section), "done", or "failed" (with a reason)."""

    kind: str
    section: Optional[Section] = None
    section_id: str = ""
    reason: str = ""
    dropped: list[str] = field(default_factory=list)


def _stream_model(prompt: str, model: str) -> Iterator[str]:
    """Yield text chunks from a streamed completion. Raises ModelRefused on a refusal."""
    import litellm  # lazy: --no-llm paths never import it

    with _silenced():
        it = iter(litellm.completion(model=model, messages=[{"role": "user", "content": prompt}],
                                     max_tokens=MAX_TOKENS, stream=True))
    got_text = False
    while True:
        # Silence each fetch, never the consumer: a generator suspended inside redirect_stdout
        # would swallow the caller's own output.
        with _silenced():
            try:
                chunk = next(it)
            except StopIteration:
                break
        choice = chunk["choices"][0]
        delta = choice.get("delta") if hasattr(choice, "get") else getattr(choice, "delta", None)
        text = (delta.get("content") if hasattr(delta, "get") else getattr(delta, "content", None)) if delta else None
        if text:
            got_text = True
            yield text
        finish = choice.get("finish_reason") if hasattr(choice, "get") else getattr(choice, "finish_reason", None)
        if finish in ("content_filter", "refusal") and not got_text:
            raise ModelRefused(f"refused ({finish})")
    if not got_text:
        raise ModelRefused("empty reply")


_ID_IN_PROGRESS = re.compile(r'"id"\s*:\s*"([^"]+)"')


def _parse_line(line: str, n: int) -> tuple[Optional[Section], list[str]]:
    line = line.strip().rstrip(",")
    if not line or line.startswith("```") or not line.startswith("{"):
        return None, []
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None, []
    if not isinstance(obj, dict) or "sections" in obj:
        return None, []
    if not str(obj.get("id") or "").strip():
        obj["id"] = f"S{n}"
    g = parse_guide([obj], "model")
    return (g.sections[0] if g.sections else None), g.dropped


def stream_sections(report: Report, model: Optional[str] = None,
                    _chunks: Optional[Iterator[str]] = None) -> Iterator[StreamEvent]:
    """Stream a model guide section by section.

    Yields "progress" while a section's line is arriving, "section" when it is complete,
    then "done", or "failed" with a reason if the model refuses, errors or returns nothing
    usable. Sections that already arrived stay valid after a failure. `_chunks` replaces
    the model call in tests.
    """
    model = resolve_model(model)
    buf, n, whole = "", 0, ""
    try:
        for text in (_chunks if _chunks is not None else _stream_model(build_stream_prompt(report), model)):
            buf += text
            whole += text
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                sec, dropped = _parse_line(line, n + 1)
                if sec:
                    n += 1
                    yield StreamEvent("section", section=sec, dropped=dropped)
            m = _ID_IN_PROGRESS.search(buf)
            yield StreamEvent("progress", section_id=m.group(1) if m else f"section {n + 1}")
        sec, dropped = _parse_line(buf, n + 1)
        if sec:
            n += 1
            yield StreamEvent("section", section=sec, dropped=dropped)
        if n == 0:
            # The model ignored the line format and sent one JSON object: accept that too.
            g = parse_reply(whole, model) if whole.strip() else None
            for sec in (g.sections if g else []):
                n += 1
                yield StreamEvent("section", section=sec)
        yield StreamEvent("done") if n else StreamEvent("failed", reason="unusable reply")
    except ModelRefused as exc:
        yield StreamEvent("failed", reason=f"no content: {str(exc)[:160]}")
    except Exception as exc:  # the sections already yielded stand
        yield StreamEvent("failed", reason=type(exc).__name__)


def guide_from_stream(report: Report, sections: list[Section], model: str, dropped: list[str],
                      incomplete: bool = False, note: str = "") -> Report:
    """The report with the streamed sections as the leading model guide, verified by the engine.

    With no sections, the report is returned with a model note and no model guide.
    """
    model = resolve_model(model)
    if not sections:
        out = copy.deepcopy(report)
        out.model_note = (f"model unavailable ({model}, {note or 'no sections arrived'}); "
                          "showing the --no-llm scaffold and verifier")
        return out
    guide = Guide(origin="model", sections=copy.deepcopy(sections), model=model, dropped=list(dropped),
                  incomplete=incomplete, note=note)
    out = add_guide(report, guide, first=True)
    out.model = model
    return out


# ----------------------------------------------------------------------------- proposals
class ModelUnavailable(RuntimeError):
    """A proposal could not be made: the reason is shown to the researcher."""


def _findings_lines(findings: list[Finding]) -> list[str]:
    return [f"- {f.rule_id} @ {f.location}: {f.message}" for f in findings] or ["- none"]


def build_section_prompt(report: Report, section: Section, instruction: str, findings: list[Finding]) -> str:
    b = report.brief
    assumptions = [f"- {a.id} ({a.stakes} stakes): {a.statement}" for a in b.assumptions] or ["- none"]
    return "\n".join([
        "You are helping a human researcher revise one section of a discussion guide. Apply their "
        "instruction to this section and nothing else. Keep the section's id and kind. Keep every "
        "core section targeting assumptions from the list, with a disconfirming signal that names "
        "something observable in the session.\n",
        "Rules:",
        "- Questions ask about recent, specific past behaviour, one ask per question, no leading "
        "phrasing, no hypothetical future, and never restate the assumption to the participant.",
        "- Never invent evidence, participants, quotes, statistics or citations.",
        "- Do not say whether any assumption is true, and do not score or rate anything.",
        "- 'rationale' is a short written note for the researcher on what you changed and why.\n",
        f"Researcher's instruction: {instruction}\n",
        "Assumptions:", *assumptions, "",
        "Current section:", json.dumps(_section_json(section), indent=1), "",
        "Rule-based findings on the current section:", *_findings_lines(findings), "",
        'Return JSON only: {"section": {same fields as the current section}, "rationale": "..."}',
    ])


def build_guide_prompt(report: Report, guide: Guide, instruction: str, findings: list[Finding]) -> str:
    b = report.brief
    assumptions = [f"- {a.id} ({a.stakes} stakes): {a.statement}" for a in b.assumptions] or ["- none"]
    session = f"{b.session_minutes:g} minutes" if b.session_minutes else "not stated"
    return "\n".join([
        "You are helping a human researcher revise a discussion guide. Apply their instruction "
        "to the guide. Return only the sections you change, each with its existing id and kind. "
        "Do not add or remove sections.\n",
        "Rules:",
        "- Keep every core section targeting assumptions from the list, with a disconfirming signal "
        "that names something observable in the session.",
        "- Questions ask about recent, specific past behaviour, one ask per question, no leading "
        "phrasing, no hypothetical future, and never restate the assumption to the participant.",
        "- Never invent evidence, participants, quotes, statistics or citations.",
        "- Do not say whether any assumption is true, and do not score or rate anything.",
        "- 'rationale' is a short written note for the researcher on what you changed and why.\n",
        f"Researcher's instruction: {instruction}\n",
        f"Session length: {session}",
        "Assumptions:", *assumptions, "",
        "Current guide:", json.dumps([_section_json(s) for s in guide.sections], indent=1), "",
        "Rule-based findings on the current guide:", *_findings_lines(findings), "",
        'Return JSON only: {"sections": [changed sections only], "rationale": "..."}',
    ])


def _json_object(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        raise ModelUnavailable("unusable reply")
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        raise ModelUnavailable("unusable reply") from None
    if not isinstance(data, dict):
        raise ModelUnavailable("unusable reply")
    return data


def _call_for_proposal(prompt: str, model: str) -> dict[str, Any]:
    try:
        return _json_object(_call_model(prompt, model))
    except ModelUnavailable:
        raise
    except ModelRefused as exc:
        raise ModelUnavailable(f"no content: {str(exc)[:160]}") from None
    except Exception as exc:
        raise ModelUnavailable(type(exc).__name__) from None


def _conform(proposed: Section, current: Section) -> Section:
    """Keep the identity of the section being revised: id, kind, origin and trace."""
    proposed.id, proposed.kind, proposed.origin, proposed.trace = current.id, current.kind, current.origin, current.trace
    return proposed


def propose_section(report: Report, section: Section, instruction: str, findings: list[Finding],
                    model: Optional[str] = None) -> tuple[Section, str]:
    """The model's proposed revision of one section, and its rationale. Raises ModelUnavailable."""
    model = resolve_model(model)
    data = _call_for_proposal(build_section_prompt(report, section, instruction, findings), model)
    raw = data.get("section")
    g = parse_guide([raw] if isinstance(raw, dict) else [], section.origin)
    if not g.sections:
        raise ModelUnavailable("unusable reply")
    return _conform(g.sections[0], section), str(data.get("rationale") or "").strip()


def propose_guide(report: Report, gc: GuideCheck, instruction: str, model: Optional[str] = None,
                  current: Optional[list[Section]] = None) -> tuple[list[Section], str]:
    """The model's proposed changes to the guide (changed sections only) and its rationale.

    `current` is the guide as the researcher now sees it (with their revisions applied).
    Sections the model invents are ignored: a guide proposal revises existing sections only.
    Raises ModelUnavailable.
    """
    model = resolve_model(model)
    shown = current or gc.guide.sections
    guide = Guide(origin=gc.guide.origin, sections=shown, model=gc.guide.model)
    data = _call_for_proposal(build_guide_prompt(report, guide, instruction, gc.findings), model)
    by_id = {s.id: s for s in shown}
    g = parse_guide(data.get("sections") if isinstance(data.get("sections"), list) else [], gc.guide.origin)
    changed = [_conform(s, by_id[s.id]) for s in g.sections if s.id in by_id]
    changed = [s for s in changed if edit_between(by_id[s.id], s)]  # drop sections sent back unchanged
    if not changed:
        raise ModelUnavailable("the model proposed no changes to existing sections")
    return changed, str(data.get("rationale") or "").strip()


__all__ = ["DEFAULT_MODEL", "EDITABLE_FIELDS", "ModelRefused", "ModelUnavailable", "StreamEvent", "enrich",
           "guide_from_stream", "propose_guide", "propose_section", "resolve_model", "stream_sections"]
