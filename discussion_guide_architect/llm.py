"""Model layer for discussion-guide-architect.

The model's guide is the product. A reasoning model designs a discussion guide from the
brief: each core section names the assumptions it puts at risk, what a participant would
say or do that weakens them, its questions and probes, its minutes, and a deliberation
trace (why this section, which alternative designs were weaker and why). The engine, not
a model, then verifies the guide with the same rules it applies to a human draft. Any
score, confidence or verdict the model returns is dropped and listed.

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
from typing import Any, Optional

from .engine import add_guide, parse_guide
from .models import Report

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


def build_prompt(report: Report) -> str:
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
    parts += ["", "Return JSON only, in this shape:", _SCHEMA_HINT]
    return "\n".join(parts)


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
