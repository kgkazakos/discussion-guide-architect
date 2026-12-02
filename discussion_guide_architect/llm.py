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

If a model call fails or its reply is unusable, the report falls back to the --no-llm
scaffold and verifier, with a visible note that names the error. Model errors are never
swallowed. This module never reads back into or mutates any value the engine computed.

Reasoning effort is set explicitly (--effort, then CPR_LLM_EFFORT, then "medium") and sent
through litellm's `reasoning_effort`, which litellm translates for each provider. It is sent
only to models litellm marks as reasoning-capable. No sampling parameters (temperature, top_p,
top_k) are ever sent.

Every model call has a hard wall-clock limit (--timeout, then CPR_LLM_TIMEOUT, then 300 s). For
a streamed guide it covers the whole call, from the request to the last chunk. On timeout the
result falls back exactly as for any other model error, with a note that says the call timed out.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from .engine import EDITABLE_FIELDS, add_guide, edit_between, parse_guide
from .models import Finding, Guide, GuideCheck, Report, Section

DEFAULT_MODEL = "anthropic/claude-opus-5-5"  # reasoning is the product: default to the strongest reasoner
MODEL_ENV = "CPR_LLM_MODEL"
# Thinking counts against max_tokens on Anthropic: leave room for high-effort reasoning.
MAX_TOKENS = 32000
EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "medium"
EFFORT_ENV = "CPR_LLM_EFFORT"
DEFAULT_TIMEOUT = 300.0  # seconds of wall-clock time per model call
TIMEOUT_ENV = "CPR_LLM_TIMEOUT"
_KEYLIKE = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,})")


def resolve_model(model: Optional[str] = None) -> str:
    """Any litellm-routable id. Precedence: --model, then CPR_LLM_MODEL, then the default."""
    return model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL


def resolve_effort(effort: Optional[str] = None) -> str:
    """Reasoning effort. Precedence: --effort, then CPR_LLM_EFFORT, then the default (medium)."""
    if effort:
        if effort not in EFFORTS:
            raise ValueError(f"Unknown reasoning effort {effort!r}; use one of {', '.join(EFFORTS)}.")
        return effort
    env = (os.environ.get(EFFORT_ENV) or "").strip().lower()
    if env:
        if env not in EFFORTS:
            raise ValueError(f"{EFFORT_ENV}={env!r} is not a reasoning effort; use one of {', '.join(EFFORTS)}.")
        return env
    return DEFAULT_EFFORT


def resolve_timeout(timeout: Optional[float] = None) -> float:
    """Wall-clock seconds per model call. Precedence: --timeout, then CPR_LLM_TIMEOUT, then 300."""
    raw: Any = timeout if timeout is not None else (os.environ.get(TIMEOUT_ENV) or "").strip()
    if raw is None or raw == "":
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Timeout must be a number of seconds, got {raw!r} (from {TIMEOUT_ENV} or --timeout).") from None
    if not (0 < value < float("inf")):
        raise ValueError(f"Timeout must be a finite number above 0 seconds, got {raw!r} (from {TIMEOUT_ENV} or --timeout).")
    return value


class CallTimeout(TimeoutError):
    """The model call did not finish within the wall-clock limit."""


def _timed_out(seconds: float) -> CallTimeout:
    return CallTimeout(f"no reply within {seconds:g} s (the time limit; raise it with --timeout or {TIMEOUT_ENV})")


def _with_deadline(fn, seconds: float):
    """Run fn() and wait at most `seconds` of wall-clock time for it.

    litellm's own `timeout` bounds each network read, so a connection that stalls while still
    open can run far past it. This is a real limit: fn runs in a daemon thread and is abandoned
    when time is up. It works off the main thread too (Streamlit), so no signals.
    """
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # handed to the caller below
            box["error"] = exc

    worker = threading.Thread(target=run, name="dga-model-call", daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise _timed_out(seconds)
    if "error" in box:
        raise box["error"]
    return box["value"]


def _stream_with_deadline(open_stream, seconds: float) -> Iterator[Any]:
    """Yield the chunks of open_stream() until the stream ends or `seconds` of wall-clock time pass.

    The limit covers the whole call, from the request to the last chunk: a daemon thread makes
    the request and iterates the stream onto a queue, and this side waits on the queue only
    for the time that is left. Each wait is silenced (litellm banners); the consumer never is.
    """
    q: queue.Queue = queue.Queue()

    def run() -> None:
        try:
            for chunk in open_stream():
                q.put(("chunk", chunk))
            q.put(("end", None))
        except BaseException as exc:  # handed to the consumer below
            q.put(("error", exc))

    deadline = time.monotonic() + seconds
    threading.Thread(target=run, name="dga-model-stream", daemon=True).start()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _timed_out(seconds)
        with _silenced():
            try:
                kind, value = q.get(timeout=remaining)
            except queue.Empty:
                kind, value = "timeout", None
        if kind == "timeout":
            raise _timed_out(seconds)
        if kind == "error":
            raise value
        if kind == "end":
            return
        yield value


def _reasoning_kwargs(model: str, effort: Optional[str]) -> dict[str, Any]:
    """`reasoning_effort` for reasoning-capable models; nothing for the rest (for example Ollama)."""
    if not effort:
        return {}
    try:
        import litellm  # lazy: --no-llm paths never import it

        with _silenced():  # litellm prints a provider banner for ids it does not know

            ok = bool(litellm.supports_reasoning(model=model))
    except Exception:
        ok = False
    return {"reasoning_effort": effort} if ok else {}


def sent_effort(model: str, effort: Optional[str]) -> Optional[str]:
    """The effort a call to `model` actually sends, or None when it sends none."""
    return _reasoning_kwargs(model, effort).get("reasoning_effort")


def new_usage() -> dict[str, int]:
    return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _add_usage(acc: Optional[dict[str, int]], usage: Any) -> None:
    """Add one call's token usage (as the provider reported it through litellm) to `acc`."""
    if acc is None:
        return
    acc["calls"] += 1
    if usage is None:
        return
    acc["input_tokens"] += int(_get(usage, "prompt_tokens") or 0)
    acc["output_tokens"] += int(_get(usage, "completion_tokens") or 0)
    acc["reasoning_tokens"] += int(_get(_get(usage, "completion_tokens_details"), "reasoning_tokens") or 0)


def _clean(text: Any, limit: int = 1000) -> str:
    """One line, key-like strings redacted, at most `limit` characters."""
    return _KEYLIKE.sub("[redacted]", " ".join(str(text).split()))[:limit]


def failure_note(model: str, exc: BaseException) -> str:
    """The note shown when a model call fails: it always names the error."""
    if isinstance(exc, ModelRefused):
        return f"model returned no content ({model}): {_clean(exc)}"
    return f"model call failed ({model}): {type(exc).__name__}: {_clean(exc)}"


def unusable_note(model: str, reason: str) -> str:
    return f"model reply unusable ({model}): {_clean(reason)}"


@contextlib.contextmanager
def _silenced():
    """litellm prints banners to stdout/stderr that corrupt JSON output. Swallow them."""
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def _call_model(prompt: str, model: str, effort: Optional[str] = None,
                usage: Optional[dict[str, int]] = None, timeout: Optional[float] = None) -> str:
    """One model call. Raises ModelRefused on no content and CallTimeout when the limit passes."""
    import litellm  # lazy: --no-llm paths never import it

    seconds = resolve_timeout(timeout)
    extra = _reasoning_kwargs(model, effort)
    with _silenced():
        resp = _with_deadline(lambda: litellm.completion(
            model=model, messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS, timeout=seconds, **extra), seconds)
    _add_usage(usage, _get(resp, "usage"))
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


def _fallback(report: Report, note: str) -> Report:
    out = copy.deepcopy(report)
    out.model_note = note
    return out


def enrich(report: Report, model: Optional[str] = None, effort: Optional[str] = None,
           timeout: Optional[float] = None) -> Report:
    """Return a copy of the report with the engine-verified model guide leading.

    On any failure the returned report equals the input apart from `model_note`, which names
    the error.
    """
    model, effort, timeout = resolve_model(model), resolve_effort(effort), resolve_timeout(timeout)
    usage = new_usage()
    try:
        text = _call_model(build_prompt(report), model, effort=effort, usage=usage, timeout=timeout)
    except Exception as exc:  # fall back to the --no-llm scaffold and verifier, and say why
        return _fallback(report, failure_note(model, exc))
    try:
        guide = parse_reply(text, model)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        return _fallback(report, unusable_note(model, f"not valid JSON: {exc}"))
    if guide is None:
        return _fallback(report, unusable_note(model, "no JSON object with guide sections in the reply"))
    out = add_guide(report, guide, first=True)
    out.model = model
    out.effort = sent_effort(model, effort)
    out.usage = usage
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


def _stream_model(prompt: str, model: str, effort: Optional[str] = None,
                  usage: Optional[dict[str, int]] = None, timeout: Optional[float] = None) -> Iterator[str]:
    """Yield text chunks from a streamed completion. Raises ModelRefused on a refusal and
    CallTimeout when the wall-clock limit passes before the last chunk.

    Token usage arrives on the final chunk and is added to `usage` when the stream ends.
    """
    import litellm  # lazy: --no-llm paths never import it

    seconds = resolve_timeout(timeout)
    extra = _reasoning_kwargs(model, effort)

    def open_stream():
        return iter(litellm.completion(model=model, messages=[{"role": "user", "content": prompt}],
                                       max_tokens=MAX_TOKENS, stream=True, stream_options={"include_usage": True},
                                       timeout=seconds, **extra))

    got_text, last_usage = False, None
    try:
        # The fetches are silenced inside _stream_with_deadline, never the consumer: a generator
        # suspended inside redirect_stdout would swallow the caller's own output.
        for chunk in _stream_with_deadline(open_stream, seconds):
            last_usage = _get(chunk, "usage") or last_usage
            choices = _get(chunk, "choices") or []
            if not choices:  # the final usage-only chunk carries no choice
                continue
            choice = choices[0]
            delta = _get(choice, "delta")
            text = _get(delta, "content") if delta else None
            if text:
                got_text = True
                yield text
            finish = _get(choice, "finish_reason")
            if finish in ("content_filter", "refusal") and not got_text:
                raise ModelRefused(f"refused ({finish})")
    finally:
        _add_usage(usage, last_usage)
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
                    _chunks: Optional[Iterator[str]] = None, effort: Optional[str] = None,
                    usage: Optional[dict[str, int]] = None,
                    timeout: Optional[float] = None) -> Iterator[StreamEvent]:
    """Stream a model guide section by section.

    Yields "progress" while a section's line is arriving, "section" when it is complete,
    then "done", or "failed" with a reason that names the error if the model refuses, errors
    or returns nothing usable. Sections that already arrived stay valid after a failure.
    Token usage is added to `usage`. `_chunks` replaces the model call in tests.
    A line still arriving when the stream fails or times out is never parsed into a section.
    """
    model, effort = resolve_model(model), resolve_effort(effort)
    buf, n, whole = "", 0, ""
    try:
        # Inside the try: a bad CPR_LLM_TIMEOUT becomes a failure that names the error (the app).
        timeout = resolve_timeout(timeout)
        chunks = _chunks if _chunks is not None else _stream_model(build_stream_prompt(report), model,
                                                                    effort=effort, usage=usage, timeout=timeout)
        for text in chunks:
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
        yield StreamEvent("done") if n else StreamEvent(
            "failed", reason=unusable_note(model, "no guide sections in the reply"))
    except Exception as exc:  # the sections already yielded stand; the reason names the error
        yield StreamEvent("failed", reason=failure_note(model, exc))


def guide_from_stream(report: Report, sections: list[Section], model: str, dropped: list[str],
                      incomplete: bool = False, note: str = "", effort: Optional[str] = None,
                      usage: Optional[dict[str, int]] = None) -> Report:
    """The report with the streamed sections as the leading model guide, verified by the engine.

    With no sections, the report is returned with a model note (the stream's failure reason,
    when there is one) and no model guide. `effort` is the effort the stream actually sent.
    """
    model = resolve_model(model)
    if not sections:
        return _fallback(report, note or unusable_note(model, "no sections arrived"))
    guide = Guide(origin="model", sections=copy.deepcopy(sections), model=model, dropped=list(dropped),
                  incomplete=incomplete, note=note)
    out = add_guide(report, guide, first=True)
    out.model = model
    out.effort = effort
    out.usage = dict(usage) if usage else None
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


def _json_object(text: str, model: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        raise ModelUnavailable(unusable_note(model, "no JSON object in the reply"))
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise ModelUnavailable(unusable_note(model, f"not valid JSON: {exc}")) from None
    if not isinstance(data, dict):
        raise ModelUnavailable(unusable_note(model, "the reply is not a JSON object"))
    return data


def _call_for_proposal(prompt: str, model: str, effort: Optional[str] = None,
                       timeout: Optional[float] = None) -> dict[str, Any]:
    try:
        text = _call_model(prompt, model, effort=resolve_effort(effort), timeout=resolve_timeout(timeout))
    except Exception as exc:
        raise ModelUnavailable(failure_note(model, exc)) from None
    return _json_object(text, model)


def _conform(proposed: Section, current: Section) -> Section:
    """Keep the identity of the section being revised: id, kind, origin and trace."""
    proposed.id, proposed.kind, proposed.origin, proposed.trace = current.id, current.kind, current.origin, current.trace
    return proposed


def propose_section(report: Report, section: Section, instruction: str, findings: list[Finding],
                    model: Optional[str] = None, effort: Optional[str] = None,
                    timeout: Optional[float] = None) -> tuple[Section, str]:
    """The model's proposed revision of one section, and its rationale. Raises ModelUnavailable."""
    model = resolve_model(model)
    data = _call_for_proposal(build_section_prompt(report, section, instruction, findings), model, effort, timeout)
    raw = data.get("section")
    g = parse_guide([raw] if isinstance(raw, dict) else [], section.origin)
    if not g.sections:
        raise ModelUnavailable(unusable_note(model, "no usable 'section' in the reply"))
    return _conform(g.sections[0], section), str(data.get("rationale") or "").strip()


def propose_guide(report: Report, gc: GuideCheck, instruction: str, model: Optional[str] = None,
                  current: Optional[list[Section]] = None,
                  effort: Optional[str] = None, timeout: Optional[float] = None) -> tuple[list[Section], str]:
    """The model's proposed changes to the guide (changed sections only) and its rationale.

    `current` is the guide as the researcher now sees it (with their revisions applied).
    Sections the model invents are ignored: a guide proposal revises existing sections only.
    Raises ModelUnavailable.
    """
    model = resolve_model(model)
    shown = current or gc.guide.sections
    guide = Guide(origin=gc.guide.origin, sections=shown, model=gc.guide.model)
    data = _call_for_proposal(build_guide_prompt(report, guide, instruction, gc.findings), model, effort, timeout)
    by_id = {s.id: s for s in shown}
    g = parse_guide(data.get("sections") if isinstance(data.get("sections"), list) else [], gc.guide.origin)
    changed = [_conform(s, by_id[s.id]) for s in g.sections if s.id in by_id]
    changed = [s for s in changed if edit_between(by_id[s.id], s)]  # drop sections sent back unchanged
    if not changed:
        raise ModelUnavailable("the model proposed no changes to existing sections")
    return changed, str(data.get("rationale") or "").strip()


__all__ = ["DEFAULT_EFFORT", "DEFAULT_MODEL", "DEFAULT_TIMEOUT", "EDITABLE_FIELDS", "EFFORTS", "CallTimeout",
           "ModelRefused", "ModelUnavailable", "StreamEvent", "enrich", "failure_note", "guide_from_stream",
           "new_usage", "propose_guide", "propose_section", "resolve_effort", "resolve_model", "resolve_timeout",
           "sent_effort", "stream_sections"]
