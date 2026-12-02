"""Deterministic core. Runs with no model (--no-llm).

Parses a brief, checks its readiness, builds a scaffold guide, and verifies any guide
(the researcher's draft, the scaffold or a model guide) with the same rules. It also
applies the researcher's accept / revise / reject decisions. Same input, same output.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable, Optional

from .models import (
    DEFAULT_SESSION_MINUTES,
    EDITABLE_FIELDS,
    GROUNDING_FACTORS,
    KINDS,
    ORIGIN_LABEL,
    STAKES,
    STAKES_WEIGHT,
    SYNTHETIC_KEY,
    SYNTHETIC_THRESHOLD,
    TIME_TOLERANCE,
    TOOL_NAME,
    Alternative,
    Assumption,
    Brief,
    Decision,
    EvidenceItem,
    Finding,
    Guide,
    GuideCheck,
    Question,
    Report,
    Section,
    Trace,
)

_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
_STOPWORDS = frozenset("""
a an the and or but if then than so of to in on at by for with from into onto about as
is are was were be been being am do does did done have has had having i me my we our us
you your yours they them their it its this that these those there here what which who whom
when where why how all any some each more most other such only own same too very can could
will would should may might must shall just also up down out over under again once one
s t get got make made thing things way lot really much many
""".split())
_NEGATORS = frozenset({"not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
                       "cannot", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't",
                       "weren't", "won't", "wouldn't", "can't", "couldn't", "haven't", "hasn't"})
_EVALUATIVE = frozenset({"like", "love", "hate", "want", "prefer", "enjoy", "care", "value",
                         "appreciate", "dislike", "wish"})
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _stem(w: str) -> str:
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _words(text: str) -> list[str]:
    return _WORD.findall((text or "").lower().replace("’", "'"))


def content_tokens(text: str) -> set[str]:
    """Lower-cased, lightly stemmed content words. Negators and stopwords removed."""
    return {_stem(w) for w in _words(text) if w not in _STOPWORDS and w not in _NEGATORS and len(w) > 1}


def _has_negator(text: str) -> bool:
    return any(w in _NEGATORS or w.endswith("n't") for w in _words(text))


# --------------------------------------------------------------------------- #
# Synthetic ancestry (prior evidence only)
# --------------------------------------------------------------------------- #
def syntheticity(entry: Any, _path: frozenset[int] = frozenset()) -> float:
    """Share of an artifact that is synthetic, read recursively from `_cpr_synthetic`.

    Human source (no block) -> 0.0. Synthetic with no ancestry -> 1.0. Otherwise
    g * mean(parent syntheticity) + (1 - g), with g the human_grounding factor.
    A cycle in the ancestry counts as fully synthetic.
    """
    block = entry.get(SYNTHETIC_KEY) if isinstance(entry, dict) and SYNTHETIC_KEY in entry else entry
    if not isinstance(block, dict) or not any(k in block for k in ("tool", "ancestry", "human_grounding", "model")):
        return 0.0
    if id(entry) in _path:
        return 1.0
    ancestry = block.get("ancestry") or []
    if not isinstance(ancestry, list):
        ancestry = [ancestry]
    if not ancestry:
        return 1.0
    g = GROUNDING_FACTORS.get(str(block.get("human_grounding", "none")).strip().lower(), 0.0)
    path = _path | {id(entry)}
    parent_mean = sum(syntheticity(p, path) for p in ancestry) / len(ancestry)
    return round(max(0.0, min(1.0, g * parent_mean + (1.0 - g))), 6)


def synthetic_share(evidence: list[EvidenceItem]) -> Optional[float]:
    if not evidence:
        return None
    return round(sum(e.syntheticity for e in evidence) / len(evidence), 6)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _num(value: Any) -> Optional[float]:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if n >= 0 else None


def _str(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    return list(dict.fromkeys(_str(v) for v in value if _str(v)))


_SECTION_KEYS = {"id", "title", "kind", "minutes", "targets", "disconfirming_signal", "questions",
                 "trace", "origin"}
_GUIDE_KEYS = {"sections", "origin", "model"}


def parse_question(raw: Any) -> Optional[Question]:
    if isinstance(raw, dict):
        text = _str(raw.get("text") or raw.get("question"))
        probes = _str_list(raw.get("probes"))
    else:
        text, probes = _str(raw), []
    return Question(text=text, probes=probes) if text else None


def parse_trace(raw: Any) -> Optional[Trace]:
    if not isinstance(raw, dict):
        return Trace(why=_str(raw)) if _str(raw) else None
    alts = []
    for a in raw.get("alternatives") or []:
        if isinstance(a, dict) and _str(a.get("design")):
            alts.append(Alternative(design=_str(a.get("design")), rejected_because=_str(a.get("rejected_because"))))
        elif isinstance(a, str) and a.strip():
            alts.append(Alternative(design=a.strip()))
    why = _str(raw.get("why"))
    return Trace(why=why, alternatives=alts) if (why or alts) else None


def parse_guide(raw: Any, origin: str, model: Optional[str] = None) -> Guide:
    """Parse a guide from a list of sections or {"sections": [...]}. Unused fields are listed in `dropped`."""
    dropped: list[str] = []
    if isinstance(raw, dict):
        dropped += sorted(k for k in raw if k not in _GUIDE_KEYS)
        raw = raw.get("sections") or []
    sections = []
    for i, s in enumerate(raw if isinstance(raw, list) else [], start=1):
        if not isinstance(s, dict):
            continue
        sid = _str(s.get("id")) or f"S{i}"
        dropped += [f"{sid}.{k}" for k in sorted(s) if k not in _SECTION_KEYS]
        kind = _str(s.get("kind")).lower()
        questions = [q for q in (parse_question(r) for r in (s.get("questions") or [])) if q]
        sections.append(Section(
            id=sid,
            title=_str(s.get("title")) or sid,
            kind=kind if kind in KINDS else "core",
            minutes=_num(s.get("minutes")),
            targets=_str_list(s.get("targets")),
            disconfirming_signal=_str(s.get("disconfirming_signal")),
            questions=questions,
            trace=parse_trace(s.get("trace")),
            origin=origin,
        ))
    return Guide(origin=origin, sections=sections, model=model, dropped=dropped)


def parse_brief(doc: dict[str, Any]) -> tuple[Brief, list[Finding]]:
    """Parse a brief. Returns the brief and MISSING_ID findings for items given positional ids."""
    findings: list[Finding] = []
    assumptions = []
    for i, a in enumerate(doc.get("assumptions") or [], start=1):
        if isinstance(a, str):
            a = {"statement": a}
        if not isinstance(a, dict):
            continue
        aid = _str(a.get("id"))
        if not aid:
            aid = f"A{i}"
            findings.append(Finding("MISSING_ID", "medium", f"Assumption {i} has no id; using {aid}.", aid))
        stakes = _str(a.get("stakes")).lower()
        assumptions.append(Assumption(id=aid, statement=_str(a.get("statement")),
                                      stakes=stakes if stakes in STAKES else "medium",
                                      source=_str(a.get("source")) or None))
    evidence = []
    for i, e in enumerate(doc.get("prior_evidence") or [], start=1):
        if not isinstance(e, dict):
            continue
        eid = _str(e.get("id"))
        if not eid:
            eid = f"E{i}"
            findings.append(Finding("MISSING_ID", "medium", f"Evidence item {i} has no id; using {eid}.", eid))
        evidence.append(EvidenceItem(id=eid, text=_str(e.get("text")), syntheticity=syntheticity(e)))
    draft_raw = doc.get("guide")
    brief = Brief(
        goal=_str(doc.get("goal")),
        audience=_str(doc.get("audience")),
        method=_str(doc.get("method")) or "semi-structured interview",
        session_minutes=_num(doc.get("session_minutes")),
        study_id=_str(doc.get("study_id")),
        researcher_id=_str(doc.get("researcher_id")),
        assumptions=assumptions,
        prior_evidence=evidence,
        draft=parse_guide(draft_raw, "human") if draft_raw else None,
    )
    return brief, findings


# --------------------------------------------------------------------------- #
# Brief readiness
# --------------------------------------------------------------------------- #
def _duplicates(ids: Iterable[str]) -> list[str]:
    seen, dup = set(), []
    for i in ids:
        if i in seen and i not in dup:
            dup.append(i)
        seen.add(i)
    return dup


def vague_reason(statement: str) -> Optional[str]:
    tokens = content_tokens(statement)
    if len(tokens) < 4:
        return "is too short to say what a session would observe"
    if tokens & _EVALUATIVE and len(tokens) < 6:
        return "states a preference with no behaviour or context a session could observe"
    return None


def check_brief(brief: Brief) -> list[Finding]:
    out: list[Finding] = []
    if not brief.assumptions:
        out.append(Finding("NO_ASSUMPTIONS", "high",
                           "The brief lists no assumptions. A section can only be justified by "
                           "what it could disconfirm, so add the beliefs this study puts at risk.", "brief"))
    for d in _duplicates(brief.assumption_ids()):
        out.append(Finding("DUPLICATE_ID", "high", f"Assumption id {d} is used more than once.", d))
    for d in _duplicates(e.id for e in brief.prior_evidence):
        out.append(Finding("DUPLICATE_ID", "high", f"Evidence id {d} is used more than once.", d))
    if brief.session_minutes is None or brief.session_minutes <= 0:
        out.append(Finding("MISSING_SESSION_LENGTH", "medium",
                           "No session length, so the time budget cannot be checked. "
                           f"The scaffold assumes {DEFAULT_SESSION_MINUTES} minutes.", "brief"))
    for a in brief.assumptions:
        reason = vague_reason(a.statement)
        if reason:
            out.append(Finding("VAGUE_ASSUMPTION", "medium", f"{a.id} {reason}.", a.id))
    share = synthetic_share(brief.prior_evidence)
    if share is not None and share > SYNTHETIC_THRESHOLD:
        synth = sum(1 for e in brief.prior_evidence if e.syntheticity > 0)
        out.append(Finding("SYNTHETIC_SHARE", "high",
                           f"{share:.0%} of the prior evidence is synthetic ({synth} of "
                           f"{len(brief.prior_evidence)} items carry synthetic ancestry; threshold "
                           f"{SYNTHETIC_THRESHOLD:.0%}). Assumptions drawn from it may describe the "
                           "generator, not people.", "prior_evidence"))
    return out


# --------------------------------------------------------------------------- #
# Question lint
# --------------------------------------------------------------------------- #
_LEADING = re.compile(
    r"\b(don'?t|doesn'?t|didn'?t|wouldn'?t|isn'?t|aren'?t|wasn'?t)\s+(you|it|they|that)\b"
    r"|\bdo you agree\b|\bsurely\b|\bobviously\b|\bwouldn'?t it be\b"
    r"|\bhow (great|easy|frustrating|annoying|hard|difficult|painful|confusing|helpful|useful)\b"
    r"|\bhow much (do|did) you (love|like|hate|enjoy|dislike)\b"
    r"|\bwhat do you (love|like|hate|dislike) (most )?about\b",
    re.IGNORECASE,
)
_HYPOTHETICAL = re.compile(
    r"\bwould you (ever )?(use|pay|buy|want|like|switch|try|recommend|sign up|adopt|consider)\b"
    r"|\bif (we|you|there) (built|build|had|offered|added|made|could)\b"
    r"|\bif (we|you|there) (were|was) (to|able)\b"  # "if you were waiting" is the past, not a prediction
    r"|\bimagine (if|that|a|an|you)\b|\bwill you\b|\bhow likely (are|is|would) you\b",
    re.IGNORECASE,
)
_CLOSED = re.compile(
    r"^\s*(do|does|did|is|are|was|were|would|will|have|has|had|can|could|should)\b", re.IGNORECASE)
# "Can you walk me through..." is a polite open ask, not a yes or no question.
_POLITE_OPEN = re.compile(
    r"^\s*(can|could|would|will) you (please )?(walk|tell|describe|show|explain|talk)\b", re.IGNORECASE)
# "Could you share your screen and show me..." is a setup step and then the same open ask.
_POLITE_SETUP_THEN_ASK = re.compile(
    r"^\s*(can|could|would|will) you\b.*\b(and|then)\s+(walk|tell|describe|show|explain|talk)\s+(me|us)\b",
    re.IGNORECASE)
_INTERROGATIVES = frozenset({"what", "how", "why", "when", "where", "which", "who"})
_IMPERATIVE_ASKS = frozenset({"tell", "describe", "walk", "show", "explain", "talk"})
_ASK_WORDS = _INTERROGATIVES | _IMPERATIVE_ASKS
_AUX = frozenset({"do", "did", "does", "is", "are", "was", "were", "would", "will", "have", "has",
                  "had", "can", "could", "should"})
_SUBJECTS = frozenset({"you", "they", "we", "he", "she", "your", "their"})
_VERBS = frozenset("""
do did does doing is are was were have has had can could would will should use used uses using
feel felt think thought decide decided choose chose chosen try tried find found make made set
need needed want wanted like liked go went work worked change changed start started stop stopped
pay paid buy bought switch switched handle handled manage managed happen happened help helped
see saw look looked know knew learn learned plan planned ask asked call called build built
leave left give gave take took keep kept expect expected notice noticed feel happens worry worried
""".split())
_CONJ = re.compile(r"\s*,?\s+\b(and|or)\b\s+", re.IGNORECASE)


def _has_ask_or_verb(fragment: str) -> bool:
    return any(w in _ASK_WORDS or w in _VERBS for w in _words(fragment))


def _opens_new_ask(right: str, conj: str, left: str = "") -> bool:
    """The words after "and"/"or" start a second question of their own.

    An interrogative ("and who helped"), an auxiliary and pronoun ("and did you"), a new
    subject and verb ("and they paid"), or, after "and" only, an imperative ask ("and tell
    me") when the left side already asks something. Compound verbs ("start and stop"),
    embedded phrases ("see and edit what"), relative clauses ("and that you think"),
    "or describe" (an offer of another way to answer), a setup step before the ask ("share
    your screen and show me") do not count. "Tell me about your role and what a typical week
    looks like" still counts: two topics, one answer.
    """
    w = _words(right)
    if not w:
        return False
    if w[0] in _INTERROGATIVES:
        return True
    if w[0] in _AUX and len(w) > 1 and w[1] in _SUBJECTS | {"it", "there", "anyone"}:
        return True
    if w[0] in _SUBJECTS and len(w) > 1 and (w[1] in _VERBS or w[1] in _AUX):
        return True
    return conj == "and" and w[0] in _IMPERATIVE_ASKS and any(x in _ASK_WORDS for x in _words(left))


def is_double_barrelled(text: str) -> bool:
    """True only when both sides of an "and"/"or" carry their own verb or ask, and the right
    side opens a new ask rather than continuing the first."""
    for m in _CONJ.finditer(text):
        left, right = text[: m.start()], text[m.end():]
        if _has_ask_or_verb(left) and _has_ask_or_verb(right) and _opens_new_ask(right, m.group(1).lower(), left):
            return True
    return False


def _lint_text(text: str, loc: str, out: list[Finding], warmup: bool = False) -> None:
    if _LEADING.search(text):
        out.append(Finding("LEADING", "high", f"Leading phrasing in \"{text}\". Ask neutrally.", loc))
    if is_double_barrelled(text) and warmup:
        out.append(Finding("DOUBLE_BARRELLED", "low",
                           f"\"{text}\" asks two things. It is a common warm-up opener and low cost to "
                           "leave; split it only if you need each answer on its own.", loc))
    elif is_double_barrelled(text):
        out.append(Finding("DOUBLE_BARRELLED", "medium",
                           f"\"{text}\" asks two things; split it so each answer is attributable.", loc))
    if _HYPOTHETICAL.search(text):
        out.append(Finding("HYPOTHETICAL_FUTURE", "medium",
                           f"\"{text}\" asks for a prediction. Ask about a recent, specific instance instead.", loc))


def lint_section(section: Section, assumptions: dict[str, Assumption]) -> list[Finding]:
    out: list[Finding] = []
    target_tokens = [(t, content_tokens(assumptions[t].statement)) for t in section.targets if t in assumptions]
    for qi, q in enumerate(section.questions, start=1):
        loc = f"{section.id}.q{qi}"
        _lint_text(q.text, loc, out, warmup=section.kind == "warmup")
        if section.kind == "core" and qi == 1 and _CLOSED.search(q.text) and not _POLITE_OPEN.search(q.text) \
                and not _POLITE_SETUP_THEN_ASK.search(q.text):
            out.append(Finding("CLOSED_OPENER", "low",
                               f"\"{q.text}\" invites a yes or no to open the section. Open with a "
                               "walk-through or a 'tell me about'.", loc))
        if section.kind == "core":
            qt = content_tokens(q.text)
            for aid, at in target_tokens:
                if len(at) >= 3 and len(qt & at) / len(at) >= 0.6:
                    out.append(Finding("HYPOTHESIS_LEAK", "medium",
                                       f"\"{q.text}\" restates {aid}; participants hear the answer you expect.", loc))
                    break
        for pi, p in enumerate(q.probes, start=1):
            _lint_text(p, f"{loc}.p{pi}", out, warmup=section.kind == "warmup")
    return out


# --------------------------------------------------------------------------- #
# Guide verifier
# --------------------------------------------------------------------------- #
_PLACEHOLDER = re.compile(r"\[[^\]]+\]")


def is_negation_only(signal: str, statement: str) -> bool:
    """The signal is the assumption with a negator added: nothing in it is observable."""
    st, at = content_tokens(signal), content_tokens(statement)
    return bool(st) and bool(at) and _has_negator(signal) and len(st & at) / len(st) >= 0.8


def _section_text(s: Section) -> Iterable[str]:
    yield s.title
    yield s.disconfirming_signal
    for q in s.questions:
        yield q.text
        yield from q.probes


def check_guide(guide: Guide, brief: Brief) -> GuideCheck:
    """Verify a guide against the brief. The same rules apply to every origin."""
    assumptions = {a.id: a for a in brief.assumptions}
    out: list[Finding] = []
    coverage: dict[str, list[str]] = {a.id: [] for a in brief.assumptions}
    secs = guide.sections

    for d in _duplicates(s.id for s in secs):
        out.append(Finding("DUPLICATE_ID", "high", f"Section id {d} is used more than once.", d))

    for s in secs:
        for t in s.targets:
            if t in coverage:
                if s.id not in coverage[t]:
                    coverage[t].append(s.id)
            else:
                out.append(Finding("UNANCHORED_TARGET", "high",
                                   f"{s.id} targets {t}, which is not an assumption in the brief.", s.id))
        if not s.questions:
            out.append(Finding("EMPTY_SECTION", "medium", f"{s.id} has no questions.", s.id))
        if s.kind == "core":
            anchored = [t for t in s.targets if t in assumptions]
            if not s.targets:
                out.append(Finding("UNJUSTIFIED_SECTION", "high",
                                   f"{s.id} targets no assumption, so nothing justifies its time.", s.id))
            if s.targets and not s.disconfirming_signal:
                out.append(Finding("NO_DISCONFIRMING_SIGNAL", "high",
                                   f"{s.id} does not say what a participant would say or do that weakens "
                                   f"{', '.join(s.targets)}.", s.id))
            elif s.disconfirming_signal and any(
                    is_negation_only(s.disconfirming_signal, assumptions[t].statement) for t in anchored):
                out.append(Finding("NEGATION_ONLY_SIGNAL", "medium",
                                   f"{s.id}'s signal only negates the assumption. Name what you would "
                                   "hear or see: a behaviour, a workaround, a recent incident.", s.id))
        if any(_PLACEHOLDER.search(t or "") for t in _section_text(s)):
            out.append(Finding("PLACEHOLDER", "low", f"{s.id} still has [bracketed] scaffold text to fill in.", s.id))
        out += lint_section(s, assumptions)

    for a in brief.assumptions:
        n = len(coverage.get(a.id, []))
        if n == 0:
            out.append(Finding("UNCOVERED_ASSUMPTION", "high",
                               f"No section targets {a.id}; the guide cannot disconfirm it.", a.id))
        elif n == 1 and a.stakes == "high":
            out.append(Finding("THIN_HIGH_STAKES", "medium",
                               f"{a.id} is high stakes and only {coverage[a.id][0]} targets it.", a.id))

    total = round(sum(s.minutes or 0 for s in secs), 2)
    if brief.session_minutes and secs:
        off = abs(total - brief.session_minutes) / brief.session_minutes
        if off > TIME_TOLERANCE:
            missing = sum(1 for s in secs if s.minutes is None)
            extra = f" {missing} sections have no minutes." if missing else ""
            out.append(Finding("TIME_BUDGET", "medium",
                               f"Sections total {total:g} min against a {brief.session_minutes:g} min "
                               f"session ({off:.0%} off).{extra}", "guide"))

    kinds = [s.kind for s in secs]
    if "warmup" in kinds and kinds[0] != "warmup":
        out.append(Finding("SEQUENCE", "low", "The warm-up is not the first section.", "guide"))
    if "wrapup" in kinds and kinds[-1] != "wrapup":
        out.append(Finding("SEQUENCE", "low", "The wrap-up is not the last section.", "guide"))

    order = {s.id: i for i, s in enumerate(secs)}

    def key(f: Finding):
        base = (f.location or "").split(".")[0]
        return (_SEVERITY_ORDER[f.severity], order.get(base, len(order)), f.rule_id, f.location or "")

    return GuideCheck(guide=guide, findings=sorted(out, key=key), coverage=coverage, total_minutes=total)


# --------------------------------------------------------------------------- #
# Scaffold
# --------------------------------------------------------------------------- #
def _split_minutes(total: float, weights: list[int]) -> list[float]:
    """Integer minutes in proportion to weights, summing exactly to total (largest remainder)."""
    total = int(round(total))
    if not weights:
        return []
    raw = [total * w / sum(weights) for w in weights]
    base = [int(r) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[: total - sum(base)]:
        base[i] += 1
    return [float(b) for b in base]


def scaffold(brief: Brief) -> Guide:
    """A deterministic starting guide: warm-up, core sections, wrap-up.

    One core section per assumption, two for high-stakes ones, ordered by stakes, with
    minutes weighted 3/2/1 by stakes.

    Bracketed text marks what the researcher must fill in; PLACEHOLDER flags it.
    """
    session = brief.session_minutes or DEFAULT_SESSION_MINUTES
    ordered = sorted(enumerate(brief.assumptions), key=lambda p: (STAKES.index(p[1].stakes), p[0]))
    ordered = [a for _, a in ordered]
    edge = max(3, int(round(session * 0.1)))
    # High-stakes assumptions get a second section from another angle, sharing their weight.
    plan: list[tuple[Assumption, str, int]] = []
    for a in ordered:
        w = STAKES_WEIGHT[a.stakes] * 2
        if a.stakes == "high":
            plan += [(a, "recent", w // 2), (a, "counter", w - w // 2)]
        else:
            plan.append((a, "recent", w))
    core_minutes = _split_minutes(session - 2 * edge, [w for _, _, w in plan])

    sections = [Section(
        id="warmup", title="Warm-up", kind="warmup", minutes=float(edge), origin="scaffold",
        questions=[Question("To start, tell me a little about your role.",
                            ["What does a typical week look like for you?"])],
        trace=Trace(why="Builds rapport and context before any assumption is put at risk."),
    )]
    for n, ((a, angle, _), mins) in enumerate(zip(plan, core_minutes), start=1):
        if angle == "recent":
            title = f"Put {a.id} at risk: the most recent instance"
            questions = [
                Question(f"Walk me through the most recent time you [situation behind {a.id}].",
                         ["What happened next?", "Who else was involved?"]),
                Question("What did you do instead, if anything?", ["Why that route?"]),
            ]
            why = (f"Puts {a.id} ({a.stakes} stakes) at risk with a recent, specific instance; "
                   "time is weighted by stakes.")
        else:
            title = f"Put {a.id} at risk: counter-cases and workarounds"
            questions = [
                Question(f"Tell me about a time [situation behind {a.id}] went differently from usual.",
                         ["What was different that time?"]),
                Question("What workarounds has your team used here?", []),
            ]
            why = (f"{a.id} is high stakes, so a second section looks for counter-cases and "
                   "workarounds the first instance may not surface.")
        sections.append(Section(
            id=f"S{n}",
            title=title,
            kind="core",
            minutes=mins,
            targets=[a.id],
            disconfirming_signal=(f"Recent, specific accounts that cut against {a.id}: "
                                  "[what a participant would say or do if this were wrong]"),
            questions=questions,
            trace=Trace(why=why),
            origin="scaffold",
        ))
    sections.append(Section(
        id="wrapup", title="Wrap-up", kind="wrapup", minutes=float(edge), origin="scaffold",
        questions=[Question("What have we not covered that you think matters?", [])],
        trace=Trace(why="Leaves room for what the assumptions missed."),
    ))
    return Guide(origin="scaffold", sections=sections)


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def analyze(doc: dict[str, Any], include_scaffold: bool = True) -> Report:
    """The --no-llm report: readiness, the researcher's draft (if any) and the scaffold, all verified."""
    from . import __version__

    brief, parse_findings = parse_brief(doc)
    readiness = parse_findings + check_brief(brief)
    checks = []
    if brief.draft:
        checks.append(check_guide(brief.draft, brief))
    if include_scaffold or not brief.draft:
        checks.append(check_guide(scaffold(brief), brief))
    return Report(tool=TOOL_NAME, version=__version__, brief=brief,
                  readiness=sorted(readiness, key=lambda f: (_SEVERITY_ORDER[f.severity], f.rule_id, f.location or "")),
                  synthetic_share=synthetic_share(brief.prior_evidence), checks=checks)


def check_draft(doc: dict[str, Any]) -> Report:
    """Verify the researcher's own draft only. Raises ValueError if the brief has no guide."""
    report = analyze(doc, include_scaffold=False)
    if not report.brief.draft:
        raise ValueError("The brief has no 'guide' to check.")
    return report


def add_guide(report: Report, guide: Guide, first: bool = True) -> Report:
    """Return a copy of the report with `guide` verified and added (first = it leads)."""
    out = copy.deepcopy(report)
    gc = check_guide(guide, out.brief)
    out.checks = [gc] + out.checks if first else out.checks + [gc]
    return out


def apply_edit(section: Section, edit: dict[str, Any]) -> Section:
    s = copy.deepcopy(section)
    if "title" in edit:
        s.title = _str(edit["title"]) or s.title
    if "disconfirming_signal" in edit:
        s.disconfirming_signal = _str(edit["disconfirming_signal"])
    if "minutes" in edit:
        s.minutes = _num(edit["minutes"])
    if "targets" in edit:
        s.targets = _str_list(edit["targets"])
    if "questions" in edit:
        s.questions = [q for q in (parse_question(r) for r in edit["questions"] or []) if q]
    return s


def edit_between(current: Section, proposed: Section) -> dict[str, Any]:
    """The edit that turns `current` into `proposed`: only the editable fields that differ."""
    edit: dict[str, Any] = {}
    if proposed.title != current.title:
        edit["title"] = proposed.title
    if proposed.disconfirming_signal != current.disconfirming_signal:
        edit["disconfirming_signal"] = proposed.disconfirming_signal
    if proposed.minutes != current.minutes:
        edit["minutes"] = proposed.minutes
    if proposed.targets != current.targets:
        edit["targets"] = list(proposed.targets)
    if [(q.text, q.probes) for q in proposed.questions] != [(q.text, q.probes) for q in current.questions]:
        edit["questions"] = [{"text": q.text, "probes": list(q.probes)} for q in proposed.questions]
    return edit


def rule_span(rule_id: str, text: str) -> Optional[tuple[int, int]]:
    """Where in `text` a phrase-level rule matched, for underlining it in place.

    LEADING and HYPOTHETICAL_FUTURE return their matched phrase, DOUBLE_BARRELLED the
    conjunction that joins the two asks. Other rules, or no match, return None (the whole
    question is the span).
    """
    if rule_id == "LEADING":
        m = _LEADING.search(text)
    elif rule_id == "HYPOTHETICAL_FUTURE":
        m = _HYPOTHETICAL.search(text)
    elif rule_id == "DOUBLE_BARRELLED":
        m = next((c for c in _CONJ.finditer(text)
                  if _has_ask_or_verb(text[: c.start()]) and _has_ask_or_verb(text[c.end():])
                  and _opens_new_ask(text[c.end():], c.group(1).lower(), text[: c.start()])), None)
        return (m.start(1), m.end(1)) if m else None
    else:
        return None
    return (m.start(), m.end()) if m else None


def decide(report: Report, decisions: Iterable[Decision | dict[str, Any]]) -> Report:
    """Record accept / revise / reject decisions and build the final guide from them.

    Decisions merge with any already on the report; a later decision on the same
    section replaces the earlier one. Only accepted and revised sections reach the final
    guide, ordered warm-up, core, wrap-up, then by decision order. The final guide is
    verified with the same rules, so revised questions are linted again.
    """
    out = copy.deepcopy(report)
    merged: dict[tuple[str, str], Decision] = {(d.origin, d.section_id): d for d in out.decisions}
    for d in decisions:
        if isinstance(d, dict):
            d = Decision(section_id=_str(d.get("section_id")), origin=_str(d.get("origin")),
                         action=_str(d.get("action")), edit=d.get("edit") or None, note=_str(d.get("note")),
                         edit_source=d.get("edit_source") or None, instruction=_str(d.get("instruction")),
                         model=d.get("model") or None, decided_at=d.get("decided_at") or None)
        gc = out.check_for(d.origin)
        if gc is None or not any(s.id == d.section_id for s in gc.guide.sections):
            raise ValueError(f"No section {d.section_id} in the {ORIGIN_LABEL[d.origin]} guide.")
        merged.pop((d.origin, d.section_id), None)
        merged[(d.origin, d.section_id)] = d
    out.decisions = list(merged.values())

    kept: list[Section] = []
    for d in out.decisions:
        if d.action == "reject":
            continue
        src = next(s for s in out.check_for(d.origin).guide.sections if s.id == d.section_id)
        kept.append(apply_edit(src, d.edit) if d.action == "revise" else copy.deepcopy(src))
    counts: dict[str, int] = {}
    for s in kept:
        counts[s.id] = counts.get(s.id, 0) + 1
    for s in kept:
        if counts[s.id] > 1:
            s.id = f"{ORIGIN_LABEL[s.origin]}-{s.id}"
    rank = {k: i for i, k in enumerate(KINDS)}
    kept = [s for _, s in sorted(enumerate(kept), key=lambda p: (rank[p[1].kind], p[0]))]
    out.final = check_guide(Guide(origin="human", sections=kept), out.brief) if out.decisions else None
    return out


def undecided(report: Report) -> list[tuple[str, str]]:
    """(origin, section id) pairs in the lead guide that have no decision yet."""
    if not report.lead:
        return []
    done = {(d.origin, d.section_id) for d in report.decisions}
    o = report.lead.guide.origin
    return [(o, s.id) for s in report.lead.guide.sections if (o, s.id) not in done]


__all__ = ["EDITABLE_FIELDS", "analyze", "check_draft", "check_guide", "decide", "parse_brief",
           "parse_guide", "scaffold", "syntheticity", "undecided"]
