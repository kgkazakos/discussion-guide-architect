"""Streamlit UI. Run: streamlit run discussion_guide_architect/app.py"""

from __future__ import annotations

import dataclasses
import hashlib
import html
import json
import sys
from pathlib import Path

import streamlit as st

# Streamlit runs this file as a script, so relative imports break. Use the repo root + absolute import.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from discussion_guide_architect import __version__  # noqa: E402
from discussion_guide_architect.engine import analyze, apply_edit, decide  # noqa: E402
from discussion_guide_architect.io import (  # noqa: E402
    is_export,
    render_fieldwork,
    report_from_export,
    to_export,
)
from discussion_guide_architect.llm import DEFAULT_MODEL, resolve_model  # noqa: E402  (litellm loads lazily)
from discussion_guide_architect.models import (  # noqa: E402
    AI_PARADIGM,
    AI_PARADIGM_RATIONALE,
    ORIGIN_LABEL,
    RULES,
    TOOL_NAME,
    Decision,
)

ACCENT = "#4f3d8f"  # Frame A violet, keep in sync with .streamlit/config.toml
CHIP = {"high": "#9b2c2c", "medium": "#b7791f", "low": "#4a5568"}
ORIGIN_CHIP = {"model": ACCENT, "human": "#2f6b4f", "scaffold": "#7a746a"}
KIND_CHIP = "#5a554c"
EXAMPLES = sorted((_ROOT / "examples").glob("*.json"))
# litellm ids, checked against litellm's model list. Each needs its provider key in the environment.
MODEL_PRESETS = {
    "Anthropic · Claude Opus 5.5 (default)": DEFAULT_MODEL,
    "Anthropic · Claude Sonnet 5.5": "anthropic/claude-sonnet-5-5",
    "OpenAI · GPT-5.5": "openai/gpt-5.5",
    "Google · Gemini 3.5 Flash": "gemini/gemini-3.5-flash",
    "Local · Ollama llama3.1": "ollama/llama3.1",
    "Other (type a litellm id)": None,
}
ACTION_LABELS = ["Undecided", "Accept", "Revise", "Reject"]

st.set_page_config(page_title=TOOL_NAME, layout="wide")
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=DM+Mono&display=swap');
html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}
code, .mono {{ font-family: 'DM Mono', monospace; }}
.stApp {{ background: #fbfaf8; }}
section[data-testid="stSidebar"] {{ background: #16161a; }}
section[data-testid="stSidebar"] * {{ color: #ece9e2 !important; }}
div[data-testid="column"]:first-child > div {{ background: #f2ede1; border-radius: 10px; padding: 8px 12px; }}
.card {{ background: #fff; border: 1px solid #e8e2d6; border-radius: 10px; padding: 12px 16px; margin-bottom: 6px; }}
.core {{ border-left: 4px solid {ACCENT}; }}
.chip {{ display: inline-block; padding: 1px 8px; border-radius: 999px; color: #fff; font-size: 12px; margin-right: 6px; }}
.tchip {{ display: inline-block; padding: 0 6px; border-radius: 6px; border: 1px solid {ACCENT}; color: {ACCENT};
          font-family: 'DM Mono', monospace; font-size: 12px; margin-right: 4px; }}
.signal {{ color: #3d3a34; margin: 6px 0; }}
.q {{ margin: 4px 0 0 0; }}
.probe {{ color: #5a554c; margin-left: 18px; font-size: 14px; }}
.lint {{ font-size: 13px; color: #5a554c; margin-top: 2px; }}
.muted {{ color: #7a746a; font-size: 13px; }}
.accent {{ color: {ACCENT}; }}
table.cov {{ border-collapse: collapse; font-size: 13px; margin-bottom: 8px; }}
table.cov th, table.cov td {{ border: 1px solid #e8e2d6; padding: 3px 8px; text-align: center; }}
table.cov td.hit {{ background: {ACCENT}; color: #fff; }}
table.cov td.zero {{ background: #f6e3e3; }}
</style>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(f"### {TOOL_NAME}")
    st.caption(f"v{__version__} · {AI_PARADIGM}")
    with st.expander("Why this paradigm"):
        st.write(AI_PARADIGM_RATIONALE)
    st.markdown("#### Model")
    use_ai = st.toggle("Model guide", value=True,
                       help="Off is the --no-llm report: the scaffold guide and the verifier alone.")
    env_model = resolve_model(None)
    labels = list(MODEL_PRESETS)
    start = next((i for i, k in enumerate(labels) if MODEL_PRESETS[k] == env_model), len(labels) - 1)
    preset = st.selectbox("Preset", labels, index=start, disabled=not use_ai)
    custom = st.text_input("litellm model id", value="" if MODEL_PRESETS[preset] else env_model,
                           placeholder="provider/model", disabled=not use_ai or MODEL_PRESETS[preset] is not None)
    model = MODEL_PRESETS[preset] or custom.strip() or None
    st.caption(f"Using `{resolve_model(model)}`. Precedence: picker, then CPR_LLM_MODEL, then {DEFAULT_MODEL}.")
    with st.expander("Rules (the verifier)"):
        for rid, name in RULES.items():
            st.markdown(f"`{rid}` {name}")
    st.caption("The tool designs and checks an instrument. It never says whether an assumption is true, "
               "and nothing is final until you decide.")

controls, main = st.columns([1, 2.4])
with controls:
    st.markdown("#### Input")
    names = [p.name for p in EXAMPLES]
    choice = st.selectbox("Example", names) if names else None
    default = (_ROOT / "examples" / choice).read_text(encoding="utf-8") if choice else '{"assumptions": []}'
    raw = st.text_area("Brief, or a saved export (JSON)", value=default, height=360, key=f"raw-{choice}")
    st.caption("Paste a saved export to reopen a guide and its decisions without calling the model again.")


@st.cache_data(show_spinner=False)
def designed(raw_json: str, model_id):
    """Cached so a rerun with unchanged inputs does not call the model again."""
    from discussion_guide_architect.llm import enrich

    return enrich(analyze(json.loads(raw_json)), model=model_id)


def chip(label: str, color: str) -> str:
    return f"<span class='chip' style='background:{color}'>{html.escape(label)}</span>"


def esc(text: str) -> str:
    return html.escape(text or "")


def coverage_table(gc) -> str:
    secs = [s for s in gc.guide.sections if s.kind == "core"]
    head = "".join(f"<th class='mono'>{esc(s.id)}</th>" for s in secs)
    rows = []
    for aid, hits in gc.coverage.items():
        cells = "".join("<td class='hit'>&#9679;</td>" if s.id in hits else "<td></td>" for s in secs)
        n_cls = " class='zero'" if not hits else ""
        rows.append(f"<tr><th class='mono'>{esc(aid)}</th>{cells}<td{n_cls}>{len(hits)}</td></tr>")
    return f"<table class='cov'><tr><th></th>{head}<th>n</th></tr>{''.join(rows)}</table>"


def questions_to_text(section) -> str:
    lines = []
    for q in section.questions:
        lines.append(q.text)
        lines += [f"- {p}" for p in q.probes]
    return "\n".join(lines)


def text_to_questions(text: str) -> list[dict]:
    out: list[dict] = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith("- ") and out:
            out[-1]["probes"].append(line.lstrip()[2:].strip())
        else:
            out.append({"text": line.strip(), "probes": []})
    return out


with main:
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON: {exc}")
        st.stop()
    if not isinstance(doc, dict):
        st.error("Expected a JSON object at the top level.")
        st.stop()

    try:
        if is_export(doc):
            report = report_from_export(doc)
        elif use_ai:
            with st.spinner(f"Designing a guide with {resolve_model(model)}..."):
                report = designed(raw, model)
        else:
            report = analyze(doc)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    if report.model_note:
        st.warning(f"{report.model_note.capitalize()}. Check the model id and its provider key.")
    if report.readiness:
        with st.expander(f"Brief readiness: {len(report.readiness)} findings", expanded=True):
            for f in report.readiness:
                st.markdown(f"<div class='card'>{chip(f.severity, CHIP[f.severity])}<span class='mono'>"
                            f"{f.rule_id}</span> {esc(f.message)}</div>", unsafe_allow_html=True)

    options = {ORIGIN_LABEL[c.guide.origin]: c for c in report.checks}
    shown = st.radio("Guide", list(options), horizontal=True,
                     help="Every guide is verified with the same rules. Decisions can mix sections from any of them.")
    gc = options[shown]
    g = gc.guide
    title = {"model": "Model guide", "human": "Your draft guide", "scaffold": "Scaffold guide"}[g.origin]
    st.markdown(f"<h3 class='accent'>{title}</h3>", unsafe_allow_html=True)
    c = gc.counts()
    who = f"<span class='mono'>{esc(g.model)}</span> · " if g.model else ("rule-based, no model · " if g.origin == "scaffold" else "")
    st.markdown(f"<span class='muted'>{who}{len(g.sections)} sections · {gc.total_minutes:g} min"
                + (f" of {report.brief.session_minutes:g}" if report.brief.session_minutes else "")
                + f" · verified by the engine: {len(gc.findings)} findings (high {c['high']}, medium {c['medium']}, "
                  f"low {c['low']})</span>", unsafe_allow_html=True)
    if g.dropped:
        st.caption(f"Dropped from the model reply, not used: {', '.join(g.dropped)}")
    st.markdown("**Coverage** <span class='muted'>assumption by core section, counts only</span>", unsafe_allow_html=True)
    st.markdown(coverage_table(gc), unsafe_allow_html=True)

    # Decisions live in session state so they survive switching between guides.
    run_key = hashlib.sha1(f"{raw}|{use_ai}|{model}".encode()).hexdigest()
    if st.session_state.get("dga_run") != run_key:
        st.session_state["dga_run"] = run_key
        st.session_state["dga_decisions"] = {(d.origin, d.section_id): d for d in report.decisions}
    store: dict = st.session_state["dga_decisions"]
    for s in g.sections:
        mins = f"{s.minutes:g} min" if s.minutes is not None else "no minutes"
        targets = "".join(f"<span class='tchip'>{esc(t)}</span>" for t in s.targets)
        body = [f"<div class='card{' core' if s.kind == 'core' else ''}'>",
                chip(ORIGIN_LABEL[s.origin], ORIGIN_CHIP[s.origin]), chip(s.kind, KIND_CHIP),
                f"<span class='mono'>{esc(s.id)}</span> <b>{esc(s.title)}</b> <span class='muted'>{mins}</span> {targets}"]
        if s.disconfirming_signal:
            body.append(f"<div class='signal'><b>Disconfirms if:</b> {esc(s.disconfirming_signal)}</div>")
        found = gc.section_findings(s.id)
        for qi, q in enumerate(s.questions, start=1):
            body.append(f"<div class='q'><span class='mono muted'>q{qi}</span> {esc(q.text)}</div>")
            body += [f"<div class='probe'>- {esc(p)}</div>" for p in q.probes]
        for f in found:
            body.append(f"<div class='lint'>{chip(f.severity, CHIP[f.severity])}<span class='mono'>{f.rule_id}</span> "
                        f"<span class='mono muted'>{esc(f.location)}</span> {esc(f.message)}</div>")
        body.append("</div>")
        st.markdown("".join(body), unsafe_allow_html=True)

        if s.trace and (s.trace.why or s.trace.alternatives):
            label = {"model": "Model reasoning", "human": "Your rationale", "scaffold": "Scaffold note"}[s.origin]
            with st.expander(label):
                if s.trace.why:
                    st.write(s.trace.why)
                for a in s.trace.alternatives:
                    st.markdown(f"- **Considered:** {a.design}" + (f"  \n  **Rejected:** {a.rejected_because}" if a.rejected_because else ""))

        key = f"{g.origin}:{s.id}"
        d0 = store.get((s.origin, s.id))
        idx = ACTION_LABELS.index(d0.action.capitalize()) if d0 else 0
        action = st.radio("Decision", ACTION_LABELS, index=idx, horizontal=True, key=f"act-{key}",
                          label_visibility="collapsed")
        if action == "Revise":
            src = apply_edit(s, d0.edit) if d0 and d0.edit else s
            st.text_area("Questions (one per line; '- ' starts a probe)", value=questions_to_text(src),
                         key=f"q-{key}", height=140)
            if s.kind == "core":
                st.text_input("Disconfirms if", value=src.disconfirming_signal, key=f"sig-{key}")
        st.markdown("&nbsp;", unsafe_allow_html=True)

    # Update the store from this guide's widgets; other guides keep their stored decisions.
    for s in g.sections:
        key = f"{g.origin}:{s.id}"
        action = st.session_state.get(f"act-{key}", "Undecided")
        if action == "Undecided":
            store.pop((s.origin, s.id), None)
            continue
        edit = None
        if action == "Revise":
            edit = {}
            qs = text_to_questions(st.session_state.get(f"q-{key}", questions_to_text(s)))
            if [(q["text"], q["probes"]) for q in qs] != [(q.text, q.probes) for q in s.questions]:
                edit["questions"] = qs
            sig = st.session_state.get(f"sig-{key}", s.disconfirming_signal).strip()
            if s.kind == "core" and sig != s.disconfirming_signal:
                edit["disconfirming_signal"] = sig
        act = action.lower()
        if act == "revise" and not edit:
            act, edit = "accept", None  # nothing changed yet: treat as accept
        store[(s.origin, s.id)] = Decision(section_id=s.id, origin=s.origin, action=act, edit=edit)

    base = dataclasses.replace(report, decisions=[], final=None)
    decided = decide(base, list(store.values())) if store else base

    st.markdown("<h3 class='accent'>Your decisions</h3>", unsafe_allow_html=True)
    if decided.final is None:
        st.info("Nothing is final until you decide. Accept, revise or reject each section above.")
    else:
        fc = decided.final.counts()
        kept = len(decided.final.guide.sections)
        st.markdown(f"<span class='muted'>{len(decided.decisions)} decisions · {kept} sections in the final guide · "
                    f"{decided.final.total_minutes:g} min · final guide re-verified: {len(decided.final.findings)} findings "
                    f"(high {fc['high']}, medium {fc['medium']}, low {fc['low']})</span>", unsafe_allow_html=True)
        for f in decided.final.findings:
            if f.rule_id in ("UNCOVERED_ASSUMPTION", "THIN_HIGH_STAKES", "TIME_BUDGET"):
                st.markdown(f"<div class='lint'>{chip(f.severity, CHIP[f.severity])}<span class='mono'>{f.rule_id}</span> "
                            f"{esc(f.message)}</div>", unsafe_allow_html=True)
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button("Export with decisions (JSON)", json.dumps(to_export(decided), indent=2),
                           file_name="guide-export.json", mime="application/json")
    with dl2:
        try:
            md = render_fieldwork(decided)
            st.download_button("Fieldwork guide (Markdown)", md, file_name="discussion-guide.md", mime="text/markdown")
        except ValueError:
            st.button("Fieldwork guide (Markdown)", disabled=True, help="Accept or revise at least one section first.")
