"""Streamlit UI. Run: streamlit run discussion_guide_architect/app.py

Review: the model's guide streams in section by section and is checked as it lands. The
researcher accepts, revises (by hand, or by asking the model) or rejects each section; every
model proposal is checked by the engine and shown as a diff before it can be accepted.
Fieldwork: the decided guide as a clean document to take into a session.
"""

from __future__ import annotations

import hashlib
import html
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

# Streamlit runs this file as a script, so relative imports break. Use the repo root + absolute import.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from discussion_guide_architect import __version__, llm  # noqa: E402  (litellm loads lazily)
from discussion_guide_architect import ui_state as us  # noqa: E402
from discussion_guide_architect.engine import analyze, check_guide  # noqa: E402
from discussion_guide_architect.io import (  # noqa: E402
    is_export,
    render_fieldwork,
    report_from_export,
    to_export,
)
from discussion_guide_architect.models import (  # noqa: E402
    AI_PARADIGM,
    AI_PARADIGM_RATIONALE,
    ORIGIN_LABEL,
    TOOL_NAME,
    Guide,
)

EXAMPLES_DIR = _ROOT / "examples"
EXAMPLES = sorted(p.name for p in EXAMPLES_DIR.glob("*.json"))
DEFAULT_EXAMPLE = "onboarding-brief.export.json"
# litellm ids, checked against litellm's model list. Each needs its provider key in the environment.
MODEL_PRESETS = {
    "Anthropic · Claude Opus 5.5 (default)": llm.DEFAULT_MODEL,
    "Anthropic · Claude Sonnet 5.5": "anthropic/claude-sonnet-5-5",
    "OpenAI · GPT-5.5": "openai/gpt-5.5",
    "Google · Gemini 3.5 Flash": "gemini/gemini-3.5-flash",
    "Local · Ollama llama3.1": "ollama/llama3.1",
    "Other (type a litellm id)": None,
}
GUIDE_TITLE = {"model": "Model guide", "human": "Your draft guide", "scaffold": "Scaffold guide"}
TRACE_LABEL = {"model": "Model reasoning", "human": "Your rationale", "scaffold": "Scaffold note"}
SEV_MARK = {"high": "!!", "medium": "!", "low": ""}
ss = st.session_state


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


st.set_page_config(page_title=TOOL_NAME, layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,300;9..40,400;9..40,500;9..40,600&family=DM+Mono&display=swap');
:root {
  --bg: #fbfaf8; --surface: #ffffff; --soft: #f4f1eb; --text: #1f1d1a; --body: #34312c; --muted: #7d776d;
  --rule: #ebe6dc; --accent: #4f3d8f; --accent-text: #4f3d8f; --accent-tint: #f1edf8;
  --high: #9b2c2c; --medium: #a8701c; --low: #8a8478; --ins: #e6f1e8; --ins-text: #1f5130;
  --del: #f7e4e2; --del-text: #8a2b24; --tip: #26242b; --tip-text: #f4f1eb;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #16151b; --surface: #1d1c23; --soft: #24222b; --text: #ece9e2; --body: #d6d2c9; --muted: #9a948a;
    --rule: #2e2c35; --accent: #7a66cc; --accent-text: #b8aaf0; --accent-tint: #2a2540;
    --high: #f08a80; --medium: #e8b061; --low: #9a948a; --ins: #1e3426; --ins-text: #a8dcb5;
    --del: #3a2224; --del-text: #f3a9a1; --tip: #ece9e2; --tip-text: #1d1c23;
  }
}
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"], .stDeployButton { display: none !important; }
html, body, .stApp, .stMarkdown, button, input, textarea { font-family: 'DM Sans', sans-serif; }
.stApp { background: var(--bg); color: var(--text); }
.block-container { padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1240px; }
.stMarkdown p, .stMarkdown li { font-weight: 400; color: var(--body); }
.mono, code { font-family: 'DM Mono', monospace; font-size: 0.86em; }
.brand { font-weight: 500; font-size: 1.02rem; color: var(--text); }
.brand .mono { color: var(--muted); font-weight: 400; margin-left: 6px; }
.progress { font-family: 'DM Mono', monospace; font-size: 0.85rem; color: var(--muted); text-align: right; }
.status { font-size: 0.88rem; color: var(--muted); min-height: 1.4rem; margin: 0.2rem 0 0.4rem 0; }
.status .dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--accent);
  margin-right: 8px; vertical-align: 1px; animation: breathe 1.4s ease-in-out infinite; }
.muted { color: var(--muted); font-size: 0.88rem; }
.eyebrow { color: var(--muted); font-size: 0.8rem; letter-spacing: 0.03em; text-transform: uppercase; margin-bottom: 2px; }
h2.title { font-weight: 500; font-size: 1.55rem; margin: 0 0 0.4rem 0; line-height: 1.3; color: var(--text); }
.tchip { display: inline-block; font-family: 'DM Mono', monospace; font-size: 0.76rem; color: var(--accent-text);
  background: var(--accent-tint); border-radius: 5px; padding: 1px 7px; margin-right: 4px; }
.incomplete { display: inline-block; font-size: 0.76rem; color: var(--medium); border: 1px solid var(--medium);
  border-radius: 5px; padding: 0 6px; margin-left: 8px; text-transform: none; letter-spacing: 0; }
.signal { margin: 1rem 0 0.2rem 0; line-height: 1.65; color: var(--body); }
.signal b { font-weight: 500; color: var(--text); }
/* provenance: a thin margin bar with a letter, so it never relies on colour alone */
.pvrow { display: grid; grid-template-columns: 1.7rem 1fr; column-gap: 0.4rem; align-items: start; }
.pv { font-family: 'DM Mono', monospace; font-size: 0.68rem; line-height: 1; color: var(--muted);
  border-left: 2px solid var(--rule); padding: 0.25rem 0 0.25rem 0.35rem; margin-top: 0.3rem; }
.pv-M { border-color: var(--muted); } .pv-S { border-color: var(--rule); } .pv-Y { border-color: var(--body); }
.pv-R { border-color: var(--body); color: var(--body); } .pv-A { border-color: var(--accent); color: var(--accent-text); }
.legend { font-size: 0.76rem; color: var(--muted); line-height: 1.7; margin-top: 0.6rem; }
.legend .item { display: block; white-space: nowrap; }
.legend .pv { display: inline-block; margin: 0 0.4rem 0 0; padding: 0.1rem 0 0.1rem 0.3rem; }
ol.qs { list-style: none; padding-left: 0; margin: 1.1rem 0 0.4rem 0; counter-reset: q; }
ol.qs > li { margin-bottom: 1rem; line-height: 1.65; font-size: 1.01rem; color: var(--text); }
.qnum { color: var(--muted); font-family: 'DM Mono', monospace; font-size: 0.82rem; margin-right: 0.5rem; }
ul.probes { list-style: none; padding-left: 1.4rem; margin: 0.25rem 0 0 0; }
ul.probes li { color: var(--body); font-size: 0.94rem; margin: 0.12rem 0; }
ul.probes li::before { content: "\\2013"; color: var(--muted); margin-right: 0.5rem; }
/* inline findings: underline style and a text marker carry severity, colour only reinforces it */
.flag { position: relative; text-decoration-line: underline; text-underline-offset: 4px; text-decoration-thickness: 1.5px;
  cursor: help; outline: none; border-radius: 2px; }
.flag:focus-visible { box-shadow: 0 0 0 2px var(--accent); }
.flag.sev-high { text-decoration-style: solid; text-decoration-color: var(--high); }
.flag.sev-medium { text-decoration-style: dashed; text-decoration-color: var(--medium); }
.flag.sev-low { text-decoration-style: dotted; text-decoration-color: var(--low); }
.flag .mk { font-family: 'DM Mono', monospace; font-size: 0.7rem; vertical-align: super; margin-left: 1px; }
.flag.sev-high .mk { color: var(--high); } .flag.sev-medium .mk { color: var(--medium); }
.flag .tip { position: absolute; left: 0; top: calc(100% + 6px); z-index: 20; width: max-content; max-width: 26rem;
  background: var(--tip); color: var(--tip-text); font-size: 0.8rem; line-height: 1.45; padding: 0.45rem 0.6rem;
  border-radius: 6px; text-decoration: none; font-weight: 400; white-space: normal;
  clip-path: inset(50%); opacity: 0; transition: opacity 120ms ease; pointer-events: none; }
.flag:hover .tip, .flag:focus .tip, .flag:focus-within .tip { clip-path: none; opacity: 1; }
.tip .rid { font-family: 'DM Mono', monospace; font-size: 0.76rem; display: block; margin-bottom: 2px; }
.rule { border: 0; border-top: 1px solid var(--rule); margin: 1.3rem 0; }
.decided { color: var(--body); font-size: 0.95rem; }
.decided .mark { color: var(--accent-text); font-weight: 600; margin-right: 6px; }
/* proposal and diff */
.proposal { border-left: 2px solid var(--accent); padding: 0.2rem 0 0.2rem 1rem; margin: 0.6rem 0; }
.proposal .why { color: var(--body); font-size: 0.93rem; margin: 0.3rem 0 0.8rem 0; }
.drow { display: grid; grid-template-columns: 6.5rem 1fr; column-gap: 0.6rem; padding: 0.2rem 0; line-height: 1.6; }
.drow .lab { font-family: 'DM Mono', monospace; font-size: 0.74rem; color: var(--muted); padding-top: 0.2rem; }
.drow.same .txt { color: var(--muted); }
ins { text-decoration: none; background: var(--ins); color: var(--ins-text); border-radius: 3px; padding: 0 1px; }
del { background: var(--del); color: var(--del-text); border-radius: 3px; padding: 0 1px; }
.delta { font-size: 0.85rem; color: var(--body); margin: 0.15rem 0; }
.delta .k { font-family: 'DM Mono', monospace; font-size: 0.74rem; display: inline-block; min-width: 3.2rem; color: var(--muted); }
table.cov { border-collapse: collapse; font-size: 0.84rem; margin: 0.4rem 0 0.8rem 0; }
table.cov th, table.cov td { padding: 4px 10px; text-align: center; border-bottom: 1px solid var(--rule); color: var(--body); }
table.cov th { font-family: 'DM Mono', monospace; font-weight: 400; color: var(--muted); }
table.cov td.hit { color: var(--accent-text); }
table.cov td.zero { color: var(--high); font-weight: 600; }
/* rail */
.st-key-rail [data-testid="stButton"], .st-key-rail .stButton { width: 100%; }
.st-key-rail button { width: 100%; justify-content: flex-start; text-align: left; border: none;
  border-left: 3px solid transparent; border-radius: 4px; background: transparent; box-shadow: none;
  padding: 0.45rem 0.7rem; min-height: 0; color: var(--body); transition: background 150ms ease; }
.st-key-rail button p { text-align: left; font-size: 0.91rem; line-height: 1.35; }
.st-key-rail button:hover { background: var(--soft); color: var(--text); }
.st-key-rail button[kind="primary"], .st-key-rail [data-testid="stBaseButton-primary"] {
  background: var(--accent-tint); border-left: 3px solid var(--accent); color: var(--text); }
.st-key-rail [data-testid="stVerticalBlock"] { gap: 0.15rem; }
/* motion: only on arrival or on a change, and never with reduced motion */
.arrive { animation: arrive 220ms ease-out both; }
@keyframes arrive { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@keyframes breathe { 0%, 100% { opacity: 0.35; } 50% { opacity: 1; } }
@media (prefers-reduced-motion: reduce) { .arrive, .status .dot { animation: none; } .flag .tip { transition: none; } }
/* stream cards */
.scard { padding: 0.9rem 0 0.6rem 0; border-bottom: 1px solid var(--rule); }
.scard h3 { font-weight: 500; font-size: 1.1rem; margin: 0.1rem 0 0.2rem 0; color: var(--text); }
/* fieldwork document */
.doc { line-height: 1.7; font-size: 1.03rem; color: var(--text); }
.doc h1 { font-weight: 500; font-size: 1.7rem; line-height: 1.3; margin-bottom: 0.3rem; color: var(--text); }
.doc h3 { font-weight: 500; font-size: 1.18rem; margin: 2.2rem 0 0.2rem 0; color: var(--text); }
.doc h3 .muted { font-weight: 400; margin-left: 8px; }
.doc .listen { font-size: 0.9rem; color: var(--body); font-style: italic; margin: 0.2rem 0 0.6rem 0; }
.doc ol { padding-left: 1.4rem; } .doc ol > li { margin-bottom: 0.7rem; color: var(--text); }
.doc ul.probes { padding-left: 0.2rem; }
.doc .assume li { font-size: 0.95rem; color: var(--body); }
</style>
""",
    unsafe_allow_html=True,
)


def esc(text) -> str:
    return html.escape(str(text or ""))


# ----------------------------------------------------------------------------- render helpers
def flagged_html(text: str, findings) -> str:
    """Text with each finding underlined in place; hover, focus or tap shows rule id and message."""
    out = []
    for piece, cover in us.flag_segments(text, findings):
        if not cover:
            out.append(esc(piece))
            continue
        worst = cover[0].severity
        tips = "".join(f"<span class='rid'>{esc(f.rule_id)} · {f.severity}</span>{esc(f.message)}<br/>" for f in cover)
        mark = f"<span class='mk' aria-hidden='true'>{SEV_MARK[worst]}</span>" if SEV_MARK[worst] else ""
        out.append(f"<span class='flag sev-{worst}' tabindex='0'>{esc(piece)}{mark}"
                   f"<span class='tip' role='tooltip'>{tips}</span></span>")
    return "".join(out)


def pv_html(code: str) -> str:
    return f"<span class='pv pv-{code}' title='{esc(us.PROVENANCE_LEGEND[code])}'>{code}</span>"


def questions_html(section, found, codes=None, base_id=None) -> str:
    """Numbered questions with probes, findings inline, and an optional provenance gutter."""
    sid = base_id or section.id
    items = []
    for qi, q in enumerate(section.questions, start=1):
        loc = f"{sid}.q{qi}"
        qtext = flagged_html(q.text, [f for f in found if f.location == loc])
        probes = "".join(f"<li>{flagged_html(p, [f for f in found if f.location == f'{loc}.p{pi}'])}</li>"
                         for pi, p in enumerate(q.probes, start=1))
        body = f"<span class='qnum'>{qi}</span>{qtext}" + (f"<ul class='probes'>{probes}</ul>" if probes else "")
        if codes:
            body = f"<div class='pvrow'>{pv_html(codes[qi - 1])}<div>{body}</div></div>"
        items.append(f"<li>{body}</li>")
    return f"<ol class='qs'>{''.join(items)}</ol>" if items else ""


def signal_html(section, found) -> str:
    if not section.disconfirming_signal and not [f for f in found if f.location == section.id]:
        return ""
    sec_level = [f for f in found if f.location == section.id]
    sig = section.disconfirming_signal or "(no disconfirming signal)"
    return f"<div class='signal'><b>Disconfirms if:</b> {flagged_html(sig, sec_level)}</div>"


def legend_html() -> str:
    return "<div class='legend'>" + "".join(f"<span class='item'>{pv_html(c)}{esc(w)}</span>"
                                            for c, w in us.PROVENANCE_LEGEND.items()) + "</div>"


# ----------------------------------------------------------------------------- input + settings
qp = st.query_params
if "mode" not in ss:
    ss["mode"] = "Fieldwork" if qp.get("mode", "").lower() == "fieldwork" else "Review"
_wanted = qp.get("example", DEFAULT_EXAMPLE)
_first = _wanted if _wanted in EXAMPLES else (DEFAULT_EXAMPLE if DEFAULT_EXAMPLE in EXAMPLES else EXAMPLES[0])
ss.setdefault("drafts", {})

# The streaming state must be known before the top bar renders, so its controls can be disabled.
# Widget values from the previous run are read from session state, falling back to defaults.
_example = ss.get("example", _first)
_pasted = (ss.get("paste") or "").strip()
_use_ai = ss.get("use_ai", True)
_raw = _pasted or (EXAMPLES_DIR / _example).read_text(encoding="utf-8")
_labels = list(MODEL_PRESETS)
_start = next((i for i, k in enumerate(_labels) if MODEL_PRESETS[k] == llm.resolve_model(None)), len(_labels) - 1)
_model = MODEL_PRESETS.get(ss.get("preset", _labels[_start])) or (ss.get("custom_model") or "").strip() or None
try:
    _default_effort = llm.resolve_effort(None)
except ValueError:  # a bad CPR_LLM_EFFORT: fall back to the default and say so in Settings
    _default_effort = llm.DEFAULT_EFFORT
_effort = ss.get("effort", _default_effort)
try:
    _doc = json.loads(_raw)
    _is_export = isinstance(_doc, dict) and is_export(_doc)
except json.JSONDecodeError:
    _doc, _is_export = None, False
_key = hashlib.sha1(f"{_raw}|{_use_ai}|{_model}|{_effort}".encode()).hexdigest()
_draft = ss.drafts.get(_key)
streaming = bool(isinstance(_doc, dict) and _use_ai and not _is_export and (_draft is None))

bar_brand, bar_mode, bar_progress, bar_settings = st.columns([2.4, 2.2, 1.6, 0.9], vertical_alignment="center")
with bar_brand:
    st.markdown(f"<div class='brand'>{TOOL_NAME}<span class='mono'>v{__version__}</span></div>", unsafe_allow_html=True)
with bar_mode:
    st.segmented_control("Mode", ["Review", "Fieldwork"], key="mode", label_visibility="collapsed", disabled=streaming)
mode = ss.get("mode") or "Review"
settings = bar_settings.popover("Settings", disabled=streaming)
with settings:
    st.markdown("**Input**")
    example = st.selectbox("Example", EXAMPLES, index=EXAMPLES.index(_first), key="example")
    pasted = st.text_area("Or paste a brief or a saved export (JSON)", key="paste", height=120,
                          placeholder='{"assumptions": [...]}')
    st.markdown("**Model**")
    use_ai = st.toggle("Model guide", value=True, key="use_ai",
                       help="Off is the --no-llm report: the scaffold guide and the verifier alone, edited by hand.")
    preset = st.selectbox("Preset", _labels, index=_start, key="preset", disabled=not use_ai)
    custom = st.text_input("litellm model id", value="" if MODEL_PRESETS[preset] else llm.resolve_model(None),
                           key="custom_model", placeholder="provider/model",
                           disabled=not use_ai or MODEL_PRESETS[preset] is not None)
    model = MODEL_PRESETS[preset] or custom.strip() or None
    effort = st.selectbox("Reasoning effort", llm.EFFORTS, index=llm.EFFORTS.index(_default_effort), key="effort",
                          disabled=not use_ai,
                          help="Sent to reasoning models only. Precedence: this picker, then CPR_LLM_EFFORT, then medium.")
    st.caption(f"Using `{llm.resolve_model(model)}` at effort {effort} (sent to reasoning models only). "
               f"Precedence: picker, then CPR_LLM_MODEL, then {llm.DEFAULT_MODEL}. A saved export never "
               "re-drafts; asking for a revision calls the model.")

status_box = st.empty()


def show_status(text: str, live: bool = False) -> None:
    dot = "<span class='dot' aria-hidden='true'></span>" if live else ""
    status_box.markdown(f"<div class='status' role='status' aria-live='polite'>{dot}{esc(text)}</div>",
                        unsafe_allow_html=True)


raw = pasted.strip() or (EXAMPLES_DIR / example).read_text(encoding="utf-8")
try:
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        raise ValueError("Expected a JSON object at the top level.")
    base = report_from_export(doc) if is_export(doc) else analyze(doc)
except (json.JSONDecodeError, ValueError) as exc:
    st.error(f"Could not read the input: {exc}")
    st.stop()


# ----------------------------------------------------------------------------- streaming draft
def on_stop() -> None:
    d = ss.drafts.get(ss.get("stream_key"))
    if d and d["status"] == "drafting":
        d["status"] = "stopped"


def run_stream(key: str) -> None:
    """Draw sections as the model writes them, checking each one as it lands."""
    d = {"sections": [], "dropped": [], "status": "drafting", "note": "", "model": llm.resolve_model(model),
         "effort": llm.sent_effort(llm.resolve_model(model), effort), "usage": llm.new_usage(),
         "started": time.time()}
    ss.drafts[key] = d
    ss.stream_key = key
    st.button("Stop", key="stop-draft", on_click=on_stop, help="End the draft and keep the sections that arrived.")
    st.markdown(f"<div class='muted'>{esc(d['model'])} is drafting the guide. Each section is checked by the "
                "rules as it arrives. Nothing is final until you decide.</div>", unsafe_allow_html=True)
    show_status("Waiting for the first section", live=True)
    area = st.container()
    for ev in llm.stream_sections(base, model, effort=effort, usage=d["usage"]):
        if ev.kind == "progress":
            show_status(f"Drafting {ev.section_id}", live=True)
        elif ev.kind == "section":
            s = ev.section
            show_status(f"Checking {s.id}", live=True)
            d["sections"].append(s)
            d["dropped"] += ev.dropped
            gc = check_guide(Guide(origin="model", sections=d["sections"]), base.brief)
            found = gc.section_findings(s.id)
            mins = f"{s.minutes:g} min" if s.minutes is not None else ""
            targets = "".join(f"<span class='tchip'>{esc(t)}</span>" for t in s.targets)
            area.markdown(
                f"<div class='scard arrive'><div class='eyebrow'>{esc(s.kind)} · {mins}</div>"
                f"<div class='pvrow'>{pv_html('M')}<div><h3><span class='mono muted'>{esc(s.id)}</span> "
                f"{esc(s.title)}</h3>{targets}{signal_html(s, found)}{questions_html(s, found)}</div></div></div>",
                unsafe_allow_html=True)
        elif ev.kind == "failed":
            d["note"] = ev.reason
            break
    d["elapsed"] = round(time.time() - d["started"])
    d["status"] = "done" if not d["note"] else "failed"
    st.rerun()


if streaming:
    run_stream(_key)
    st.stop()

draft = ss.drafts.get(_key) if (use_ai and not is_export(doc)) else None
if draft is not None and draft["status"] == "drafting":
    # The previous run ended mid-stream without Stop (for example a page interaction): keep what arrived.
    draft["status"], draft["note"] = "stopped", draft["note"] or "interrupted"
if draft is not None:
    n = len(draft["sections"])
    if draft["status"] == "stopped":
        note = f"stopped after {n} section{'s' if n != 1 else ''}" + (" (interrupted)" if draft["note"] == "interrupted" else "")
        report = llm.guide_from_stream(base, draft["sections"], draft["model"], draft["dropped"], incomplete=True, note=note,
                                       effort=draft.get("effort"), usage=draft.get("usage"))
    elif draft["status"] == "failed":
        report = llm.guide_from_stream(base, draft["sections"], draft["model"], draft["dropped"],
                                       incomplete=bool(n), note=draft["note"] if not n else f"stream ended early: {draft['note']}",
                                       effort=draft.get("effort"), usage=draft.get("usage"))
    else:
        report = llm.guide_from_stream(base, draft["sections"], draft["model"], draft["dropped"],
                                       effort=draft.get("effort"), usage=draft.get("usage"))
else:
    report = base

sources = {ORIGIN_LABEL[c.guide.origin]: c for c in report.checks}
with settings:
    st.markdown("**Guide source**")
    source = st.radio("Guide source", list(sources), key="source-" + "-".join(sources), horizontal=True,
                      label_visibility="collapsed",
                      help="Every source is checked by the same rules. Your decisions can mix sections from any of them.")
    with st.expander("Why this paradigm"):
        st.caption(AI_PARADIGM)
        st.write(AI_PARADIGM_RATIONALE)
    st.caption("The tool designs and checks an instrument. It never says whether an assumption is true.")

gc = sources.get(source) or report.lead
guide = gc.guide
can_ask = bool(use_ai)

# ----------------------------------------------------------------------------- state
# Keyed on the report, not on the guide source shown, so decisions survive switching sources.
run_key = hashlib.sha1(f"{raw}|{use_ai}|{model}|{report.model}|{len(report.lead.guide.sections)}|"
                       f"{report.lead.guide.incomplete}".encode()).hexdigest()
if ss.get("run_key") != run_key:
    ss.run_key = run_key
    ss.store = us.store_from_report(report)
    ss.proposals = list(report.proposals)
    ss.editing = ss.reopen = ss.ask = ss.ask_error = ss.changed = None
    ss.active = None
if ss.get("active_source") != guide.origin:
    ss.active_source = guide.origin
    ss.active = None
if ss.active is None or (ss.active != us.OVERVIEW and ss.active not in {s.id for s in guide.sections}):
    ss.active = us.next_undecided(guide, ss.store, None) or us.OVERVIEW

decided = us.decided_report(report, ss.store, ss.proposals)
done, total = us.progress(ss.store, guide)
with bar_progress:
    st.markdown(f"<div class='progress'>{done} of {total} decided</div>", unsafe_allow_html=True)

if guide.origin == "model":
    state = (f"Incomplete draft: {guide.note}" if guide.incomplete else
             f"Drafted by {guide.model}" + (f" in {draft['elapsed']} s" if draft and draft.get("elapsed") else ""))
    show_status(f"{state} · {len(guide.sections)} sections, each checked by the rules")
else:
    show_status(f"{GUIDE_TITLE[guide.origin]} · {len(guide.sections)} sections, checked by the rules")


# ----------------------------------------------------------------------------- callbacks
def on_select(sid: str) -> None:
    ss.active, ss.editing, ss.reopen, ss.ask_error = sid, None, None, None


def on_decide(section, action: str, edit=None) -> None:
    ss.store = us.record(ss.store, section, action, edit, decided_at=now_iso())
    ss.editing, ss.reopen = None, None
    ss.active = us.next_undecided(guide, ss.store, section.id) or section.id
    ss.changed = ss.active  # the section that comes into view arrives with a short fade


def on_save(section) -> None:
    k = f"{section.origin}:{section.id}"
    shown = us.shown_section(ss.store, section)
    edit_now = us.edit_from_form(shown, ss.get(f"edit-q-{k}", ""), ss.get(f"edit-sig-{k}", shown.disconfirming_signal))
    final = us.apply_edit(shown, edit_now) if edit_now else shown
    on_decide(section, "revise", us.edit_between(section, final))


def on_revise(section) -> None:
    ss.editing = us.key_of(section)


def on_cancel() -> None:
    ss.editing = None


def on_reopen(section) -> None:
    ss.reopen = us.key_of(section)


def on_clear(section) -> None:
    ss.store = us.clear(ss.store, section)
    ss.reopen = None
    ss.changed = section.id


def on_mode(target: str) -> None:
    ss.mode = target


def on_ask(scope: str, sid: str | None, field_key: str) -> None:
    text = (ss.get(field_key) or "").strip()
    if text:
        ss.ask = {"scope": scope, "sid": sid, "instruction": text}
        ss.ask_error = None


def on_accept_proposal(pid: str) -> None:
    p = next(x for x in ss.proposals if x.id == pid)
    ss.store, ss.proposals = us.accept_proposal(ss.store, ss.proposals, p, gc, now=now_iso())
    if p.scope == "section":
        ss.active = us.next_undecided(guide, ss.store, p.section_ids[0]) or p.section_ids[0]
        ss.changed = ss.active


def on_reject_proposal(pid: str) -> None:
    p = next(x for x in ss.proposals if x.id == pid)
    ss.proposals = us.reject_proposal(ss.proposals, p, now=now_iso())


# A pending instruction is sent here, in the script run, so the status line can say what is happening.
if ss.get("ask"):
    ask, ss.ask = ss.ask, None
    mid = llm.resolve_model(model)
    shown = us.shown_guide(gc, ss.store)
    try:
        if ask["scope"] == "section":
            cur = next(s for s in shown.sections if s.id == ask["sid"])
            show_status(f"Asking {mid} to revise {cur.id}: {ask['instruction']}", live=True)
            found = check_guide(shown, report.brief).section_findings(cur.id)
            sec, why = llm.propose_section(report, cur, ask["instruction"], found, model, effort=effort)
            secs = [sec]
        else:
            show_status(f"Asking {mid} to revise the guide: {ask['instruction']}", live=True)
            secs, why = llm.propose_guide(report, check_guide(shown, report.brief), ask["instruction"], model,
                                          current=shown.sections, effort=effort)
        p = us.make_proposal(report, gc, ss.store, ask["scope"], secs, why, ask["instruction"], mid,
                             ss.proposals, now=now_iso())
        ss.proposals = ss.proposals + [p]
    except llm.ModelUnavailable as exc:
        ss.ask_error = (ask["scope"], ask["sid"], f"No proposal: {exc}. "
                        "The section is unchanged; you can still edit it by hand.")
    st.rerun()


# ----------------------------------------------------------------------------- review
def coverage_html() -> str:
    secs = [s for s in guide.sections if s.kind == "core"]
    head = "".join(f"<th>{esc(s.id)}</th>" for s in secs)
    rows = []
    for aid, hits in gc.coverage.items():
        cells = "".join("<td class='hit'>&#9679;</td>" if s.id in hits else "<td></td>" for s in secs)
        n_cls = " class='zero'" if not hits else ""
        rows.append(f"<tr><th>{esc(aid)}</th>{cells}<td{n_cls}>{len(hits)}</td></tr>")
    return f"<table class='cov'><tr><th></th>{head}<th>n</th></tr>{''.join(rows)}</table>"


def delta_html(before, after) -> str:
    rows = us.findings_delta(before, after)
    if not rows:
        return "<div class='delta muted'>No findings before or after.</div>"
    word = {"gone": "gone", "new": "new", "kept": "still"}
    return "".join(f"<div class='delta'><span class='k'>{word[k]}</span><span class='mono'>{esc(f.rule_id)}</span> "
                   f"<span class='muted'>{esc(f.location)} · {f.severity}</span></div>" for k, f in rows)


def diff_html(current, proposed) -> str:
    out = []
    for row in us.section_diff(current, proposed):
        segs = "".join(f"<ins>{esc(t)}</ins>" if op == "ins" else f"<del>{esc(t)}</del>" if op == "del" else esc(t)
                       for op, t in row["segments"])
        out.append(f"<div class='drow {row['kind']}'><span class='lab'>{esc(row['label'])}</span><span class='txt'>{segs}</span></div>")
    return "".join(out)


def proposal_panel(p, current_by_id) -> None:
    st.markdown(f"<div class='proposal arrive'><div class='eyebrow'>Proposed revision · <span class='mono'>{esc(p.model)}</span>"
                f"</div><div class='muted'>You asked: “{esc(p.instruction)}”</div>"
                + (f"<div class='why'>{esc(p.rationale)}</div>" if p.rationale else "")
                + "".join((f"<div class='eyebrow' style='margin-top:0.8rem'>{esc(s.id)} · {esc(current_by_id[s.id].title)}</div>"
                           if p.scope == "guide" else "") + diff_html(current_by_id[s.id], s) for s in p.sections)
                + "<div class='eyebrow' style='margin-top:0.9rem'>Checked by the rules, before and after</div>"
                + delta_html(p.findings_before, p.findings_after) + "</div>", unsafe_allow_html=True)
    c1, c2, _ = st.columns([1.3, 1.2, 4], gap="small")
    c1.button("Accept proposal", type="primary", key=f"acc-{p.id}", on_click=on_accept_proposal, args=(p.id,))
    c2.button("Reject proposal", key=f"rej-{p.id}", on_click=on_reject_proposal, args=(p.id,),
              help="Discards the proposal. The section stays as it was, and stays undecided if it was.")


def ask_box(scope: str, sid: str | None, placeholder: str) -> None:
    if not can_ask:
        return
    fk = f"askq-{guide.origin}-{sid or 'guide'}"
    with st.form(key=f"askf-{guide.origin}-{sid or 'guide'}", clear_on_submit=True, border=False, enter_to_submit=True):
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom", gap="small")
        c1.text_input("Ask the model to revise " + ("this section" if scope == "section" else "the guide"),
                      key=fk, placeholder=placeholder)
        c2.form_submit_button("Ask", on_click=on_ask, args=(scope, sid, fk))
    err = ss.get("ask_error")
    if err and err[0] == scope and err[1] == sid:
        st.markdown(f"<div class='muted'>{esc(err[2])}</div>", unsafe_allow_html=True)


def render_overview() -> None:
    st.markdown("<div class='eyebrow'>Overview</div>", unsafe_allow_html=True)
    inc = "<span class='incomplete'>incomplete</span>" if guide.incomplete else ""
    st.markdown(f"<h2 class='title'>{esc(GUIDE_TITLE[guide.origin])}{inc}</h2>", unsafe_allow_html=True)
    who = f"<span class='mono'>{esc(guide.model)}</span> · " if guide.model else (
        "rule-based, no model · " if guide.origin == "scaffold" else "")
    session = f" of {report.brief.session_minutes:g}" if report.brief.session_minutes else ""
    shown = us.shown_guide(gc, ss.store)
    shown_check = check_guide(shown, report.brief)
    st.markdown(f"<div class='muted'>{who}{len(guide.sections)} sections · {shown_check.total_minutes:g} min{session} · "
                f"{done} of {total} decided</div>", unsafe_allow_html=True)
    if guide.incomplete:
        st.markdown(f"<p class='muted' style='margin-top:0.6rem'>This draft is incomplete ({esc(guide.note)}). "
                    "The sections that arrived are checked and can be decided; the guide-level checks below "
                    "show what is missing.</p>", unsafe_allow_html=True)
    if report.brief.goal:
        st.markdown(f"<p style='margin-top:1rem'>{esc(report.brief.goal)}</p>", unsafe_allow_html=True)
    p = us.pending(ss.proposals, "guide", guide.origin)
    if p:
        proposal_panel(p, {s.id: s for s in shown.sections})
    else:
        ask_box("guide", None, "For example: cut the warm-up to 3 minutes")
    if report.readiness:
        st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
        st.markdown("**Brief readiness**")
        st.markdown("".join(f"<div class='delta'><span class='mono'>{esc(f.rule_id)}</span> "
                            f"<span class='muted'>{f.severity}</span> · {esc(f.message)}</div>"
                            for f in report.readiness), unsafe_allow_html=True)
    st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
    st.markdown("**Guide-level checks** <span class='muted'>on the guide as you have revised it</span>",
                unsafe_allow_html=True)
    level = us.guide_level_findings(shown_check)
    st.markdown("".join(f"<div class='delta'><span class='mono'>{esc(f.rule_id)}</span> "
                        f"<span class='muted'>{f.severity}</span> · {esc(f.message)}</div>" for f in level) if level else
                "<div class='muted'>None. Every assumption is targeted, the minutes fit the session and "
                "the sequence holds.</div>", unsafe_allow_html=True)
    st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
    st.markdown("**Coverage** <span class='muted'>assumption by core section, counts only</span>", unsafe_allow_html=True)
    st.markdown(coverage_html(), unsafe_allow_html=True)
    if guide.dropped:
        st.markdown(f"<div class='muted'>Dropped from the model reply, not used: "
                    f"<span class='mono'>{esc(', '.join(guide.dropped))}</span></div>", unsafe_allow_html=True)
    if decided.final is not None:
        f = decided.final
        st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
        st.markdown("**Your final guide so far**")
        st.markdown(f"<div class='muted'>{len(f.guide.sections)} sections · {f.total_minutes:g} min · "
                    f"checked again: {len(f.findings)} findings</div>", unsafe_allow_html=True)
        final_level = us.guide_level_findings(f)
        if final_level:
            st.markdown("".join(f"<div class='delta'><span class='mono'>{esc(x.rule_id)}</span> "
                                f"<span class='muted'>{x.severity}</span> · {esc(x.message)}</div>" for x in final_level),
                        unsafe_allow_html=True)


def render_section(s) -> None:
    k = f"{s.origin}:{s.id}"
    d = ss.store.get(us.key_of(s))
    shown = us.shown_section(ss.store, s)
    shown_check = check_guide(us.shown_guide(gc, ss.store), report.brief)
    found = shown_check.section_findings(s.id)
    sec_code, q_codes = us.provenance(ss.store, s)
    anim = " arrive" if ss.get("changed") == s.id else ""

    mins = f"{shown.minutes:g} min" if shown.minutes is not None else "no minutes"
    targets = "".join(f"<span class='tchip'>{esc(t)}</span>" for t in shown.targets)
    st.markdown(f"<div class='{anim.strip()}'><div class='eyebrow'>{esc(shown.kind)} · {mins}</div>"
                f"<div class='pvrow'>{pv_html(sec_code)}<div><h2 class='title'><span class='mono' "
                f"style='color:var(--muted);font-size:1rem;margin-right:10px'>{esc(s.id)}</span>{esc(shown.title)}</h2>"
                f"{targets}{signal_html(shown, found)}</div></div>{questions_html(shown, found, q_codes, s.id)}</div>",
                unsafe_allow_html=True)

    if s.trace and (s.trace.why or s.trace.alternatives):
        with st.expander(TRACE_LABEL[s.origin]):
            if s.trace.why:
                st.write(s.trace.why)
            for a in s.trace.alternatives:
                st.markdown(f"**Considered:** {a.design}" + (f"  \n**Rejected because:** {a.rejected_because}"
                                                             if a.rejected_because else ""))

    p = us.pending(ss.proposals, "section", s.origin, s.id)
    if p:
        st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
        proposal_panel(p, {shown.id: shown})
        return

    st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
    if ss.editing == us.key_of(s):
        st.text_area("Questions: one per line, a line starting with '- ' is a probe",
                     value=us.questions_to_text(shown), key=f"edit-q-{k}", height=200)
        if s.kind == "core":
            st.text_input("Disconfirms if", value=shown.disconfirming_signal, key=f"edit-sig-{k}")
        c1, c2, _ = st.columns([1.1, 0.8, 4.6], gap="small")
        c1.button("Save revision", type="primary", key=f"save-{k}", on_click=on_save, args=(s,))
        c2.button("Cancel", key=f"cancel-{k}", on_click=on_cancel)
        return
    ask_box("section", s.id, "For example: make this less leading")
    if d and ss.reopen != us.key_of(s):
        c1, c2, _ = st.columns([3, 1, 2.5], vertical_alignment="center")
        how = ""
        if d.action == "revise":
            how = " by the model at your instruction" if d.edit_source == "model" else " by you"
        c1.markdown(f"<div class='decided'><span class='mark'>{us.STATUS_MARK[d.action]}</span>"
                    f"{us.STATUS_WORD[d.action].capitalize()}{how}</div>", unsafe_allow_html=True)
        c2.button("Change", key=f"reopen-{k}", on_click=on_reopen, args=(s,))
    else:
        c1, c2, c3, c4, _ = st.columns([0.75, 0.75, 0.75, 1.3, 3.6], gap="small")
        c1.button("Accept", type="primary", key=f"accept-{k}", on_click=on_decide, args=(s, "accept"))
        c2.button("Revise", key=f"revise-{k}", on_click=on_revise, args=(s,), help="Edit the questions and signal by hand.")
        c3.button("Reject", key=f"reject-{k}", on_click=on_decide, args=(s, "reject"))
        if d:
            c4.button("Mark undecided", key=f"clear-{k}", on_click=on_clear, args=(s,))


def render_review() -> None:
    if report.model_note:
        note = report.model_note[:1].upper() + report.model_note[1:]
        st.info(f"{note}. Showing the --no-llm scaffold and verifier. Check the model id and its provider key "
                "in Settings.")
    if report.readiness:
        n = len(report.readiness)
        st.warning(f"The brief has {n} readiness finding{'s' if n != 1 else ''}. See Overview at the top of the list.")
    rail, main = st.columns([1, 2.9], gap="large")
    with rail:
        only = st.toggle("Undecided only", key="undecided_only")
        with st.container(key="rail"):
            st.button("Overview" + ("  \nincomplete draft" if guide.incomplete else ""), key="rail-overview",
                      on_click=on_select, args=(us.OVERVIEW,), type="primary" if ss.active == us.OVERVIEW else "secondary")
            for sid in us.rail_ids(guide, ss.store, only, keep=ss.active):
                s = next(x for x in guide.sections if x.id == sid)
                status = us.status(ss.store, s)
                shown = us.shown_section(ss.store, s)
                mins = f"{shown.minutes:g} min" if shown.minutes is not None else "no min"
                code = us.provenance(ss.store, s)[0]
                label = f"{us.STATUS_MARK[status]} {s.id} · {shown.title}  \n{mins} · {code}"
                st.button(label, key=f"rail-{s.origin}-{s.id}", on_click=on_select, args=(s.id,),
                          type="primary" if ss.active == s.id else "secondary")
        st.markdown(legend_html(), unsafe_allow_html=True)
        if not us.next_undecided(guide, ss.store, None):
            st.markdown("<div class='muted' style='margin-top:1rem'>Every section is decided.</div>", unsafe_allow_html=True)
            st.button("Open Fieldwork", key="to-fieldwork", on_click=on_mode, args=("Fieldwork",))
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        st.download_button("Save export (JSON)", json.dumps(to_export(decided), indent=2),
                           file_name="guide-export.json", mime="application/json", key="save-export")
    with main:
        if ss.active == us.OVERVIEW:
            render_overview()
        else:
            render_section(next(x for x in guide.sections if x.id == ss.active))
    ss.changed = None


# ----------------------------------------------------------------------------- fieldwork
def render_fieldwork_doc() -> None:
    _, mid, _ = st.columns([1, 2.6, 1])
    with mid:
        if decided.final is None or not decided.final.guide.sections:
            st.markdown("<div class='doc'><h1>Nothing to take into the field yet</h1>"
                        "<p class='muted'>Fieldwork shows only the sections you accept or revise. Nothing is final "
                        "until you decide.</p></div>", unsafe_allow_html=True)
            st.button("Go to Review", type="primary", key="to-review", on_click=on_mode, args=("Review",))
            return
        st.download_button("Download Markdown", render_fieldwork(decided), file_name="discussion-guide.md",
                           mime="text/markdown", type="primary", key="dl-md")
        b, f = report.brief, decided.final
        meta = [b.method] if b.method else []
        if b.audience:
            meta.append(b.audience)
        meta.append(f"{f.total_minutes:g} min planned" + (f" of {b.session_minutes:g}" if b.session_minutes else ""))
        out = [f"<div class='doc'><h1>{esc(b.goal or 'Discussion guide')}</h1>",
               f"<p class='muted'>{esc(' · '.join(meta))}</p>"]
        if b.assumptions:
            out.append("<p style='margin:1.4rem 0 0.3rem 0'><b>Assumptions this guide puts at risk</b></p>"
                       "<ul class='assume'>")
            out += [f"<li>{esc(a.statement)}</li>" for a in b.assumptions]
            out.append("</ul>")
        for s in f.guide.sections:
            mins = f"<span class='muted'>{s.minutes:g} min</span>" if s.minutes is not None else ""
            out.append(f"<h3>{esc(s.title)}{mins}</h3>")
            if s.disconfirming_signal:
                out.append(f"<div class='listen'>Listen for: {esc(s.disconfirming_signal)}</div>")
            lis = []
            for q in s.questions:
                probes = "".join(f"<li>{esc(p)}</li>" for p in q.probes)
                lis.append(f"<li>{esc(q.text)}" + (f"<ul class='probes'>{probes}</ul>" if probes else "") + "</li>")
            if lis:
                out.append(f"<ol>{''.join(lis)}</ol>")
        out.append("</div>")
        st.markdown("".join(out), unsafe_allow_html=True)


if mode == "Fieldwork":
    render_fieldwork_doc()
else:
    render_review()
