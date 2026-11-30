"""Streamlit UI. Run: streamlit run discussion_guide_architect/app.py

Two modes. Review walks the guide one section at a time and records the researcher's
accept / revise / reject decisions. Fieldwork shows the decided guide as a document to
take into a session.
"""

from __future__ import annotations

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
from discussion_guide_architect import ui_state as us  # noqa: E402
from discussion_guide_architect.engine import analyze, apply_edit, lint_section  # noqa: E402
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
    TOOL_NAME,
)

ACCENT = "#4f3d8f"  # Frame A violet, keep in sync with .streamlit/config.toml
SEVERITY_DOT = {"high": "#9b2c2c", "medium": "#b7791f", "low": "#8a8478"}
EXAMPLES_DIR = _ROOT / "examples"
EXAMPLES = sorted(p.name for p in EXAMPLES_DIR.glob("*.json"))
DEFAULT_EXAMPLE = "onboarding-brief.export.json"
# litellm ids, checked against litellm's model list. Each needs its provider key in the environment.
MODEL_PRESETS = {
    "Anthropic · Claude Opus 5.5 (default)": DEFAULT_MODEL,
    "Anthropic · Claude Sonnet 5.5": "anthropic/claude-sonnet-5-5",
    "OpenAI · GPT-5.5": "openai/gpt-5.5",
    "Google · Gemini 3.5 Flash": "gemini/gemini-3.5-flash",
    "Local · Ollama llama3.1": "ollama/llama3.1",
    "Other (type a litellm id)": None,
}
GUIDE_TITLE = {"model": "Model guide", "human": "Your draft guide", "scaffold": "Scaffold guide"}
TRACE_LABEL = {"model": "Model reasoning", "human": "Your rationale", "scaffold": "Scaffold note"}
ss = st.session_state

st.set_page_config(page_title=TOOL_NAME, layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600&family=DM+Mono&display=swap');
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"], .stDeployButton {{ display: none !important; }}
html, body, .stApp, .stMarkdown, button, input, textarea {{ font-family: 'DM Sans', sans-serif; }}
.stApp {{ background: #fbfaf8; color: #1f1d1a; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1240px; }}
.mono, code {{ font-family: 'DM Mono', monospace; font-size: 0.86em; }}
.brand {{ font-weight: 600; font-size: 1.05rem; }}
.brand .mono {{ color: #8a8478; font-weight: 400; margin-left: 6px; }}
.progress {{ font-family: 'DM Mono', monospace; font-size: 0.85rem; color: #5a554c; text-align: right; }}
.muted {{ color: #8a8478; font-size: 0.88rem; }}
.eyebrow {{ color: #8a8478; font-size: 0.82rem; letter-spacing: 0.02em; text-transform: uppercase; margin-bottom: 2px; }}
h2.title {{ font-weight: 600; font-size: 1.6rem; margin: 0 0 0.4rem 0; line-height: 1.3; }}
.tchip {{ display: inline-block; font-family: 'DM Mono', monospace; font-size: 0.78rem; color: {ACCENT};
          background: #f1edf8; border-radius: 5px; padding: 1px 7px; margin-right: 4px; }}
.ochip {{ display: inline-block; font-family: 'DM Mono', monospace; font-size: 0.75rem; color: #5a554c;
          background: #f0ece4; border-radius: 5px; padding: 1px 7px; margin-left: 8px; text-transform: none; }}
.signal {{ margin: 1.1rem 0 0.2rem 0; line-height: 1.6; }}
.signal b {{ font-weight: 600; }}
ol.qs {{ padding-left: 1.4rem; margin: 1.2rem 0 0.6rem 0; }}
ol.qs > li {{ margin-bottom: 1.1rem; line-height: 1.6; font-size: 1.02rem; }}
ul.probes {{ list-style: none; padding-left: 0.2rem; margin: 0.3rem 0 0 0; }}
ul.probes li {{ color: #5a554c; font-size: 0.95rem; margin: 0.15rem 0; }}
ul.probes li::before {{ content: "\\2013"; color: #b5aea2; margin-right: 0.5rem; }}
.flag {{ font-size: 0.84rem; color: #5a554c; margin: 0.25rem 0 0 0; line-height: 1.45; }}
.flag .dot {{ display: inline-block; width: 6px; height: 6px; border-radius: 50%; margin: 0 6px 1px 0; }}
.flag .mono {{ margin-right: 6px; color: #3d3a34; }}
.rule {{ border: 0; border-top: 1px solid #ece7de; margin: 1.4rem 0; }}
.decided {{ color: #3d3a34; font-size: 0.95rem; }}
.decided .mark {{ color: {ACCENT}; font-weight: 600; margin-right: 6px; }}
table.cov {{ border-collapse: collapse; font-size: 0.84rem; margin: 0.4rem 0 0.8rem 0; }}
table.cov th, table.cov td {{ padding: 4px 10px; text-align: center; border-bottom: 1px solid #ece7de; }}
table.cov th {{ font-family: 'DM Mono', monospace; font-weight: 400; color: #5a554c; }}
table.cov td.hit {{ color: {ACCENT}; }}
table.cov td.zero {{ color: #9b2c2c; font-weight: 600; }}
/* rail: plain rows, the active one tinted with a violet edge */
.st-key-rail [data-testid="stButton"], .st-key-rail .stButton {{ width: 100%; }}
.st-key-rail button {{ width: 100%; justify-content: flex-start; text-align: left; border: none;
    border-left: 3px solid transparent; border-radius: 4px; background: transparent; box-shadow: none;
    padding: 0.45rem 0.7rem; min-height: 0; color: #3d3a34; }}
.st-key-rail button p {{ text-align: left; font-size: 0.92rem; line-height: 1.35; }}
.st-key-rail button:hover {{ background: #f3efe8; color: #1f1d1a; }}
.st-key-rail button[kind="primary"], .st-key-rail [data-testid="stBaseButton-primary"] {{
    background: #f1edf8; border-left: 3px solid {ACCENT}; color: #1f1d1a; }}
.st-key-rail [data-testid="stVerticalBlock"] {{ gap: 0.15rem; }}
/* fieldwork document */
.doc {{ line-height: 1.65; font-size: 1.04rem; }}
.doc h1 {{ font-weight: 600; font-size: 1.75rem; line-height: 1.3; margin-bottom: 0.3rem; }}
.doc h3 {{ font-weight: 600; font-size: 1.2rem; margin: 2.2rem 0 0.2rem 0; }}
.doc h3 .muted {{ font-weight: 400; margin-left: 8px; }}
.doc .listen {{ font-size: 0.9rem; color: #5a554c; font-style: italic; margin: 0.2rem 0 0.6rem 0; }}
.doc ol {{ padding-left: 1.4rem; }}
.doc ol > li {{ margin-bottom: 0.7rem; }}
.doc .assume li {{ font-size: 0.95rem; color: #3d3a34; }}
</style>
""",
    unsafe_allow_html=True,
)


def esc(text) -> str:
    return html.escape(str(text or ""))


def flag_html(f) -> str:
    return (f"<div class='flag'><span class='dot' style='background:{SEVERITY_DOT[f.severity]}'></span>"
            f"<span class='mono'>{esc(f.rule_id)}</span>{esc(f.message)}</div>")


@st.cache_data(show_spinner=False)
def designed(raw_json: str, model_id):
    """Cached so a rerun with unchanged inputs does not call the model again."""
    from discussion_guide_architect.llm import enrich

    return enrich(analyze(json.loads(raw_json)), model=model_id)


# ----------------------------------------------------------------------------- top bar + settings
qp = st.query_params
if "mode" not in ss:
    ss["mode"] = "Fieldwork" if qp.get("mode", "").lower() == "fieldwork" else "Review"
_wanted = qp.get("example", DEFAULT_EXAMPLE)
_first = _wanted if _wanted in EXAMPLES else (DEFAULT_EXAMPLE if DEFAULT_EXAMPLE in EXAMPLES else EXAMPLES[0])

bar_brand, bar_mode, bar_progress, bar_settings = st.columns([2.4, 2.2, 1.6, 0.9], vertical_alignment="center")
with bar_brand:
    st.markdown(f"<div class='brand'>{TOOL_NAME}<span class='mono'>v{__version__}</span></div>", unsafe_allow_html=True)
with bar_mode:
    st.segmented_control("Mode", ["Review", "Fieldwork"], key="mode", label_visibility="collapsed")
mode = ss.get("mode") or "Review"  # clicking the active segment clears it; stay in Review
settings = bar_settings.popover("Settings")
with settings:
    st.markdown("**Input**")
    # The start comes from index, not a pre-set session value, so the dropdown shows what is loaded.
    example = st.selectbox("Example", EXAMPLES, index=EXAMPLES.index(_first), key="example")
    pasted = st.text_area("Or paste a brief or a saved export (JSON)", key="paste", height=120,
                          placeholder='{"assumptions": [...]}')
    st.markdown("**Model**")
    use_ai = st.toggle("Model guide", value=True, key="use_ai",
                       help="Off is the --no-llm report: the scaffold guide and the verifier alone.")
    env_model = resolve_model(None)
    labels = list(MODEL_PRESETS)
    start = next((i for i, k in enumerate(labels) if MODEL_PRESETS[k] == env_model), len(labels) - 1)
    preset = st.selectbox("Preset", labels, index=start, disabled=not use_ai)
    custom = st.text_input("litellm model id", value="" if MODEL_PRESETS[preset] else env_model,
                           placeholder="provider/model", disabled=not use_ai or MODEL_PRESETS[preset] is not None)
    model = MODEL_PRESETS[preset] or custom.strip() or None
    st.caption(f"Using `{resolve_model(model)}`. Precedence: picker, then CPR_LLM_MODEL, then {DEFAULT_MODEL}. "
               "A saved export never calls the model.")

raw = pasted.strip() or (EXAMPLES_DIR / example).read_text(encoding="utf-8")
try:
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        raise ValueError("Expected a JSON object at the top level.")
    if is_export(doc):
        report = report_from_export(doc)
    elif use_ai:
        with st.spinner(f"Designing a guide with {resolve_model(model)}..."):
            report = designed(raw, model)
    else:
        report = analyze(doc)
except (json.JSONDecodeError, ValueError) as exc:
    st.error(f"Could not read the input: {exc}")
    st.stop()

sources = {ORIGIN_LABEL[c.guide.origin]: c for c in report.checks}
with settings:
    st.markdown("**Guide source**")
    # Keyed by the available sources, so a stale choice never outlives a change of input.
    source = st.radio("Guide source", list(sources), key="source-" + "-".join(sources), horizontal=True,
                      label_visibility="collapsed",
                      help="Every source is verified with the same rules. Your decisions can mix sections from any of them.")
    with st.expander("Why this paradigm"):
        st.caption(AI_PARADIGM)
        st.write(AI_PARADIGM_RATIONALE)
    st.caption("The tool designs and checks an instrument. It never says whether an assumption is true.")

gc = sources.get(source) or report.lead
guide = gc.guide

# ----------------------------------------------------------------------------- state
run_key = hashlib.sha1(f"{raw}|{use_ai}|{model}".encode()).hexdigest()
if ss.get("run_key") != run_key:
    ss.run_key = run_key
    ss.store = us.store_from_report(report)
    ss.editing = None
    ss.reopen = None
    ss.active = None
if ss.get("active_source") != guide.origin:
    ss.active_source = guide.origin
    ss.active = None
if ss.active is None or (ss.active != us.OVERVIEW and ss.active not in {s.id for s in guide.sections}):
    ss.active = us.next_undecided(guide, ss.store, None) or us.OVERVIEW

decided = us.decided_report(report, ss.store)
done, total = us.progress(ss.store, guide)
with bar_progress:
    st.markdown(f"<div class='progress'>{done} of {total} decided</div>", unsafe_allow_html=True)


def on_select(sid: str) -> None:
    ss.active, ss.editing, ss.reopen = sid, None, None


def on_decide(section, action: str, edit=None) -> None:
    ss.store = us.record(ss.store, section, action, edit)
    ss.editing, ss.reopen = None, None
    ss.active = us.next_undecided(guide, ss.store, section.id) or section.id


def on_save(section, base) -> None:
    k = f"{section.origin}:{section.id}"
    edit = us.edit_from_form(section, ss.get(f"edit-q-{k}", ""), ss.get(f"edit-sig-{k}", section.disconfirming_signal))
    # Editing an earlier revision: keep the fields it changed that this form does not cover.
    merged = {**{f: v for f, v in (base or {}).items() if f not in ("questions", "disconfirming_signal")}, **edit}
    on_decide(section, "revise", merged)


def on_revise(section) -> None:
    ss.editing = us.key_of(section)


def on_cancel() -> None:
    ss.editing = None


def on_reopen(section) -> None:
    ss.reopen = us.key_of(section)


def on_clear(section) -> None:
    ss.store = us.clear(ss.store, section)
    ss.reopen = None


def on_mode(target: str) -> None:
    ss.mode = target


# ----------------------------------------------------------------------------- banners
st.markdown("<div style='height: 0.6rem'></div>", unsafe_allow_html=True)
if report.model_note:
    note = report.model_note[:1].upper() + report.model_note[1:]
    st.info(f"{note}. Check the model id and its provider key in Settings.")
if report.readiness and mode != "Fieldwork":
    n = len(report.readiness)
    st.warning(f"The brief has {n} readiness finding{'s' if n != 1 else ''}. See Overview at the top of the list.")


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


def render_overview() -> None:
    st.markdown("<div class='eyebrow'>Overview</div>", unsafe_allow_html=True)
    st.markdown(f"<h2 class='title'>{esc(GUIDE_TITLE[guide.origin])}</h2>", unsafe_allow_html=True)
    who = f"<span class='mono'>{esc(guide.model)}</span> · " if guide.model else (
        "rule-based, no model · " if guide.origin == "scaffold" else "")
    session = f" of {report.brief.session_minutes:g}" if report.brief.session_minutes else ""
    st.markdown(f"<div class='muted'>{who}{len(guide.sections)} sections · {gc.total_minutes:g} min{session} · "
                f"{done} of {total} decided</div>", unsafe_allow_html=True)
    if report.brief.goal:
        st.markdown(f"<p style='margin-top:1rem'>{esc(report.brief.goal)}</p>", unsafe_allow_html=True)

    if report.readiness:
        st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
        st.markdown("**Brief readiness**")
        st.markdown("".join(flag_html(f) for f in report.readiness), unsafe_allow_html=True)
    st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
    st.markdown("**Guide-level checks**")
    level = us.guide_level_findings(gc)
    st.markdown("".join(flag_html(f) for f in level) if level else
                "<div class='muted'>None. Every assumption is targeted, the minutes fit the session and "
                "the sequence holds.</div>", unsafe_allow_html=True)
    st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
    st.markdown("**Coverage** <span class='muted'>assumption by core section, counts only</span>",
                unsafe_allow_html=True)
    st.markdown(coverage_html(), unsafe_allow_html=True)
    if guide.dropped:
        st.markdown(f"<div class='muted'>Dropped from the model reply, not used: "
                    f"<span class='mono'>{esc(', '.join(guide.dropped))}</span></div>", unsafe_allow_html=True)
    if decided.final is not None:
        f = decided.final
        st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
        st.markdown("**Your final guide so far**")
        st.markdown(f"<div class='muted'>{len(f.guide.sections)} sections · {f.total_minutes:g} min · "
                    f"verified again: {len(f.findings)} findings</div>", unsafe_allow_html=True)
        final_level = us.guide_level_findings(f)
        if final_level:
            st.markdown("".join(flag_html(x) for x in final_level), unsafe_allow_html=True)


def render_section(s) -> None:
    k = f"{s.origin}:{s.id}"
    d = ss.store.get(us.key_of(s))
    shown = apply_edit(s, d.edit) if d and d.action == "revise" and d.edit else s
    if shown is s:
        found = gc.section_findings(s.id)
    else:  # lint the revision, keep the section-level findings of the original
        assumptions = {a.id: a for a in report.brief.assumptions}
        found = lint_section(shown, assumptions) + [f for f in gc.section_findings(s.id) if f.location == s.id]

    mins = f"{shown.minutes:g} min" if shown.minutes is not None else "no minutes"
    st.markdown(f"<div class='eyebrow'>{esc(shown.kind)} · {mins}<span class='ochip'>{esc(ORIGIN_LABEL[s.origin])}"
                f"</span></div>", unsafe_allow_html=True)
    targets = "".join(f"<span class='tchip'>{esc(t)}</span>" for t in shown.targets)
    st.markdown(f"<h2 class='title'><span class='mono' style='color:#8a8478;font-size:1rem;margin-right:10px'>"
                f"{esc(s.id)}</span>{esc(shown.title)}</h2>{targets}", unsafe_allow_html=True)
    if shown is not s:
        st.markdown("<div class='muted'>Showing your revision. The original stays in the export.</div>",
                    unsafe_allow_html=True)

    parts = []
    if shown.disconfirming_signal:
        parts.append(f"<div class='signal'><b>Disconfirms if:</b> {esc(shown.disconfirming_signal)}</div>")
    parts += [flag_html(f) for f in found if f.location == s.id]
    items = []
    for qi, q in enumerate(shown.questions, start=1):
        loc = f"{s.id}.q{qi}"
        qflags = "".join(flag_html(f) for f in found if f.location == loc)
        probes = ""
        if q.probes:
            lis = []
            for pi, p in enumerate(q.probes, start=1):
                pflags = "".join(flag_html(f) for f in found if f.location == f"{loc}.p{pi}")
                lis.append(f"<li>{esc(p)}{pflags}</li>")
            probes = f"<ul class='probes'>{''.join(lis)}</ul>"
        items.append(f"<li>{esc(q.text)}{qflags}{probes}</li>")
    if items:
        parts.append(f"<ol class='qs'>{''.join(items)}</ol>")
    st.markdown("".join(parts), unsafe_allow_html=True)

    if s.trace and (s.trace.why or s.trace.alternatives):
        with st.expander(TRACE_LABEL[s.origin]):
            if s.trace.why:
                st.write(s.trace.why)
            for a in s.trace.alternatives:
                st.markdown(f"**Considered:** {a.design}" + (f"  \n**Rejected because:** {a.rejected_because}"
                                                             if a.rejected_because else ""))

    st.markdown("<hr class='rule'/>", unsafe_allow_html=True)
    if ss.editing == us.key_of(s):
        st.text_area("Questions: one per line, a line starting with '- ' is a probe",
                     value=us.questions_to_text(shown), key=f"edit-q-{k}", height=200)
        if s.kind == "core":
            st.text_input("Disconfirms if", value=shown.disconfirming_signal, key=f"edit-sig-{k}")
        c1, c2, _ = st.columns([1.1, 0.8, 4.6], gap="small")
        c1.button("Save revision", type="primary", key=f"save-{k}", on_click=on_save,
                  args=(s, d.edit if d and d.action == "revise" else None))
        c2.button("Cancel", key=f"cancel-{k}", on_click=on_cancel)
    elif d and ss.reopen != us.key_of(s):
        c1, c2, _ = st.columns([3, 1, 2.5], vertical_alignment="center")
        c1.markdown(f"<div class='decided'><span class='mark'>{us.STATUS_MARK[d.action]}</span>"
                    f"{us.STATUS_WORD[d.action].capitalize()}</div>", unsafe_allow_html=True)
        c2.button("Change", key=f"reopen-{k}", on_click=on_reopen, args=(s,))
    else:
        c1, c2, c3, c4, _ = st.columns([0.75, 0.75, 0.75, 1.3, 3.6], gap="small")
        c1.button("Accept", type="primary", key=f"accept-{k}", on_click=on_decide, args=(s, "accept"))
        c2.button("Revise", key=f"revise-{k}", on_click=on_revise, args=(s,))
        c3.button("Reject", key=f"reject-{k}", on_click=on_decide, args=(s, "reject"))
        if d:
            c4.button("Mark undecided", key=f"clear-{k}", on_click=on_clear, args=(s,))


def render_review() -> None:
    rail, main = st.columns([1, 2.9], gap="large")
    with rail:
        only = st.toggle("Undecided only", key="undecided_only")
        with st.container(key="rail"):
            st.button("Overview", key="rail-overview", on_click=on_select, args=(us.OVERVIEW,),
                      type="primary" if ss.active == us.OVERVIEW else "secondary")
            for sid in us.rail_ids(guide, ss.store, only, keep=ss.active):
                s = next(x for x in guide.sections if x.id == sid)
                status = us.status(ss.store, s)
                mins = f"{s.minutes:g} min" if s.minutes is not None else "no min"
                label = f"{us.STATUS_MARK[status]} {s.id} · {s.title}  \n{mins} · {ORIGIN_LABEL[s.origin]}"
                st.button(label, key=f"rail-{s.origin}-{s.id}", on_click=on_select, args=(s.id,),
                          type="primary" if ss.active == s.id else "secondary")
        if not us.next_undecided(guide, ss.store, None):
            st.markdown("<div class='muted' style='margin-top:1rem'>Every section is decided.</div>",
                        unsafe_allow_html=True)
            st.button("Open Fieldwork", key="to-fieldwork", on_click=on_mode, args=("Fieldwork",))
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        st.download_button("Save export (JSON)", json.dumps(to_export(decided), indent=2),
                           file_name="guide-export.json", mime="application/json", key="save-export")
    with main:
        if ss.active == us.OVERVIEW:
            render_overview()
        else:
            render_section(next(x for x in guide.sections if x.id == ss.active))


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
