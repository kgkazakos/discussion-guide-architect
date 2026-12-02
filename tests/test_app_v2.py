"""AppTest checks for streaming, revise-by-asking, inline findings and provenance (model mocked)."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from discussion_guide_architect import llm  # noqa: E402
from discussion_guide_architect.engine import parse_guide  # noqa: E402

from helpers import good_guide  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "discussion_guide_architect" / "app.py")
EXPORT = Path(__file__).resolve().parent.parent / "examples" / "onboarding-brief.export.json"
LINES = [json.dumps(s) + "\n" for s in good_guide()]
REAL_STREAM = llm.stream_sections


def html_text(at) -> str:
    return "\n".join(m.value for m in at.markdown if not m.value.lstrip().startswith("<style>"))


def start(monkeypatch, example="onboarding-brief.export.json"):
    monkeypatch.setenv("CPR_LLM_MODEL", "none/none")
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["example"] = example
    at.run()
    assert not at.exception, at.exception
    return at


def click(at, key):
    at.button(key=key).click().run()
    assert not at.exception, at.exception


# ----------------------------------------------------------------------------- streaming
def test_streamed_sections_become_the_model_guide(monkeypatch):
    monkeypatch.setattr(llm, "stream_sections", lambda r, m=None, **k: REAL_STREAM(r, m, **k, _chunks=iter(LINES)))
    at = start(monkeypatch, "onboarding-brief.json")
    draft = next(iter(at.session_state["drafts"].values()))
    assert draft["status"] == "done" and [s.id for s in draft["sections"]] == ["W", "S1", "S2", "S3", "X"]
    keys = {b.key for b in at.button}
    assert {"rail-model-W", "rail-model-X"} <= keys
    assert "Drafted by none/none" in html_text(at)


def test_stop_keeps_arrived_sections_as_incomplete(monkeypatch):
    def stopped_after_two(r, m=None, **k):
        import streamlit as st
        for ev in REAL_STREAM(r, m, _chunks=iter(LINES[:2]), **k):
            if ev.kind == "section":
                yield ev
        st.session_state.drafts[st.session_state.stream_key]["status"] = "stopped"  # what Stop's callback does
        st.rerun()

    monkeypatch.setattr(llm, "stream_sections", stopped_after_two)
    at = start(monkeypatch, "onboarding-brief.json")
    assert {"rail-model-W", "rail-model-S1"} <= {b.key for b in at.button}
    assert "rail-model-S2" not in {b.key for b in at.button}
    text = html_text(at)
    assert "Incomplete draft: stopped after 2 sections" in text


def test_failed_stream_falls_back_to_scaffold_with_note(monkeypatch):
    monkeypatch.setattr(llm, "stream_sections", lambda r, m=None, **k: REAL_STREAM(r, m, **k, _chunks=iter(["no json"])))
    at = start(monkeypatch, "onboarding-brief.json")
    assert any("Model reply unusable (none/none)" in i.value and "no guide sections" in i.value for i in at.info)
    assert "rail-scaffold-warmup" in {b.key for b in at.button}


# ----------------------------------------------------------------------------- revise by asking
def ask(at, text):
    box = next(t for t in at.text_input if (t.key or "").startswith("askq-model-"))
    box.set_value(text)
    next(b for b in at.button if b.label == "Ask").click().run()
    assert not at.exception, at.exception


def fake_proposal(monkeypatch, question="Tell me about your role."):
    def propose(report, section, instruction, findings, model=None, **k):
        raw = {"id": section.id, "kind": section.kind, "title": section.title, "minutes": section.minutes,
               "targets": section.targets, "disconfirming_signal": section.disconfirming_signal,
               "questions": [question] + [{"text": q.text, "probes": q.probes} for q in section.questions[1:]]}
        sec = parse_guide([raw], section.origin).sections[0]
        sec.trace = section.trace
        return sec, "Split the two asks."

    monkeypatch.setattr(llm, "propose_section", propose)


def test_ask_shows_diff_and_before_after_then_accept(monkeypatch):
    at = start(monkeypatch)
    fake_proposal(monkeypatch)
    ask(at, "split the double-barrelled question")
    text = html_text(at)
    assert "You asked: “split the double-barrelled question”" in text and "<ins>" in text and "<del>" in text
    assert "gone" in text and "DOUBLE_BARRELLED" in text  # the verifier's before and after
    click(at, "acc-P1")
    d = at.session_state["store"][("model", "W")]
    assert (d.action, d.edit_source, d.instruction) == ("revise", "model", "split the double-barrelled question")
    assert at.session_state["proposals"][0].status == "accepted"
    assert at.session_state["active"] != "W"  # moved on to the next undecided section


def test_reject_proposal_leaves_section_undecided(monkeypatch):
    at = start(monkeypatch)
    fake_proposal(monkeypatch)
    ask(at, "split it")
    click(at, "rej-P1")
    assert ("model", "W") not in at.session_state["store"]
    assert at.session_state["proposals"][0].status == "rejected"
    assert "accept-model:W" in {b.key for b in at.button}  # the section's own decision is still open


def test_model_failure_on_ask_leaves_section_unchanged(monkeypatch):
    at = start(monkeypatch)

    def down(*a, **k):
        raise llm.ModelUnavailable("model returned no content (none/none): refused")

    monkeypatch.setattr(llm, "propose_section", down)
    ask(at, "split it")
    assert "No proposal: model returned no content (none/none): refused" in html_text(at)
    assert at.session_state["proposals"] == [] and ("model", "W") not in at.session_state["store"]


def test_no_model_means_manual_editing_only(monkeypatch):
    at = start(monkeypatch)
    at.toggle(key="use_ai").set_value(False).run()
    assert not [t for t in at.text_input if (t.key or "").startswith("askq-")]
    assert "revise-model:W" in {b.key for b in at.button}


# ----------------------------------------------------------------------------- inline findings, provenance
def test_findings_are_inline_with_severity_text_and_no_separate_list(monkeypatch):
    at = start(monkeypatch)
    text = html_text(at)
    assert "class='flag sev-medium' tabindex='0'" in text
    assert "<span class='rid'>DOUBLE_BARRELLED · medium</span>" in text
    assert "class='flag'" not in text  # the old findings list rows are gone


def test_provenance_marks_and_legend(monkeypatch):
    at = start(monkeypatch)
    text = html_text(at)
    assert "class='pv pv-M'" in text and "revised by the model at your instruction" in text
    fake_proposal(monkeypatch)
    ask(at, "split it")
    click(at, "acc-P1")
    click(at, "rail-model-W")
    assert "class='pv pv-A'" in html_text(at)


def test_export_records_instruction_and_events(monkeypatch):
    at = start(monkeypatch)
    fake_proposal(monkeypatch)
    ask(at, "split it")
    click(at, "acc-P1")
    from discussion_guide_architect import ui_state as us
    from discussion_guide_architect.io import report_from_export, to_export
    rep = report_from_export(json.loads(EXPORT.read_text()))
    exp = to_export(us.decided_report(rep, at.session_state["store"], at.session_state["proposals"]))
    assert exp["schema"] == "cpr.dga.export/2"
    assert exp["report"]["proposals"][0]["instruction"] == "split it"
    assert sorted(e["friction_type"] for e in exp["events"]) == ["acceptance", "edit"]


def test_effort_picker_reaches_the_stream(monkeypatch):
    seen = []

    def stream(r, m=None, **k):
        seen.append(k.get("effort"))
        yield from REAL_STREAM(r, m, _chunks=iter(LINES), **k)

    monkeypatch.setattr(llm, "stream_sections", stream)
    monkeypatch.delenv("CPR_LLM_EFFORT", raising=False)
    at = start(monkeypatch, "onboarding-brief.json")
    assert at.selectbox(key="effort").value == "medium"
    at.selectbox(key="effort").set_value("low").run()
    assert not at.exception, at.exception
    assert seen[0] == "medium" and seen[-1] == "low"
