"""Streaming drafts and model proposals, with the model mocked."""

import json

import pytest

from discussion_guide_architect import llm
from discussion_guide_architect.engine import analyze, check_guide, parse_guide
from discussion_guide_architect.models import Section

from helpers import brief, good_guide

LINES = [json.dumps(s) for s in good_guide()]


def events(chunks):
    return list(llm.stream_sections(analyze(brief()), model="m/1", _chunks=iter(chunks)))


def test_sections_arrive_in_order_even_when_lines_split_across_chunks():
    text = "\n".join(LINES)
    chunks = [text[i:i + 37] for i in range(0, len(text), 37)]  # cuts lines mid-way
    ev = events(chunks)
    assert [e.section.id for e in ev if e.kind == "section"] == ["W", "S1", "S2", "S3", "X"]
    assert ev[-1].kind == "done"
    assert all(e.section.origin == "model" for e in ev if e.kind == "section")


def test_progress_names_the_section_being_written():
    ev = events([LINES[0] + "\n", '{"id": "S1", "kind": "core", "title": "Ha'])
    assert any(e.kind == "progress" and e.section_id == "S1" for e in ev)


def test_fences_and_prose_lines_are_ignored():
    ev = events(["```json\n", LINES[0] + "\n", "Here is the next one:\n", LINES[1] + "\n```"])
    assert [e.section.id for e in ev if e.kind == "section"] == ["W", "S1"]


def test_single_json_reply_is_accepted_as_a_fallback():
    ev = events([json.dumps({"sections": good_guide()})])
    assert [e.section.id for e in ev if e.kind == "section"] == ["W", "S1", "S2", "S3", "X"]


def test_refusal_and_empty_reply_fail_with_reason():
    def refused():
        raise llm.ModelRefused("refused (content_filter)")
        yield  # pragma: no cover

    ev = list(llm.stream_sections(analyze(brief()), model="m/1", _chunks=refused()))
    assert ev[-1].kind == "failed" and "refused" in ev[-1].reason
    assert events(["no json at all"])[-1].kind == "failed"


def test_broken_stream_keeps_sections_that_arrived():
    def broken():
        yield LINES[0] + "\n" + LINES[1] + "\n"
        raise ConnectionError("dropped")

    ev = list(llm.stream_sections(analyze(brief()), model="m/1", _chunks=broken()))
    assert [e.section.id for e in ev if e.kind == "section"] == ["W", "S1"]
    assert ev[-1].kind == "failed" and ev[-1].reason == "model call failed (m/1): ConnectionError: dropped"


def test_guide_from_stream_verifies_and_marks_incomplete():
    secs = [e.section for e in events([line + "\n" for line in LINES[:2]]) if e.kind == "section"]
    r = llm.guide_from_stream(analyze(brief()), secs, "m/1", [], incomplete=True, note="stopped after 2 sections")
    assert r.lead.guide.origin == "model" and r.lead.guide.incomplete and r.model == "m/1"
    assert "UNCOVERED_ASSUMPTION" in {f.rule_id for f in r.lead.findings}  # verified like any guide
    empty = llm.guide_from_stream(analyze(brief()), [], "m/1", [], note="stopped before any section arrived")
    assert empty.lead.guide.origin == "scaffold" and "stopped before any section" in empty.model_note


def test_stream_prompt_asks_for_rationale_not_deliberation():
    p = llm.build_stream_prompt(analyze(brief()))
    assert "one JSON object per line" in p and "design rationale" in p
    assert "deliberat" not in p.lower()


# ----------------------------------------------------------------------------- proposals
def model_gc():
    r = analyze(brief())
    return r, check_guide(parse_guide(good_guide(), "model", model="m/1"), r.brief)


def test_propose_section_keeps_identity_and_returns_rationale(monkeypatch):
    r, gc = model_gc()
    s1 = gc.guide.sections[1]
    reply = {"section": dict(good_guide()[1], id="ZZ", kind="warmup", questions=["Tell me about the last setup."],
                             score=9), "rationale": "Removed the leading phrase."}
    seen = {}
    monkeypatch.setattr(llm, "_call_model", lambda p, m, **k: seen.update(p=p) or json.dumps(reply))
    sec, why = llm.propose_section(r, s1, "make this less leading", gc.section_findings("S1"), model="m/1")
    assert (sec.id, sec.kind, sec.origin) == ("S1", "core", "model")
    assert sec.questions[0].text == "Tell me about the last setup." and why == "Removed the leading phrase."
    assert "make this less leading" in seen["p"] and "Do not say whether any assumption is true" in seen["p"]
    assert "deliberat" not in seen["p"].lower()


def test_propose_guide_returns_changed_existing_sections_only(monkeypatch):
    r, gc = model_gc()
    reply = {"sections": [dict(good_guide()[0], minutes=3), dict(good_guide()[1], id="NEW")], "rationale": "Cut W."}
    monkeypatch.setattr(llm, "_call_model", lambda p, m, **k: json.dumps(reply))
    secs, why = llm.propose_guide(r, gc, "cut the warm-up to 3 minutes", model="m/1")
    assert [s.id for s in secs] == ["W"] and secs[0].minutes == 3 and why == "Cut W."


@pytest.mark.parametrize("reply,exc", [("not json", None), ('{"section": 3}', None), (None, RuntimeError("down")),
                                       (None, llm.ModelRefused("refused"))])
def test_proposal_failures_raise_model_unavailable(monkeypatch, reply, exc):
    r, gc = model_gc()

    def call(p, m, **k):
        if exc:
            raise exc
        return reply

    monkeypatch.setattr(llm, "_call_model", call)
    with pytest.raises(llm.ModelUnavailable):
        llm.propose_section(r, gc.guide.sections[1], "x", [], model="m/1")
    with pytest.raises(llm.ModelUnavailable):
        llm.propose_guide(r, gc, "x", model="m/1")


def test_proposal_never_mutates_the_current_section(monkeypatch):
    r, gc = model_gc()
    before = gc.to_dict()
    monkeypatch.setattr(llm, "_call_model", lambda p, m, **k: json.dumps({"section": good_guide()[2], "rationale": ""}))
    llm.propose_section(r, gc.guide.sections[1], "x", [], model="m/1")
    assert gc.to_dict() == before
    assert isinstance(gc.guide.sections[1], Section)
