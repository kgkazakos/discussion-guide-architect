"""v0.2 UI state: proposals, diff, provenance and inline flags."""

import json

from discussion_guide_architect import ui_state as us
from discussion_guide_architect.engine import analyze, check_guide, parse_guide
from discussion_guide_architect.io import friction_events, report_from_export, to_export
from discussion_guide_architect.models import Finding

from helpers import brief, good_guide


def setup():
    r = analyze(brief())
    gc = check_guide(parse_guide(good_guide(), "model", model="m/1"), r.brief)
    r.checks.insert(0, gc)
    return r, gc


def proposed(gc, sid="S1", **fields):
    src = next(s for s in gc.guide.sections if s.id == sid)
    raw = dict(next(x for x in good_guide() if x["id"] == sid), **fields)
    return parse_guide([raw], src.origin).sections[0]


def test_record_with_model_provenance():
    r, gc = setup()
    s1 = gc.guide.sections[1]
    st = us.record({}, s1, "revise", {"title": "x"}, edit_source="model", instruction="shorter", model="m/1",
                   decided_at="t")
    d = st[("model", "S1")]
    assert (d.edit_source, d.instruction, d.model, d.decided_at) == ("model", "shorter", "m/1", "t")
    st = us.record(st, s1, "revise", {"title": "y"})
    assert st[("model", "S1")].edit_source == "researcher" and st[("model", "S1")].instruction == ""


def test_make_proposal_has_findings_before_and_after():
    r, gc = setup()
    bad = proposed(gc, questions=["Would you use a setup wizard?"])
    p = us.make_proposal(r, gc, {}, "section", [bad], "why", "make it worse", "m/1", [], now="t0")
    assert p.id == "P1" and p.status == "proposed" and p.findings_before == []
    # "Would you use..." is both hypothetical and a closed opener
    assert sorted(f.rule_id for f in p.findings_after) == ["CLOSED_OPENER", "HYPOTHETICAL_FUTURE"]
    assert [k for k, _ in us.findings_delta(p.findings_before, p.findings_after)] == ["new", "new"]


def test_proposal_is_checked_against_the_shown_revision():
    r, gc = setup()
    s1 = gc.guide.sections[1]
    st = us.record({}, s1, "revise", {"questions": ["Would you use a wizard?"]})
    fixed = proposed(gc, questions=["Tell me about the last setup."])
    p = us.make_proposal(r, gc, st, "section", [fixed], "", "fix it", "m/1", [])
    assert sorted((k, f.rule_id) for k, f in us.findings_delta(p.findings_before, p.findings_after)) == [
        ("gone", "CLOSED_OPENER"), ("gone", "HYPOTHETICAL_FUTURE")]


def test_accept_proposal_records_model_revisions_and_rejecting_leaves_undecided():
    r, gc = setup()
    p = us.make_proposal(r, gc, {}, "guide", [proposed(gc, "W", minutes=3), proposed(gc, "S1", minutes=22)],
                         "moved two minutes", "cut warm-up", "m/1", [], now="t0")
    st, log = us.accept_proposal({}, [p], p, gc, now="t1")
    assert log[0].status == "accepted" and log[0].decided_at == "t1"
    assert {k: (d.action, d.edit, d.edit_source, d.instruction) for k, d in st.items()} == {
        ("model", "W"): ("revise", {"minutes": 3}, "model", "cut warm-up"),
        ("model", "S1"): ("revise", {"minutes": 22}, "model", "cut warm-up")}
    p2 = us.make_proposal(r, gc, {}, "section", [proposed(gc, "S2", title="New")], "", "rename", "m/1", log)
    log2 = us.reject_proposal(log + [p2], p2, now="t2")
    assert log2[1].status == "rejected" and ("model", "S2") not in st
    assert us.pending(log2, "section", "model", "S2") is None
    assert us.pending([p2], "section", "model", "S2") is p2


def test_decided_report_carries_proposals_into_export_and_events():
    r, gc = setup()
    p = us.make_proposal(r, gc, {}, "section", [proposed(gc, title="Renamed")], "r", "rename", "m/1", [], now="t0")
    st, log = us.accept_proposal({}, [p], p, gc, now="t1")
    out = us.decided_report(r, st, log)
    again = report_from_export(json.loads(json.dumps(to_export(out))))
    assert again.proposals[0].status == "accepted" and again.decisions[0].edit_source == "model"
    kinds = sorted(e["friction_type"] for e in friction_events(again))
    assert kinds == ["acceptance", "edit"]  # the proposal accepted, the section edited via it


def test_word_and_section_diff():
    assert us.word_diff("Tell me about setup", "Tell me about the setup") == [
        ("same", "Tell me about "), ("ins", "the "), ("same", "setup")]
    r, gc = setup()
    a = gc.guide.sections[1]
    b = proposed(gc, title="New title", questions=[good_guide()[1]["questions"][0], "What happened next?"])
    rows = us.section_diff(a, b)
    kinds = [(row["kind"], row["label"]) for row in rows]
    assert ("changed", "Title") in kinds and ("added", "q2") in kinds and ("same", "q1") in kinds
    assert all(row["kind"] == "same" for row in us.section_diff(a, a))


def test_provenance_codes():
    r, gc = setup()
    s1 = gc.guide.sections[1]
    assert us.provenance({}, s1) == ("M", ["M"])
    st = us.record({}, s1, "revise", {"questions": [s1.questions[0].text, "New one?"]})
    assert us.provenance(st, s1) == ("R", ["M", "R"])
    st = us.record({}, s1, "revise", {"questions": ["Changed?"]}, edit_source="model", instruction="x", model="m")
    assert us.provenance(st, s1) == ("A", ["A"])
    sc = analyze(brief()).check_for("scaffold").guide.sections[0]
    assert us.provenance({}, sc)[0] == "S"
    assert set(us.PROVENANCE_LEGEND) == {"M", "S", "Y", "R", "A"}


def test_flag_segments_underline_the_phrase_or_the_whole_question():
    text = "So, don't you think setup is slow?"
    lead = Finding("LEADING", "high", "m", "S1.q1")
    segs = us.flag_segments(text, [lead])
    assert [(t, [f.rule_id for f in fs]) for t, fs in segs] == [
        ("So, ", []), ("don't you", ["LEADING"]), (" think setup is slow?", [])]
    leak = Finding("HYPOTHESIS_LEAK", "medium", "m", "S1.q1")
    segs = us.flag_segments(text, [lead, leak])
    assert "".join(t for t, _ in segs) == text
    assert [[f.rule_id for f in fs] for _, fs in segs] == [["HYPOTHESIS_LEAK"], ["LEADING", "HYPOTHESIS_LEAK"],
                                                          ["HYPOTHESIS_LEAK"]]
    assert us.flag_segments("plain", []) == [("plain", [])]
