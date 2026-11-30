from pathlib import Path

from discussion_guide_architect import ui_state as us
from discussion_guide_architect.engine import analyze, decide
from discussion_guide_architect.io import load_input, render_fieldwork, report_from_export, to_export

from helpers import brief, good_guide

EXPORT = Path(__file__).resolve().parent.parent / "examples" / "onboarding-brief.export.json"


def setup():
    r = analyze(brief(guide=good_guide()))
    return r, r.check_for("human").guide, r.check_for("scaffold").guide


def sec(guide, sid):
    return next(s for s in guide.sections if s.id == sid)


def test_record_accept_revise_reject_and_status():
    r, g, _ = setup()
    st = us.record({}, sec(g, "W"), "accept")
    st = us.record(st, sec(g, "S1"), "revise", {"title": "New"})
    st = us.record(st, sec(g, "S2"), "reject")
    assert [us.status(st, sec(g, i)) for i in ("W", "S1", "S2", "S3")] == ["accept", "revise", "reject", "undecided"]
    assert st[("human", "S1")].edit == {"title": "New"}


def test_revise_without_change_is_accept():
    r, g, _ = setup()
    st = us.record({}, sec(g, "S1"), "revise", {})
    assert st[("human", "S1")].action == "accept" and st[("human", "S1")].edit is None


def test_record_does_not_mutate_and_clear():
    r, g, _ = setup()
    a = us.record({}, sec(g, "W"), "accept")
    b = us.record(a, sec(g, "S1"), "reject")
    assert len(a) == 1 and len(b) == 2
    assert us.clear(b, sec(g, "S1")) == a


def test_progress():
    r, g, sc = setup()
    st = us.record(us.record({}, sec(g, "W"), "accept"), sec(sc, "S1"), "accept")
    assert us.progress(st, g) == (1, 5)
    assert us.progress(st, sc) == (1, len(sc.sections))


def test_next_undecided_wraps_and_ends():
    r, g, _ = setup()
    st = us.record({}, sec(g, "S2"), "accept")
    assert us.next_undecided(g, st, "S1") == "S3"  # skips decided S2
    assert us.next_undecided(g, st, "X") == "W"    # wraps round
    assert us.next_undecided(g, st, None) == "W"
    for s in g.sections:
        st = us.record(st, s, "accept")
    assert us.next_undecided(g, st, "S1") is None


def test_rail_filter_keeps_active():
    r, g, _ = setup()
    st = us.record(us.record({}, sec(g, "W"), "accept"), sec(g, "S1"), "reject")
    assert us.rail_ids(g, st) == ["W", "S1", "S2", "S3", "X"]
    assert us.rail_ids(g, st, undecided_only=True) == ["S2", "S3", "X"]
    assert us.rail_ids(g, st, undecided_only=True, keep="S1") == ["S1", "S2", "S3", "X"]


def test_decided_report_matches_engine_and_follows_guide_order():
    r, g, sc = setup()
    st = us.record({}, sec(g, "S3"), "accept")       # clicked first
    st = us.record(st, sec(g, "W"), "accept")
    st = us.record(st, sec(sc, "S1"), "accept")      # mixed source
    st = us.record(st, sec(g, "S1"), "revise", {"questions": ["Tell me about the last setup."]})
    out = us.decided_report(r, st)
    want = decide(r, [st[("human", "W")], st[("human", "S1")], st[("human", "S3")], st[("scaffold", "S1")]])
    assert out.to_dict() == want.to_dict()
    assert [s.id for s in out.final.guide.sections] == ["W", "yours-S1", "S3", "scaffold-S1"]


def test_decided_report_empty_store_is_undecided():
    r, _, _ = setup()
    out = us.decided_report(r, {})
    assert out.final is None and out.decisions == []


def test_store_round_trips_through_export():
    r, g, _ = setup()
    st = us.record(us.record({}, sec(g, "W"), "accept"), sec(g, "S2"), "reject")
    again = report_from_export(to_export(us.decided_report(r, st)))
    assert us.store_from_report(again) == st


def test_sample_export_fieldwork_after_accepting_all():
    r = report_from_export(load_input(EXPORT))
    g = r.lead.guide
    st = {}
    for s in g.sections:
        st = us.record(st, s, "accept")
    md = render_fieldwork(us.decided_report(r, st))
    assert md.count("\n## ") >= len(g.sections)


def test_questions_text_round_trip_and_edit_from_form():
    r, g, _ = setup()
    s = sec(g, "S1")
    s.questions[0].probes = ["What happened next?"]
    text = us.questions_to_text(s)
    assert text.splitlines()[1] == "- What happened next?"
    assert us.edit_from_form(s, text, s.disconfirming_signal) == {}
    edit = us.edit_from_form(s, text + "\nWhat did you do instead?", "Setup finished without IT")
    assert edit["questions"][-1] == {"text": "What did you do instead?", "probes": []}
    assert edit["disconfirming_signal"] == "Setup finished without IT"


def test_guide_level_findings():
    g = good_guide()
    g[1]["minutes"] = 40  # TIME_BUDGET, located on the guide
    g[1]["questions"] = ["Would you use a wizard?"]  # located on S1.q1
    gc = analyze(brief(guide=g)).check_for("human")
    assert [f.rule_id for f in us.guide_level_findings(gc)] == ["TIME_BUDGET"]
