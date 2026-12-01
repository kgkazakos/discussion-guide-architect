"""The /2 export: decision provenance, the proposals log and friction events."""

import json
from pathlib import Path

import pytest

from discussion_guide_architect.engine import analyze, check_guide, decide, parse_guide
from discussion_guide_architect.io import friction_events, load_input, report_from_export, to_export
from discussion_guide_architect.models import EXPORT_SCHEMA, Decision, Proposal

from helpers import brief, good_guide

V1 = Path(__file__).resolve().parent.parent / "examples" / "onboarding-brief.export.json"


def with_model_guide():
    r = analyze(brief(guide=good_guide(), study_id="onb-2026", researcher_id="kk"))
    g = parse_guide(good_guide(), "model", model="m/1")
    r.checks.insert(0, check_guide(g, r.brief))
    r.model = "m/1"
    return r


def proposal(status, sid="S1", origin="model"):
    s = parse_guide([dict(good_guide()[1], id=sid, questions=["Tell me about your last setup."])], origin).sections
    return Proposal(id="P1", scope="section", instruction="make this less leading", model="m/1", origin=origin,
                    sections=s, rationale="r", status=status, proposed_at="2026-12-01T10:00:00+00:00",
                    decided_at=None if status == "proposed" else "2026-12-01T10:01:00+00:00")


def test_schema_is_v2_and_v1_exports_still_read():
    r = report_from_export(load_input(V1))
    assert load_input(V1)["schema"] == "cpr.dga.export/1"
    out = to_export(r)
    assert out["schema"] == EXPORT_SCHEMA == "cpr.dga.export/2"
    assert out["events"] == [] and out["report"]["proposals"] == []


def test_decision_provenance_rules():
    assert Decision("S1", "model", "revise", edit={"title": "x"}).edit_source == "researcher"
    assert Decision("S1", "model", "accept", edit_source="model").edit_source is None
    with pytest.raises(ValueError):
        Decision("S1", "model", "revise", edit={"title": "x"}, edit_source="model")  # no instruction
    with pytest.raises(ValueError):
        Decision("S1", "model", "revise", edit={"title": "x"}, edit_source="someone")
    d = Decision("S1", "model", "revise", edit={"title": "x"}, edit_source="model", instruction="shorter", model="m/1")
    assert d.instruction == "shorter"


def test_friction_events_map_decisions_on_model_output_only():
    r = decide(with_model_guide(), [
        {"section_id": "W", "origin": "model", "action": "accept", "decided_at": "t1"},
        {"section_id": "S1", "origin": "model", "action": "reject", "decided_at": "t2"},
        {"section_id": "S2", "origin": "model", "action": "revise", "edit": {"title": "Mine"}, "decided_at": "t3"},
        {"section_id": "S3", "origin": "model", "action": "revise", "edit": {"title": "Theirs"},
         "edit_source": "model", "instruction": "shorter title", "model": "m/1", "decided_at": "t4"},
        {"section_id": "X", "origin": "human", "action": "accept"},      # not model output
        {"section_id": "S1", "origin": "scaffold", "action": "accept"},  # not model output
    ])
    ev = friction_events(r)
    assert [(e["friction_type"], e["tags"][1]) for e in ev] == [
        ("acceptance", "W"), ("rejection", "S1"), ("edit", "S2"), ("edit", "S3")]
    assert ev[2]["human_output"].startswith("Mine") and ev[2]["rationale"] == ""
    assert ev[3]["rationale"] == "shorter title" and "edited-via-model-proposal" in ev[3]["tags"]
    assert {e["study_id"] for e in ev} == {"onb-2026"} and {e["researcher_id"] for e in ev} == {"kk"}
    assert all(e["ai_tool"] == "discussion-guide-architect" and e["ai_model"] == "m/1" for e in ev)
    assert [e["timestamp"] for e in ev] == ["t1", "t2", "t3", "t4"]


def test_friction_events_for_proposals():
    r = with_model_guide()
    for status, want in (("proposed", []), ("accepted", ["acceptance"]), ("rejected", ["rejection"])):
        r.proposals = [proposal(status)]
        ev = friction_events(r)
        assert [e["friction_type"] for e in ev] == want
        if ev:
            assert ev[0]["rationale"] == "make this less leading" and "model-proposal" in ev[0]["tags"]
            assert "Tell me about your last setup." in ev[0]["ai_output"]


def test_study_and_researcher_defaults():
    r = decide(with_model_guide(), [{"section_id": "W", "origin": "model", "action": "accept"}])
    r.brief.study_id = r.brief.researcher_id = ""
    e = friction_events(r)[0]
    assert e["study_id"] == "understand-why-first-time-admins-abandon" and e["researcher_id"] == "researcher"


def test_round_trip_with_proposals_and_incomplete_guide():
    r = decide(with_model_guide(), [
        {"section_id": "S3", "origin": "model", "action": "revise", "edit": {"title": "Theirs"},
         "edit_source": "model", "instruction": "shorter title", "model": "m/1", "decided_at": "t4"}])
    r.proposals = [proposal("accepted")]
    r.checks[0].guide.incomplete, r.checks[0].guide.note = True, "stopped after 5 sections"
    again = report_from_export(json.loads(json.dumps(to_export(r))))
    assert again.to_dict() == r.to_dict()
    assert again.lead.guide.incomplete and again.proposals[0].status == "accepted"
