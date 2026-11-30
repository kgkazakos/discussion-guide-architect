import json

import pytest

from discussion_guide_architect.engine import analyze, decide
from discussion_guide_architect.io import (
    load_input,
    render_fieldwork,
    render_text,
    report_from_export,
    to_export,
)
from discussion_guide_architect.models import EXPORT_SCHEMA

from helpers import brief, good_guide


def test_load_json_and_yaml(tmp_path):
    j = tmp_path / "b.json"
    j.write_text(json.dumps(brief()))
    y = tmp_path / "b.yaml"
    y.write_text("goal: g\nsession_minutes: 45\nassumptions:\n  - id: A1\n    statement: s\n")
    assert load_input(j)["session_minutes"] == 60
    assert load_input(y)["session_minutes"] == 45
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]")
    with pytest.raises(ValueError):
        load_input(bad)


def test_export_is_versioned_and_has_no_synthetic_block():
    e = to_export(analyze(brief()))
    assert e["schema"] == EXPORT_SCHEMA
    assert "_cpr_synthetic" not in e
    assert e["report"]["final"] is None and e["report"]["decisions"] == []
    json.dumps(e)  # serialisable


def test_export_round_trip_preserves_report():
    r = decide(analyze(brief(guide=good_guide())),
               [{"section_id": "S1", "origin": "human", "action": "revise", "edit": {"title": "New"}}])
    again = report_from_export(json.loads(json.dumps(to_export(r))))
    assert again.to_dict() == r.to_dict()


def test_report_from_export_rejects_other_files():
    with pytest.raises(ValueError):
        report_from_export(brief())


def test_text_leads_with_lead_guide_and_says_nothing_is_final():
    txt = render_text(analyze(brief(guide=good_guide())))
    assert txt.index("Your draft guide") < txt.index("Other guides")
    assert "Nothing is final" in txt
    assert "[yours · undecided]" in txt


def test_text_shows_findings_inline():
    g = good_guide()
    g[1]["questions"] = ["Would you use a wizard?"]
    assert "HYPOTHETICAL_FUTURE @ S1.q1" in render_text(analyze(brief(guide=g)))


def test_fieldwork_requires_decisions():
    with pytest.raises(ValueError):
        render_fieldwork(analyze(brief()))


def test_fieldwork_only_accepted_or_revised():
    r = decide(analyze(brief(guide=good_guide())), [
        {"section_id": "W", "origin": "human", "action": "accept"},
        {"section_id": "S1", "origin": "human", "action": "revise",
         "edit": {"questions": ["Tell me about the day you first set up the workspace."]}},
        {"section_id": "S2", "origin": "human", "action": "reject"},
    ])
    md = render_fieldwork(r)
    assert "## W" in md and "## S1" in md and "## S2" not in md and "## S3" not in md
    assert "Tell me about the day you first set up the workspace." in md
    assert "Walk me through the last time" not in md  # the replaced question
    assert "## Open checks" in md  # A2 uncovered in the final guide
