import pytest

from discussion_guide_architect.engine import (
    analyze,
    check_draft,
    check_guide,
    decide,
    is_double_barrelled,
    is_negation_only,
    parse_brief,
    parse_guide,
    scaffold,
    syntheticity,
    undecided,
)
from discussion_guide_architect.models import Decision, Finding

A1 = "First-time admins abandon setup when SSO configuration needs approval from IT"
A2 = "Admins compare our pricing page against two competitors before starting a trial"


def brief(**over):
    doc = {
        "goal": "Understand why first-time admins abandon setup",
        "session_minutes": 60,
        "assumptions": [
            {"id": "A1", "statement": A1, "stakes": "high"},
            {"id": "A2", "statement": A2, "stakes": "low"},
        ],
    }
    doc.update(over)
    return doc


def core(sid="S1", targets=("A1",), signal="Setup finished in one sitting with no IT ticket raised",
         questions=("Walk me through the last time you set up a new workspace.",), minutes=20, kind="core"):
    return {"id": sid, "title": sid, "kind": kind, "minutes": minutes, "targets": list(targets),
            "disconfirming_signal": signal, "questions": list(questions)}


def good_guide():
    return [
        {"id": "W", "kind": "warmup", "minutes": 5, "questions": ["Tell me about your role."]},
        core("S1", minutes=20),
        core("S2", minutes=10, targets=("A1",)),
        core("S3", targets=("A2",), minutes=20, signal="They started a trial from a referral without visiting any pricing page",
             questions=("Tell me about the last tool you bought for your team.",)),
        {"id": "X", "kind": "wrapup", "minutes": 5, "questions": ["What have we not covered?"]},
    ]


def rules(findings):
    return sorted({f.rule_id for f in findings})


def guide_check(sections, **over):
    b, _ = parse_brief(brief(**over))
    return check_guide(parse_guide(sections, "human"), b)


# --------------------------------------------------------------------------- readiness
def test_clean_brief_has_no_readiness_findings():
    assert analyze(brief()).readiness == []


def test_no_assumptions():
    assert "NO_ASSUMPTIONS" in rules(analyze(brief(assumptions=[])).readiness)


def test_missing_and_duplicate_ids():
    r = analyze(brief(assumptions=[{"statement": A1}, {"id": "A1", "statement": A2}]))
    assert rules(r.readiness) == ["DUPLICATE_ID", "MISSING_ID"]
    assert r.brief.assumptions[0].id == "A1"


def test_missing_session_length():
    r = analyze(brief(session_minutes=None))
    assert "MISSING_SESSION_LENGTH" in rules(r.readiness)


def test_vague_assumption_short_and_evaluative():
    r = analyze(brief(assumptions=[
        {"id": "A1", "statement": "Users like it"},
        {"id": "A2", "statement": "Admins want a simpler setup flow"},
        {"id": "A3", "statement": A1},
    ]))
    vague = [f.location for f in r.readiness if f.rule_id == "VAGUE_ASSUMPTION"]
    assert vague == ["A1", "A2"]


def test_syntheticity_recursive():
    human = {"text": "x"}
    synth = {"_cpr_synthetic": {"tool": "t", "human_grounding": "none", "ancestry": []}}
    partial = {"_cpr_synthetic": {"tool": "t", "human_grounding": "partial", "ancestry": [synth]}}
    assert syntheticity(human) == 0.0
    assert syntheticity(synth) == 1.0
    assert syntheticity(partial) == 1.0  # 0.5 * 1.0 + 0.5
    seeded_on_human = {"_cpr_synthetic": {"tool": "t", "human_grounding": "seeded", "ancestry": [human]}}
    assert syntheticity(seeded_on_human) == 0.25


def test_synthetic_share_above_threshold_fires():
    synth = {"_cpr_synthetic": {"tool": "t", "ancestry": []}}
    ev = [{"id": "E1", "text": "a", **synth}, {"id": "E2", "text": "b"}]
    r = analyze(brief(prior_evidence=ev))
    assert r.synthetic_share == 0.5
    assert "SYNTHETIC_SHARE" in rules(r.readiness)


def test_synthetic_share_below_threshold_quiet():
    ev = [{"id": f"E{i}", "text": "a"} for i in range(4)]
    ev[0]["_cpr_synthetic"] = {"tool": "t", "human_grounding": "seeded", "ancestry": [{"text": "h"}]}
    r = analyze(brief(prior_evidence=ev))
    assert r.synthetic_share == pytest.approx(0.0625)
    assert "SYNTHETIC_SHARE" not in rules(r.readiness)


# --------------------------------------------------------------------------- verifier
def test_good_guide_is_clean():
    assert guide_check(good_guide()).findings == []


def test_coverage_matrix():
    gc = guide_check(good_guide())
    assert gc.coverage == {"A1": ["S1", "S2"], "A2": ["S3"]}
    assert gc.total_minutes == 60


def test_unjustified_section():
    g = good_guide() + []
    g.insert(1, core("S9", targets=(), minutes=0))
    assert "UNJUSTIFIED_SECTION" in rules(guide_check(g).findings)


def test_unanchored_target():
    g = good_guide()
    g[1]["targets"] = ["A1", "A7"]
    f = [x for x in guide_check(g).findings if x.rule_id == "UNANCHORED_TARGET"]
    assert len(f) == 1 and "A7" in f[0].message


def test_no_disconfirming_signal():
    g = good_guide()
    g[1]["disconfirming_signal"] = ""
    assert "NO_DISCONFIRMING_SIGNAL" in rules(guide_check(g).findings)


def test_negation_only_signal():
    assert is_negation_only("First-time admins do not abandon setup when SSO configuration needs IT approval", A1)
    assert not is_negation_only("Setup finished in one sitting with no IT ticket raised", A1)
    g = good_guide()
    g[1]["disconfirming_signal"] = "Admins don't abandon setup when SSO configuration needs approval from IT"
    assert "NEGATION_ONLY_SIGNAL" in rules(guide_check(g).findings)


def test_empty_section():
    g = good_guide()
    g[2]["questions"] = []
    assert "EMPTY_SECTION" in rules(guide_check(g).findings)


def test_uncovered_and_thin_high_stakes():
    g = [s for s in good_guide() if s["id"] not in ("S2", "S3")]
    g[1]["minutes"] = 50
    assert rules(guide_check(g).findings) == ["THIN_HIGH_STAKES", "UNCOVERED_ASSUMPTION"]


def test_time_budget():
    g = good_guide()
    g[1]["minutes"] = 40  # 80 against 60
    assert "TIME_BUDGET" in rules(guide_check(g).findings)
    g[1]["minutes"] = 24  # 64 against 60, within 10%
    assert "TIME_BUDGET" not in rules(guide_check(g).findings)


def test_time_budget_skipped_without_session_length():
    g = good_guide()
    g[1]["minutes"] = 90
    assert "TIME_BUDGET" not in rules(guide_check(g, session_minutes=None).findings)


def test_sequence():
    g = good_guide()
    g[0], g[1] = g[1], g[0]
    g[-1], g[-2] = g[-2], g[-1]
    assert [f.rule_id for f in guide_check(g).findings] == ["SEQUENCE", "SEQUENCE"]


def test_duplicate_section_id():
    g = good_guide()
    g[2]["id"] = "S1"
    assert "DUPLICATE_ID" in rules(guide_check(g).findings)


def test_placeholder():
    g = good_guide()
    g[1]["questions"] = ["Walk me through the last time you [situation]."]
    assert "PLACEHOLDER" in rules(guide_check(g).findings)


# --------------------------------------------------------------------------- lint
def lint(questions, sid="S1", kind="core"):
    g = good_guide()
    g[1]["questions"] = questions
    g[1]["kind"] = kind
    return [f for f in guide_check(g).findings if f.location and f.location.startswith(f"{sid}.")]


@pytest.mark.parametrize("q", [
    "Don't you think setup takes too long?",
    "How frustrating was the SSO step?",
    "What do you love about the dashboard?",
    "Do you agree that pricing is clear?",
])
def test_leading_fires(q):
    assert "LEADING" in rules(lint([q]))


def test_leading_quiet_on_neutral():
    assert "LEADING" not in rules(lint(["Walk me through how setup went."]))


def test_double_barrelled_needs_two_asks():
    assert is_double_barrelled("What did you try and what happened?")
    assert is_double_barrelled("How did you set it up, and who helped?")
    assert is_double_barrelled("Did you pay for it or use the free tier?")
    assert not is_double_barrelled("Tell me about your tools and processes.")
    assert not is_double_barrelled("Walk me through the pros and cons.")


def test_double_barrelled_severity_medium():
    f = [x for x in lint(["What did you try and what happened?"]) if x.rule_id == "DOUBLE_BARRELLED"]
    assert f and f[0].severity == "medium"


def test_closed_opener_first_core_question_only():
    f = lint(["Did you finish setup?", "Did anyone help?"])
    closed = [x for x in f if x.rule_id == "CLOSED_OPENER"]
    assert [x.location for x in closed] == ["S1.q1"] and closed[0].severity == "low"


def test_closed_opener_exempts_probes_and_non_core():
    q = [{"text": "Walk me through setup.", "probes": ["Did you finish?"]}]
    assert "CLOSED_OPENER" not in rules(lint(q))
    g = good_guide()
    g[0]["questions"] = ["Do you manage a team?"]
    assert "CLOSED_OPENER" not in rules(guide_check(g).findings)


@pytest.mark.parametrize("q", [
    "Would you use a guided setup?",
    "If we built an SSO wizard, how would that change things?",
    "How likely are you to recommend it?",
])
def test_hypothetical_future(q):
    assert "HYPOTHETICAL_FUTURE" in rules(lint([q]))


def test_hypothetical_quiet_on_past_behaviour():
    assert "HYPOTHETICAL_FUTURE" not in rules(lint(["What did you do the last time setup stalled?"]))


def test_hypothesis_leak():
    f = lint(["Did first-time admins abandon setup because SSO configuration needed IT approval?"])
    assert "HYPOTHESIS_LEAK" in rules(f)
    assert "HYPOTHESIS_LEAK" not in rules(lint(["Walk me through the last time you set up a workspace."]))


def test_probes_are_linted():
    f = lint([{"text": "Walk me through setup.", "probes": ["Wouldn't it be easier with a wizard?"]}])
    assert [x.location for x in f if x.rule_id == "LEADING"] == ["S1.q1.p1"]


# --------------------------------------------------------------------------- scaffold
def test_scaffold_deterministic_and_ordered_by_stakes():
    b, _ = parse_brief(brief())
    g1, g2 = scaffold(b), scaffold(b)
    assert g1 == g2
    assert [s.id for s in g1.sections] == ["warmup", "S1", "S2", "S3", "wrapup"]
    assert [s.targets for s in g1.sections[1:4]] == [["A1"], ["A1"], ["A2"]]  # high first, twice
    assert all(s.origin == "scaffold" for s in g1.sections)


def test_scaffold_minutes_sum_and_weights():
    b, _ = parse_brief(brief())
    secs = scaffold(b).sections
    assert sum(s.minutes for s in secs) == 60
    assert secs[1].minutes + secs[2].minutes == 3 * secs[3].minutes  # 3:1 weights


def test_scaffold_passes_coverage_time_and_lint():
    r = analyze(brief())
    sc = r.check_for("scaffold")
    assert rules(sc.findings) == ["PLACEHOLDER"]  # only the fill-in reminders


def test_scaffold_assumes_sixty_minutes():
    r = analyze(brief(session_minutes=None))
    assert r.check_for("scaffold").total_minutes == 60


# --------------------------------------------------------------------------- entry points
def test_analyze_order_draft_then_scaffold():
    r = analyze(brief(guide=good_guide()))
    assert [c.guide.origin for c in r.checks] == ["human", "scaffold"]
    assert r.lead.guide.origin == "human"


def test_check_draft_requires_guide():
    with pytest.raises(ValueError):
        check_draft(brief())
    assert [c.guide.origin for c in check_draft(brief(guide=good_guide())).checks] == ["human"]


def test_parse_guide_drops_unknown_fields():
    g = parse_guide({"sections": [dict(core(), score=9, confidence=0.8)], "verdict": "true"}, "model")
    assert g.dropped == ["verdict", "S1.confidence", "S1.score"]


def test_deterministic():
    doc = brief(guide=good_guide())
    assert analyze(doc).to_dict() == analyze(doc).to_dict()


def test_invalid_severity_rejected():
    with pytest.raises(ValueError):
        Finding(rule_id="X", severity="critical", message="m")


# --------------------------------------------------------------------------- decisions
def test_nothing_final_until_decided():
    r = analyze(brief())
    assert r.final is None and r.decisions == []
    assert len(undecided(r)) == 5


def test_decide_accept_revise_reject():
    r = analyze(brief(guide=good_guide()))
    r2 = decide(r, [
        {"section_id": "W", "origin": "human", "action": "accept"},
        {"section_id": "S1", "origin": "human", "action": "revise",
         "edit": {"questions": ["Would you use a setup wizard?"]}},
        {"section_id": "S2", "origin": "human", "action": "reject"},
        {"section_id": "S1", "origin": "scaffold", "action": "accept"},
    ])
    assert r.final is None  # original untouched
    ids = [s.id for s in r2.final.guide.sections]
    assert ids == ["W", "yours-S1", "scaffold-S1"]  # rejected out, collision renamed
    origins = [s.origin for s in r2.final.guide.sections]
    assert origins == ["human", "human", "scaffold"]
    # revised questions are linted again
    assert "HYPOTHETICAL_FUTURE" in rules(r2.final.findings)
    # A2 lost its only section in the final guide
    assert "UNCOVERED_ASSUMPTION" in rules(r2.final.findings)


def test_later_decision_replaces_earlier():
    r = decide(analyze(brief()), [{"section_id": "S1", "origin": "scaffold", "action": "accept"}])
    r = decide(r, [{"section_id": "S1", "origin": "scaffold", "action": "reject"}])
    assert [(d.section_id, d.action) for d in r.decisions] == [("S1", "reject")]
    assert r.final.guide.sections == []


def test_decision_validation():
    r = analyze(brief())
    with pytest.raises(ValueError):
        decide(r, [{"section_id": "S9", "origin": "scaffold", "action": "accept"}])
    with pytest.raises(ValueError):
        decide(r, [{"section_id": "S1", "origin": "model", "action": "accept"}])
    with pytest.raises(ValueError):
        Decision("S1", "scaffold", "revise")
    with pytest.raises(ValueError):
        Decision("S1", "scaffold", "accept", edit={"title": "x"})
    with pytest.raises(ValueError):
        Decision("S1", "scaffold", "revise", edit={"trace": "x"})
