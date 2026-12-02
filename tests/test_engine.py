import pytest

from discussion_guide_architect.engine import (
    analyze,
    edit_between,
    rule_span,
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

from helpers import A1, A2, brief, core, good_guide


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


@pytest.mark.parametrize("q", ["Walk me through how setup went.", "How much time went into each?"])
def test_leading_quiet_on_neutral(q):
    assert "LEADING" not in rules(lint([q]))


def test_leading_how_much_love():
    assert "LEADING" in rules(lint(["How much do you love the new setup?"]))


@pytest.mark.parametrize("q", [
    "What did you try and what happened?",
    "How did you set it up, and who helped?",
    "Did you pay for it, and did your team use it?",
    "Tell me a bit about your role and what a typical week looks like for you.",
    "What did you change, and tell me why.",
    "Who set it up and they paid for it?",
])
def test_double_barrelled_fires_on_two_asks(q):
    assert is_double_barrelled(q)


@pytest.mark.parametrize("q", [
    "Tell me about your tools and processes.",
    "Walk me through the pros and cons.",
    # from a real model run: compound verbs, embedded phrases, relative clauses, answer modes
    "What did you need to find out or get before doing that step?",
    "When did you start and stop with each one?",
    "What did you do when you reached the step about who can see and edit what?",
    "Is there anything about setting up the workspace that we haven't talked about and that you think matters?",
    "Can you show me, or describe, what that looked like on screen?",
])
def test_double_barrelled_quiet_on_one_ask(q):
    assert not is_double_barrelled(q)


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


@pytest.mark.parametrize("q,fires", [
    ("Did single sign-on slow you down?", True),
    ("Is setup hard?", True),
    ("Can you walk me through the last setup?", False),
    ("Could you tell me about the last tool you set up?", False),
    ("Tell me about the last tool you set up.", False),
])
def test_closed_opener_forms(q, fires):
    assert ("CLOSED_OPENER" in rules(lint([q]))) is fires


def test_edit_between_only_changed_fields():
    g = parse_guide(good_guide(), "human")
    a = g.sections[1]
    b = parse_guide([dict(good_guide()[1], minutes=12, questions=["Tell me about setup."])], "human").sections[0]
    assert edit_between(a, a) == {}
    assert edit_between(a, b) == {"minutes": 12, "questions": [{"text": "Tell me about setup.", "probes": []}]}


@pytest.mark.parametrize("rule,text,phrase", [
    ("LEADING", "So, don't you think setup is slow?", "don't you"),
    ("HYPOTHETICAL_FUTURE", "And would you use a wizard?", "would you use"),
    ("DOUBLE_BARRELLED", "What did you try and what happened?", "and"),
])
def test_rule_span_finds_the_phrase(rule, text, phrase):
    s, e = rule_span(rule, text)
    assert text[s:e].lower() == phrase


def test_rule_span_none_for_whole_question_rules():
    assert rule_span("HYPOTHESIS_LEAK", "anything") is None
    assert rule_span("LEADING", "Walk me through setup.") is None


# Round 2 (2026-12-03) real-model findings: the misfires must stop, the correct ones must stay.
SETUP_THEN_SHOW = [
    "Could you share your screen and show me where you left things?",
    "Could you open the setup checklist and show me how it looks now?",
    "Could you share your screen and walk me through what is in the workspace right now?",
    "Could you share your screen and walk me through the workspace as it is right now?",
    "Could you open the workspace and show me what's in it right now?",
    "If you're comfortable sharing your screen, could you open the workspace and show me what you see when you first land in it?",
    "Could you share your screen and show me the workspace as it is right now?",
]


@pytest.mark.parametrize("q", SETUP_THEN_SHOW)
def test_setup_step_then_show_me_is_one_request(q):
    assert not is_double_barrelled(q)


@pytest.mark.parametrize("q", SETUP_THEN_SHOW[2:5] + SETUP_THEN_SHOW[6:])
def test_polite_request_that_asks_for_a_walk_through_is_not_a_closed_opener(q):
    assert "CLOSED_OPENER" not in rules(lint([q]))


def test_past_conditional_is_not_a_prediction():
    assert "HYPOTHETICAL_FUTURE" not in rules(lint(["What did you do while you were waiting, if you were waiting?"]))


@pytest.mark.parametrize("q", [
    "If you were to switch tools, what would you look for?",
    "If you were able to skip setup, what would you do first?",
])
def test_hypothetical_were_to_still_fires(q):
    assert "HYPOTHETICAL_FUTURE" in rules(lint([q]))


@pytest.mark.parametrize("q", [
    "Tell me about your role and what a typical week looks like for you.",
    "Tell me a bit about your role and what a normal week looks like for you.",
])
def test_role_and_week_warm_up_still_fires(q):
    # Debatable in round 2 (fired in all 9 Opus guides). Kept as double-barrelled: two topics.
    assert is_double_barrelled(q)


@pytest.mark.parametrize("q", [
    "Which steps did you leave, and what was going on at that point?",
    "Which ones did you leave, and what was going on at that point?",
    "Where were you, and how much time did you have?",
    "Could you show me the setup list in your workspace and tell me what you did with it when you first saw it?",
    "Tell me about your role and what did you change last week?",
    "Could you share your screen, and did anyone help you set it up?",
])
def test_two_real_asks_still_fire(q):
    assert is_double_barrelled(q)


def test_could_you_do_something_without_a_walk_through_is_still_closed():
    assert "CLOSED_OPENER" in rules(lint(["Could you finish setup on your own?"]))


def test_double_barrelled_in_warm_up_is_low_with_a_note():
    q = "Tell me about your role and what a typical week looks like for you."
    f = [x for x in lint([q], kind="warmup") if x.rule_id == "DOUBLE_BARRELLED"]
    assert len(f) == 1 and f[0].severity == "low"
    assert "common warm-up opener and low cost to leave" in f[0].message


def test_double_barrelled_in_core_stays_medium():
    q = "Tell me about your role and what a typical week looks like for you."
    f = [x for x in lint([q]) if x.rule_id == "DOUBLE_BARRELLED"]
    assert f and f[0].severity == "medium"
