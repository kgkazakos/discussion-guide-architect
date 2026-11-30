"""The examples together exercise every rule, and each shows what the README says it shows."""

from pathlib import Path

import pytest

from discussion_guide_architect.engine import analyze, check_draft
from discussion_guide_architect.io import load_input, report_from_export
from discussion_guide_architect.models import RULES

EX = Path(__file__).resolve().parent.parent / "examples"


def fired(report):
    return {f.rule_id for f in report.readiness} | {f.rule_id for c in report.checks for f in c.findings}


def test_examples_cover_every_rule():
    seen = set()
    for p in EX.glob("*.json"):
        if not p.name.endswith(".export.json"):
            seen |= fired(analyze(load_input(p)))
    assert seen == set(RULES)


def test_onboarding_brief_is_clean_apart_from_scaffold_placeholders():
    assert fired(analyze(load_input(EX / "onboarding-brief.json"))) == {"PLACEHOLDER"}


def test_confirming_draft_fires_every_guide_and_question_rule():
    guide_rules = set(list(RULES)[6:])  # everything after the readiness rules
    assert guide_rules <= fired(check_draft(load_input(EX / "confirming-draft.json")))


@pytest.mark.parametrize("name,rule", [
    ("thin-brief.json", "VAGUE_ASSUMPTION"),
    ("thin-brief.json", "MISSING_SESSION_LENGTH"),
    ("topic-brief.json", "NO_ASSUMPTIONS"),
    ("synthetic-evidence.json", "SYNTHETIC_SHARE"),
])
def test_readiness_examples(name, rule):
    assert rule in {f.rule_id for f in analyze(load_input(EX / name)).readiness}


def test_sample_export_reopens_with_model_guide():
    r = report_from_export(load_input(EX / "onboarding-brief.export.json"))
    assert r.lead.guide.origin == "model" and r.model == "anthropic/claude-opus-5-5"
    assert all(r.lead.coverage[a.id] for a in r.brief.assumptions)
