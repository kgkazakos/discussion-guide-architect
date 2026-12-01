import json
from pathlib import Path

from click.testing import CliRunner

from discussion_guide_architect.cli import main
from discussion_guide_architect.models import AI_PARADIGM, EXPORT_SCHEMA

from helpers import brief, good_guide

EXAMPLE = str(Path(__file__).resolve().parent.parent / "examples" / "onboarding-brief.json")


def invoke(*args, input=None):
    return CliRunner().invoke(main, list(args), input=input, catch_exceptions=False)


def test_paradigm_command():
    r = invoke("paradigm")
    assert r.exit_code == 0 and AI_PARADIGM in r.output


def test_version():
    from discussion_guide_architect import __version__

    assert __version__ in invoke("--version").output


def test_run_no_llm_text():
    r = invoke("run", EXAMPLE, "--no-llm")
    assert r.exit_code == 0
    assert "Scaffold guide" in r.output and "Nothing is final" in r.output


def test_run_no_llm_json_is_valid_and_versioned():
    r = invoke("run", EXAMPLE, "--no-llm", "--format", "json")
    payload = json.loads(r.output)
    assert payload["schema"] == EXPORT_SCHEMA
    assert payload["report"]["model"] is None
    assert "_cpr_synthetic" not in payload


def test_export_to_file(tmp_path):
    out = tmp_path / "out.json"
    assert invoke("export", EXAMPLE, "--no-llm", "-o", str(out)).exit_code == 0
    assert json.loads(out.read_text())["schema"] == EXPORT_SCHEMA


def test_check_needs_draft(tmp_path):
    r = CliRunner().invoke(main, ["check", EXAMPLE])
    assert r.exit_code != 0 and "no 'guide'" in r.output


def test_check_draft(tmp_path):
    p = tmp_path / "b.json"
    g = good_guide()
    g[1]["questions"] = ["Would you use a wizard?"]
    p.write_text(json.dumps(brief(guide=g)))
    r = invoke("check", str(p))
    assert "Your draft guide" in r.output and "HYPOTHETICAL_FUTURE" in r.output
    assert "Scaffold guide" not in r.output


def test_scaffold_writes_checkable_draft(tmp_path):
    out = tmp_path / "draft.json"
    invoke("scaffold", EXAMPLE, "-o", str(out))
    doc = json.loads(out.read_text())
    assert doc["guide"][0]["id"] == "warmup" and doc["assumptions"]
    r = invoke("check", str(out), "--format", "json")
    check = json.loads(r.output)["report"]["checks"][0]
    assert check["guide"]["origin"] == "human"
    assert {f["rule_id"] for f in check["findings"]} == {"PLACEHOLDER"}


def test_decide_with_file_then_fieldwork(tmp_path):
    exp, dec, md = tmp_path / "e.json", tmp_path / "d.json", tmp_path / "g.md"
    invoke("export", EXAMPLE, "--no-llm", "-o", str(exp))
    dec.write_text(json.dumps([
        {"section_id": "warmup", "origin": "scaffold", "action": "accept"},
        {"section_id": "S1", "origin": "scaffold", "action": "revise",
         "edit": {"questions": ["Walk me through the day you turned on single sign-on."]}},
        {"section_id": "S2", "origin": "scaffold", "action": "reject"},
    ]))
    invoke("decide", str(exp), "--decisions", str(dec))
    r = json.loads(exp.read_text())["report"]
    assert [(d["section_id"], d["origin"], d["action"]) for d in r["decisions"]] == [
        ("warmup", "scaffold", "accept"), ("S1", "scaffold", "revise"), ("S2", "scaffold", "reject")]
    assert r["decisions"][1]["edit"]["questions"][0].startswith("Walk me through the day")
    invoke("fieldwork", str(exp), "-o", str(md))
    text = md.read_text()
    assert "turned on single sign-on" in text
    assert "counter-cases" not in text  # rejected S2


def test_decide_interactive(tmp_path):
    exp = tmp_path / "e.json"
    invoke("export", EXAMPLE, "--no-llm", "-o", str(exp))
    # warmup: accept; S1: revise q1, keep q2, add none, keep signal; S2: reject; then quit
    keys = "a\n\nr\nTell me about the day you set up single sign-on.\n\n\n\n\nj\n\nq\n"
    r = invoke("decide", str(exp), input=keys)
    assert r.exit_code == 0
    decisions = json.loads(exp.read_text())["report"]["decisions"]
    assert [d["action"] for d in decisions] == ["accept", "revise", "reject"]
    assert decisions[1]["edit"]["questions"][0]["text"] == "Tell me about the day you set up single sign-on."


def test_decide_rejects_a_brief():
    r = CliRunner().invoke(main, ["decide", EXAMPLE])
    assert r.exit_code != 0 and "not an export" in r.output


def test_fieldwork_needs_decisions(tmp_path):
    exp = tmp_path / "e.json"
    invoke("export", EXAMPLE, "--no-llm", "-o", str(exp))
    r = CliRunner().invoke(main, ["fieldwork", str(exp)])
    assert r.exit_code != 0 and "No accepted or revised sections" in r.output
