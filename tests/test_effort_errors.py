"""Reasoning effort, token usage and error reporting, with litellm mocked (never a real call)."""

import json
import sys
import types
from pathlib import Path

import pytest
from click.testing import CliRunner

from discussion_guide_architect import llm
from discussion_guide_architect.cli import main
from discussion_guide_architect.engine import analyze
from discussion_guide_architect.io import report_from_export, to_export

from helpers import brief, good_guide

EXAMPLE = str(Path(__file__).resolve().parent.parent / "examples" / "onboarding-brief.json")
REPLY = json.dumps({"sections": good_guide()})
SAMPLING = {"temperature", "top_p", "top_k"}


def fake_litellm(monkeypatch, reasoning=True, reply=REPLY, raises=None, usage=None):
    """Install a stand-in litellm module that records every completion call."""
    calls = []
    usage = usage if usage is not None else {
        "prompt_tokens": 100, "completion_tokens": 900, "completion_tokens_details": {"reasoning_tokens": 600}}

    def completion(**kw):
        calls.append(kw)
        if raises:
            raise raises
        if kw.get("stream"):
            lines = [line + "\n" for line in (reply.splitlines() or [reply])]
            chunks = [{"choices": [{"delta": {"content": t}, "finish_reason": None}]} for t in lines]
            return iter(chunks + [{"choices": [], "usage": usage}])
        return {"choices": [{"message": {"content": reply}}], "usage": usage}

    mod = types.SimpleNamespace(completion=completion, supports_reasoning=lambda model: reasoning)
    monkeypatch.setitem(sys.modules, "litellm", mod)
    return calls


def test_resolve_effort_precedence(monkeypatch):
    monkeypatch.delenv(llm.EFFORT_ENV, raising=False)
    assert llm.resolve_effort() == "medium" == llm.DEFAULT_EFFORT
    monkeypatch.setenv(llm.EFFORT_ENV, "medium")
    assert llm.resolve_effort() == "medium"
    assert llm.resolve_effort("low") == "low"
    monkeypatch.setenv(llm.EFFORT_ENV, "extreme")
    with pytest.raises(ValueError, match="CPR_LLM_EFFORT"):
        llm.resolve_effort()
    with pytest.raises(ValueError):
        llm.resolve_effort("extreme")


def test_effort_is_sent_to_reasoning_models_and_recorded(monkeypatch):
    monkeypatch.delenv(llm.EFFORT_ENV, raising=False)
    calls = fake_litellm(monkeypatch, reasoning=True)
    r = llm.enrich(analyze(brief()), model="anthropic/claude-opus-5-5")
    assert calls[0]["reasoning_effort"] == "medium"
    assert calls[0]["max_tokens"] >= 32000
    assert r.effort == "medium"
    assert r.usage == {"calls": 1, "input_tokens": 100, "output_tokens": 900, "reasoning_tokens": 600}


def test_effort_is_omitted_for_models_without_reasoning(monkeypatch):
    calls = fake_litellm(monkeypatch, reasoning=False)
    r = llm.enrich(analyze(brief()), model="ollama/llama3.1", effort="low")
    assert "reasoning_effort" not in calls[0]
    assert r.effort is None and r.usage["calls"] == 1


def test_no_sampling_parameters_in_any_call(monkeypatch):
    calls = fake_litellm(monkeypatch)
    rep = analyze(brief())
    llm.enrich(rep, model="m")
    list(llm.stream_sections(rep, model="m"))
    gc = llm.enrich(rep, model="m").lead
    proposal_calls = fake_litellm(monkeypatch, reply=json.dumps({"section": good_guide()[1], "rationale": "x"}))
    llm.propose_section(rep, gc.guide.sections[1], "shorter", [], model="m", effort="medium")
    assert calls and proposal_calls
    for kw in calls + proposal_calls:
        assert not SAMPLING & set(kw), kw
        assert kw.get("max_tokens", 32000) >= 32000
    assert proposal_calls[0]["reasoning_effort"] == "medium"


def test_stream_sends_effort_and_records_usage(monkeypatch):
    calls = fake_litellm(monkeypatch, reply="\n".join(json.dumps(s) for s in good_guide()))
    usage = llm.new_usage()
    ev = list(llm.stream_sections(analyze(brief()), model="m", effort="xhigh", usage=usage))
    assert ev[-1].kind == "done"
    assert calls[0]["reasoning_effort"] == "xhigh" and calls[0]["stream_options"] == {"include_usage": True}
    assert usage == {"calls": 1, "input_tokens": 100, "output_tokens": 900, "reasoning_tokens": 600}
    secs = [e.section for e in ev if e.kind == "section"]
    r = llm.guide_from_stream(analyze(brief()), secs, "m", [], effort="xhigh", usage=usage)
    assert r.effort == "xhigh" and r.usage["reasoning_tokens"] == 600


def test_reasoning_tokens_reach_the_export_and_round_trip(monkeypatch):
    fake_litellm(monkeypatch)
    r = llm.enrich(analyze(brief()), model="m", effort="high")
    doc = to_export(r)
    assert doc["report"]["effort"] == "high"
    assert doc["report"]["usage"]["reasoning_tokens"] == 600
    back = report_from_export(json.loads(json.dumps(doc)))
    assert back.effort == "high" and back.usage == r.usage


def test_missing_reasoning_detail_counts_as_zero(monkeypatch):
    fake_litellm(monkeypatch, usage={"prompt_tokens": 5, "completion_tokens": 7, "completion_tokens_details": None})
    r = llm.enrich(analyze(brief()), model="m")
    assert r.usage == {"calls": 1, "input_tokens": 5, "output_tokens": 7, "reasoning_tokens": 0}


def test_failure_note_names_the_error_and_report_equals_no_llm(monkeypatch):
    fake_litellm(monkeypatch, raises=RuntimeError("temperature=0.2 is not supported\nfor this model"))
    base = analyze(brief(guide=good_guide()))
    r = llm.enrich(base, model="openai/x")
    assert r.model_note == "model call failed (openai/x): RuntimeError: temperature=0.2 is not supported for this model"
    got, want = r.to_dict(), base.to_dict()
    got.pop("model_note"), want.pop("model_note")
    assert got == want and r.effort is None and r.usage is None


def test_key_like_strings_are_redacted_and_note_is_capped(monkeypatch):
    secret = "sk-ant-api03-" + "x" * 40
    google = "AIza" + "y" * 35
    fake_litellm(monkeypatch, raises=ValueError(f"bad key {secret} and {google} " + "z" * 1600))
    r = llm.enrich(analyze(brief()), model="m")
    assert secret not in r.model_note and google not in r.model_note
    assert "[redacted]" in r.model_note
    assert len(r.model_note) <= len("model call failed (m): ValueError: ") + 1000


def test_refusal_note_carries_the_refusal_text(monkeypatch):
    calls = []

    def completion(**kw):
        calls.append(kw)
        return {"choices": [{"message": {"content": None, "refusal": "category reasoning_extraction"}}]}

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(
        completion=completion, supports_reasoning=lambda model: True))
    r = llm.enrich(analyze(brief()), model="m")
    assert r.model_note == "model returned no content (m): category reasoning_extraction"


def test_proposal_failure_names_the_error(monkeypatch):
    fake_litellm(monkeypatch, raises=ConnectionError("reset by peer"))
    rep = analyze(brief())
    with pytest.raises(llm.ModelUnavailable, match=r"model call failed \(m\): ConnectionError: reset by peer"):
        llm.propose_section(rep, rep.lead.guide.sections[1], "x", [], model="m")


def test_cli_prints_the_note_to_stderr(monkeypatch):
    fake_litellm(monkeypatch, raises=RuntimeError("backend down"))
    r = CliRunner().invoke(main, ["run", EXAMPLE, "--model", "m", "--effort", "low", "--format", "json"])
    assert r.exit_code == 0
    assert "Note: model call failed (m): RuntimeError: backend down" in r.stderr
    assert json.loads(r.stdout)["report"]["model_note"].startswith("model call failed (m)")


def test_cli_effort_flag_and_env(monkeypatch):
    calls = fake_litellm(monkeypatch)
    monkeypatch.setenv(llm.EFFORT_ENV, "medium")
    CliRunner().invoke(main, ["run", EXAMPLE, "--model", "m", "--format", "json"], catch_exceptions=False)
    CliRunner().invoke(main, ["run", EXAMPLE, "--model", "m", "--effort", "max", "--format", "json"],
                       catch_exceptions=False)
    assert [c["reasoning_effort"] for c in calls] == ["medium", "max"]


def test_cli_rejects_a_bad_effort_env(monkeypatch):
    fake_litellm(monkeypatch)
    monkeypatch.setenv(llm.EFFORT_ENV, "extreme")
    r = CliRunner().invoke(main, ["run", EXAMPLE, "--model", "m"])
    assert r.exit_code != 0 and "CPR_LLM_EFFORT" in r.output + r.stderr
