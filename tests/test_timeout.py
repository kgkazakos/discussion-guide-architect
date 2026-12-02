"""Hard wall-clock limit per model call, with litellm mocked (never a real call)."""

import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from click.testing import CliRunner

from discussion_guide_architect import llm
from discussion_guide_architect.cli import main
from discussion_guide_architect.engine import analyze

from helpers import brief, good_guide

EXAMPLE = str(Path(__file__).resolve().parent.parent / "examples" / "onboarding-brief.json")
REPLY = json.dumps({"sections": good_guide()})


def slow_litellm(monkeypatch, seconds=5.0, calls=None):
    """A stand-in litellm whose completion stalls: a plain call sleeps before replying; a stream
    yields one partial chunk, then sleeps before the rest."""

    def completion(**kw):
        if calls is not None:
            calls.append(kw)
        if kw.get("stream"):
            def chunks():
                yield {"choices": [{"delta": {"content": '{"id": "W", "kind": "warmup", "ti'}, "finish_reason": None}]}
                time.sleep(seconds)
                yield {"choices": [{"delta": {"content": 'tle": "Hello"}\n'}, "finish_reason": None}]}
                yield {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
            return chunks()
        time.sleep(seconds)
        return {"choices": [{"message": {"content": REPLY}}], "usage": None}

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(
        completion=completion, supports_reasoning=lambda model: True))


def same_apart_from_note(got, want):
    a, b = got.to_dict(), want.to_dict()
    a.pop("model_note"), b.pop("model_note")
    return a == b


def test_timeout_precedence_and_validation(monkeypatch):
    monkeypatch.delenv(llm.TIMEOUT_ENV, raising=False)
    assert llm.resolve_timeout(None) == llm.DEFAULT_TIMEOUT == 300
    monkeypatch.setenv(llm.TIMEOUT_ENV, "45")
    assert llm.resolve_timeout(None) == 45 and llm.resolve_timeout(10) == 10
    for bad in ("soon", "0", "-3", "nan", "inf"):
        monkeypatch.setenv(llm.TIMEOUT_ENV, bad)
        with pytest.raises(ValueError, match="Timeout"):
            llm.resolve_timeout(None)
    monkeypatch.delenv(llm.TIMEOUT_ENV)
    for bad in (0, -1.5):
        with pytest.raises(ValueError):
            llm.resolve_timeout(bad)


def test_stalled_call_is_cut_and_the_rule_based_result_stands(monkeypatch):
    calls = []
    slow_litellm(monkeypatch, calls=calls)
    base = analyze(brief(guide=good_guide()))
    t0 = time.monotonic()
    r = llm.enrich(base, model="m", timeout=0.3)
    assert time.monotonic() - t0 < 2
    assert r.model_note == ("model call failed (m): CallTimeout: no reply within 0.3 s "
                            "(the time limit; raise it with --timeout or CPR_LLM_TIMEOUT)")
    assert same_apart_from_note(r, base) and r.effort is None and r.usage is None
    assert calls[0]["timeout"] == 0.3  # litellm's own read timeout is set too


def test_stalled_stream_is_cut_and_partial_text_is_not_a_guide(monkeypatch):
    calls = []
    slow_litellm(monkeypatch, calls=calls)
    base = analyze(brief())
    usage = llm.new_usage()
    t0 = time.monotonic()
    ev = list(llm.stream_sections(base, model="m", usage=usage, timeout=0.3))
    assert time.monotonic() - t0 < 2
    assert [e.kind for e in ev if e.kind != "progress"] == ["failed"]
    assert ev[-1].reason.startswith("model call failed (m): CallTimeout: no reply within 0.3 s")
    assert calls[0]["timeout"] == 0.3 and calls[0]["stream"] is True
    r = llm.guide_from_stream(base, [], "m", [], note=ev[-1].reason)
    assert "CallTimeout" in r.model_note and same_apart_from_note(r, base)


def test_stream_within_the_limit_still_skips_the_usage_only_chunk(monkeypatch):
    lines = [json.dumps(s) + "\n" for s in good_guide()]

    def completion(**kw):
        return iter([{"choices": [{"delta": {"content": t}, "finish_reason": None}]} for t in lines]
                    + [{"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4}}])

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(
        completion=completion, supports_reasoning=lambda model: False))
    usage = llm.new_usage()
    ev = list(llm.stream_sections(analyze(brief()), model="m", usage=usage, timeout=5))
    assert ev[-1].kind == "done" and len([e for e in ev if e.kind == "section"]) == 5
    assert usage["input_tokens"] == 3 and usage["output_tokens"] == 4


def test_stalled_proposal_is_cut_and_named(monkeypatch):
    slow_litellm(monkeypatch)
    base = analyze(brief(guide=good_guide()))
    gc = base.lead
    t0 = time.monotonic()
    with pytest.raises(llm.ModelUnavailable, match="CallTimeout: no reply within 0.3 s"):
        llm.propose_section(base, gc.guide.sections[1], "shorter", [], model="m", timeout=0.3)
    assert time.monotonic() - t0 < 2


def test_bad_env_timeout_is_a_named_stream_failure(monkeypatch):
    monkeypatch.setenv(llm.TIMEOUT_ENV, "soon")
    ev = list(llm.stream_sections(analyze(brief()), model="m"))
    assert ev[-1].kind == "failed" and "CPR_LLM_TIMEOUT" in ev[-1].reason


def test_time_limit_works_off_the_main_thread(monkeypatch):
    # Streamlit runs the script in a worker thread, where signal-based limits cannot work.
    slow_litellm(monkeypatch)
    box = {}

    def work():
        box["plain"] = llm.enrich(analyze(brief()), model="m", timeout=0.3)
        box["stream"] = list(llm.stream_sections(analyze(brief()), model="m", timeout=0.3))

    t = threading.Thread(target=work)
    t.start()
    t.join(4)
    assert not t.is_alive()
    assert "CallTimeout" in box["plain"].model_note and "CallTimeout" in box["stream"][-1].reason


def test_cli_timeout_flag(monkeypatch):
    slow_litellm(monkeypatch)
    t0 = time.monotonic()
    r = CliRunner().invoke(main, ["run", EXAMPLE, "--model", "m", "--timeout", "0.3", "--format", "json"])
    assert time.monotonic() - t0 < 2
    assert r.exit_code == 0, r.output
    assert "Note: model call failed (m): CallTimeout: no reply within 0.3 s" in r.stderr
    assert "CallTimeout" in json.loads(r.stdout)["report"]["model_note"]


def test_cli_rejects_bad_timeouts(monkeypatch):
    slow_litellm(monkeypatch)
    r = CliRunner().invoke(main, ["export", EXAMPLE, "--model", "m", "--timeout", "0"])
    assert r.exit_code == 2
    monkeypatch.setenv(llm.TIMEOUT_ENV, "soon")
    r = CliRunner().invoke(main, ["run", EXAMPLE, "--model", "m"])
    assert r.exit_code == 2 and "CPR_LLM_TIMEOUT" in r.output + r.stderr
