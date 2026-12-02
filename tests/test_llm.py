import json

from discussion_guide_architect import llm
from discussion_guide_architect.engine import analyze, decide
from discussion_guide_architect.io import render_fieldwork

from helpers import brief, good_guide

REPLY = {
    "sections": [
        {"id": "W", "kind": "warmup", "title": "Warm-up", "minutes": 5,
         "questions": [{"text": "To start, tell me about your role.", "probes": []}],
         "trace": {"why": "Context first.", "alternatives": []}},
        {"id": "S1", "kind": "core", "title": "Last setup", "minutes": 30, "targets": ["A1"],
         "disconfirming_signal": "Setup finished without any IT ticket or approval wait",
         "questions": [{"text": "Walk me through the last time you set up a workspace.",
                        "probes": ["What happened at the sign-in step?"]}],
         "trace": {"why": "A recent instance shows where setup actually stalled.",
                   "alternatives": [{"design": "Ask about SSO directly", "rejected_because": "leaks the hypothesis"}]},
         "confidence": 0.9},
        {"id": "S2", "kind": "core", "title": "Buying", "minutes": 20, "targets": ["A2"],
         "disconfirming_signal": "They started a trial without opening a pricing page",
         "questions": ["Would you pay for a guided setup?"]},
        {"id": "X", "kind": "wrapup", "title": "Wrap-up", "minutes": 5, "questions": ["What have we not covered?"]},
    ],
    "verdict": "A1 is probably true",
    "score": 8,
}


def fake(reply):
    seen = {}

    def call(prompt, model, **k):
        seen.update(prompt=prompt, model=model)
        return reply

    return call, seen


def test_resolve_model_precedence(monkeypatch):
    monkeypatch.delenv(llm.MODEL_ENV, raising=False)
    assert llm.resolve_model() == "anthropic/claude-opus-5-5"
    monkeypatch.setenv(llm.MODEL_ENV, "openai/gpt-5.5")
    assert llm.resolve_model() == "openai/gpt-5.5"
    assert llm.resolve_model("ollama/llama3.1") == "ollama/llama3.1"


def test_model_guide_leads_and_is_verified(monkeypatch):
    call, seen = fake("Here you go:\n" + json.dumps(REPLY))
    monkeypatch.setattr(llm, "_call_model", call)
    r = llm.enrich(analyze(brief()), model="any/model")
    assert r.model == "any/model" and r.model_note is None
    assert [c.guide.origin for c in r.checks] == ["model", "scaffold"]
    lead = r.lead
    assert all(s.origin == "model" for s in lead.guide.sections)
    assert lead.guide.model == "any/model"
    # engine verifies the model guide: the hypothetical question is flagged, the thin A1 too
    assert {"HYPOTHETICAL_FUTURE", "THIN_HIGH_STAKES"} <= {f.rule_id for f in lead.findings}
    # the model's verdict, score and confidence are dropped, not used
    assert lead.guide.dropped == ["score", "verdict", "S1.confidence"]
    assert lead.guide.sections[1].trace.alternatives[0].rejected_because == "leaks the hypothesis"


def test_prompt_forbids_invention_and_verdicts(monkeypatch):
    call, seen = fake(json.dumps(REPLY))
    monkeypatch.setattr(llm, "_call_model", call)
    llm.enrich(analyze(brief()), model="m")
    p = seen["prompt"]
    assert "Never invent evidence, participants, quotes" in p
    assert "Do not say whether any assumption is true" in p
    assert "A1 (high stakes)" in p


def test_prompt_includes_draft_and_its_findings(monkeypatch):
    g = good_guide()
    g[1]["questions"] = ["Would you use a wizard?"]
    call, seen = fake(json.dumps(REPLY))
    monkeypatch.setattr(llm, "_call_model", call)
    r = llm.enrich(analyze(brief(guide=g)), model="m")
    assert "HYPOTHETICAL_FUTURE @ S1.q1" in seen["prompt"]
    assert [c.guide.origin for c in r.checks] == ["model", "human", "scaffold"]


def test_model_failure_falls_back_to_no_llm_report(monkeypatch):
    def boom(prompt, model, **k):
        raise RuntimeError("backend down")

    monkeypatch.setattr(llm, "_call_model", boom)
    base = analyze(brief(guide=good_guide()))
    r = llm.enrich(base, model="any/model")
    assert r.model_note == "model call failed (any/model): RuntimeError: backend down"
    got, want = r.to_dict(), base.to_dict()
    got.pop("model_note"), want.pop("model_note")
    assert got == want
    assert base.model_note is None  # input untouched


def test_unparseable_reply_falls_back(monkeypatch):
    for reply in ("no json here", '{"sections": []}', "{not json}"):
        monkeypatch.setattr(llm, "_call_model", lambda p, m, reply=reply, **k: reply)
        r = llm.enrich(analyze(brief()), model="m")
        assert r.model is None and r.model_note.startswith("model reply unusable (m): ")
        assert [c.guide.origin for c in r.checks] == ["scaffold"]


def test_model_sections_need_researcher_decision(monkeypatch):
    monkeypatch.setattr(llm, "_call_model", lambda p, m, **k: json.dumps(REPLY))
    r = llm.enrich(analyze(brief()), model="m")
    assert r.final is None
    r = decide(r, [{"section_id": "S1", "origin": "model", "action": "accept"},
                   {"section_id": "S2", "origin": "model", "action": "reject"}])
    md = render_fieldwork(r)
    assert "Last setup" in md and "Buying" not in md
    assert "Model reasoning (model)" in md
