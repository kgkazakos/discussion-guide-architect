"""Shared test fixtures: a two-assumption brief and a clean guide."""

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
