"""Streamlit AppTest checks for the Review and Fieldwork modes. Skipped without the ui extra."""

import json
from pathlib import Path

import pytest

st = pytest.importorskip("streamlit")
pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

# The app runs on streamlit>=1.40 (segmented_control, popover). AppTest only drives
# segmented_control correctly from 1.55, so the harness checks need that.
if tuple(int(x) for x in st.__version__.split(".")[:2]) < (1, 55):
    pytest.skip("AppTest needs streamlit>=1.55 to drive segmented_control", allow_module_level=True)

APP = str(Path(__file__).resolve().parent.parent / "discussion_guide_architect" / "app.py")
EXPORT = Path(__file__).resolve().parent.parent / "examples" / "onboarding-brief.export.json"
SECTIONS = [s["id"] for s in json.loads(EXPORT.read_text())["report"]["checks"][0]["guide"]["sections"]]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("CPR_LLM_MODEL", "none/none")  # any model call fails fast; the export needs none
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def html_text(at) -> str:
    return "\n".join(m.value for m in at.markdown if not m.value.lstrip().startswith("<style>"))


def click(at, key):
    at.button(key=key).click().run()
    assert not at.exception, at.exception


def test_opens_sample_export_on_first_section(app):
    assert app.session_state["active"] == SECTIONS[0]
    assert f"0 of {len(SECTIONS)} decided" in html_text(app)
    assert not app.warning  # the onboarding brief has no readiness findings


def test_accept_advances_to_next_undecided(app):
    click(app, f"accept-model:{SECTIONS[0]}")
    assert app.session_state["active"] == SECTIONS[1]
    assert f"1 of {len(SECTIONS)} decided" in html_text(app)
    assert app.session_state["store"][("model", SECTIONS[0])].action == "accept"


def test_reject_then_change_then_mark_undecided(app):
    click(app, f"reject-model:{SECTIONS[0]}")
    click(app, f"rail-model-{SECTIONS[0]}")
    click(app, f"reopen-model:{SECTIONS[0]}")
    click(app, f"clear-model:{SECTIONS[0]}")
    assert ("model", SECTIONS[0]) not in app.session_state["store"]


def test_revise_saves_edited_questions(app):
    sid = SECTIONS[1]
    click(app, f"rail-model-{sid}")
    click(app, f"revise-model:{sid}")
    app.text_area(key=f"edit-q-model:{sid}").set_value("Tell me about the last time you set up a tool.\n- Who helped?")
    click(app, f"save-model:{sid}")
    d = app.session_state["store"][("model", sid)]
    assert d.action == "revise"
    assert d.edit["questions"] == [{"text": "Tell me about the last time you set up a tool.", "probes": ["Who helped?"]}]


def test_undecided_filter_hides_decided_rows(app):
    click(app, f"accept-model:{SECTIONS[0]}")
    app.toggle(key="undecided_only").set_value(True).run()
    keys = {b.key for b in app.button}
    assert f"rail-model-{SECTIONS[0]}" not in keys and f"rail-model-{SECTIONS[2]}" in keys


def test_overview_holds_coverage_and_guide_level_checks(app):
    click(app, "rail-overview")
    text = html_text(app)
    assert "table class='cov'" in text and "Guide-level checks" in text


def test_fieldwork_shows_only_accepted_and_revised(app):
    click(app, f"accept-model:{SECTIONS[0]}")
    click(app, f"reject-model:{SECTIONS[1]}")
    app.session_state["mode"] = "Fieldwork"
    app.run()
    assert not app.exception
    text = html_text(app)
    export = json.loads(EXPORT.read_text())["report"]["checks"][0]["guide"]["sections"]
    assert export[0]["title"] in text and export[1]["title"] not in text
    assert "Model reasoning" not in text and "class='flag'" not in text and "tchip" not in text
    assert {e.label for e in app.expander} == {"Why this paradigm"}  # settings only, no traces


def test_fieldwork_empty_until_decided(app):
    app.session_state["mode"] = "Fieldwork"
    app.run()
    assert "Nothing to take into the field yet" in html_text(app)
    click(app, "to-review")
    assert app.session_state["mode"] == "Review"


def test_readiness_banner_only_when_findings(app):
    app.toggle(key="use_ai").set_value(False).run()
    app.selectbox(key="example").set_value("thin-brief.json").run()
    assert not app.exception
    assert len(app.warning) == 1 and "See Overview" in app.warning[0].value
    app.selectbox(key="example").set_value("onboarding-brief.json").run()
    assert not app.warning
