"""Click CLI. The `paradigm` command is mandatory on every CPR Phase II tool."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from typing import Any, Optional

import click

from . import __version__
from .engine import analyze, check_draft, decide, scaffold, parse_brief
from .llm import EFFORTS  # llm imports litellm only inside a call
from .io import is_export, load_input, render_fieldwork, render_text, report_from_export, to_export
from .models import AI_PARADIGM, AI_PARADIGM_RATIONALE, ORIGIN_LABEL, ORIGINS, TOOL_NAME, Decision, Report




def _run(path: str, no_llm: bool, model: Optional[str], effort: Optional[str] = None,
         timeout: Optional[float] = None) -> Report:
    report = analyze(load_input(path))
    if not no_llm:
        from .llm import enrich, resolve_effort, resolve_timeout

        try:
            effort = resolve_effort(effort)
            timeout = resolve_timeout(timeout)
        except ValueError as exc:
            raise click.UsageError(str(exc))
        report = enrich(report, model=model, effort=effort, timeout=timeout)
        if report.model_note:  # never swallowed: the reason goes to stderr as well as the report
            click.echo(f"Note: {report.model_note}", err=True)
    return report


def _write(payload: str, output: Optional[str]) -> None:
    if output:
        with open(output, "w", encoding="utf-8") as fh:
            fh.write(payload if payload.endswith("\n") else payload + "\n")
        click.echo(f"Wrote {output}", err=True)
    else:
        sys.stdout.write(payload if payload.endswith("\n") else payload + "\n")


def _load_export(path: str) -> Report:
    doc = load_input(path)
    if not is_export(doc):
        raise click.UsageError(f"{path} is not an export. Run `dga export BRIEF -o guide.json` first, "
                               "so decisions refer to the exact guide you saw.")
    return report_from_export(doc)


@click.group()
@click.version_option(__version__, prog_name=TOOL_NAME)
def main() -> None:
    """Design discussion guides where each section is justified by what it could disconfirm."""


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--no-llm", is_flag=True, help="Scaffold and verifier only; never calls a model.")
@click.option("--model", default=None, help="litellm model id (or set CPR_LLM_MODEL).")
@click.option("--effort", type=click.Choice(EFFORTS), default=None,
              help="Reasoning effort (or set CPR_LLM_EFFORT; default medium). Sent only to reasoning models.")
@click.option("--timeout", type=click.FloatRange(min=0, min_open=True), default=None,
              help="Seconds of wall-clock time per model call (or set CPR_LLM_TIMEOUT; default 300).")
@click.option("--format", "fmt", type=click.Choice(["text", "json"]), default="text")
def run(path: str, no_llm: bool, model: Optional[str], effort: Optional[str], timeout: Optional[float],
        fmt: str) -> None:
    """Design a guide for a brief and verify it. The model guide leads."""
    report = _run(path, no_llm, model, effort, timeout)
    click.echo(json.dumps(to_export(report), indent=2) if fmt == "json" else render_text(report))


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", type=click.Path(dir_okay=False), default=None)
@click.option("--no-llm", is_flag=True, help="Scaffold and verifier only; never calls a model.")
@click.option("--model", default=None, help="litellm model id (or set CPR_LLM_MODEL).")
@click.option("--effort", type=click.Choice(EFFORTS), default=None,
              help="Reasoning effort (or set CPR_LLM_EFFORT; default medium). Sent only to reasoning models.")
@click.option("--timeout", type=click.FloatRange(min=0, min_open=True), default=None,
              help="Seconds of wall-clock time per model call (or set CPR_LLM_TIMEOUT; default 300).")
def export(path: str, output: Optional[str], no_llm: bool, model: Optional[str], effort: Optional[str],
           timeout: Optional[float]) -> None:
    """Write the versioned JSON export (the input to `decide`)."""
    _write(json.dumps(to_export(_run(path, no_llm, model, effort, timeout)), indent=2), output)


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--format", "fmt", type=click.Choice(["text", "json"]), default="text")
def check(path: str, fmt: str) -> None:
    """Verify your own draft guide (the brief's `guide`). Never calls a model."""
    try:
        report = check_draft(load_input(path))
    except ValueError as exc:
        raise click.UsageError(str(exc))
    click.echo(json.dumps(to_export(report), indent=2) if fmt == "json" else render_text(report))


@main.command("scaffold")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", type=click.Path(dir_okay=False), default=None)
def scaffold_cmd(path: str, output: Optional[str]) -> None:
    """Write the brief with an editable scaffold guide, ready for `dga check`."""
    doc = load_input(path)
    brief, _ = parse_brief(doc)
    sections = []
    for s in scaffold(brief).sections:
        sections.append({
            "id": s.id, "title": s.title, "kind": s.kind, "minutes": s.minutes, "targets": s.targets,
            "disconfirming_signal": s.disconfirming_signal,
            "questions": [{"text": q.text, "probes": q.probes} for q in s.questions],
            "trace": {"why": s.trace.why} if s.trace else None,
        })
    _write(json.dumps({**doc, "guide": sections}, indent=2), output)


def _show_section(s) -> None:
    mins = f"{s.minutes:g} min" if s.minutes is not None else "no minutes"
    click.echo(f"\n[{s.kind}] {s.id} {s.title} ({mins}) [{ORIGIN_LABEL[s.origin]}]"
               + (f" -> {', '.join(s.targets)}" if s.targets else ""))
    if s.disconfirming_signal:
        click.echo(f"  Disconfirms if: {s.disconfirming_signal}")
    for i, q in enumerate(s.questions, start=1):
        click.echo(f"  q{i}. {q.text}")
        for p in q.probes:
            click.echo(f"       - {p}")


def _prompt_edit(s) -> dict[str, Any]:
    """Edit a section's questions and signal. Enter keeps a value; '-' deletes a question."""
    questions = []
    for i, q in enumerate(s.questions, start=1):
        text = click.prompt(f"  q{i} (Enter keeps, '-' deletes)", default=q.text, show_default=False)
        if text.strip() != "-":
            questions.append({"text": text.strip(), "probes": q.probes})
    while True:
        extra = click.prompt("  Add a question (Enter to finish)", default="", show_default=False)
        if not extra.strip():
            break
        questions.append({"text": extra.strip(), "probes": []})
    edit: dict[str, Any] = {}
    if [q["text"] for q in questions] != [q.text for q in s.questions]:
        edit["questions"] = questions
    if s.kind == "core":
        signal = click.prompt("  Disconfirms if (Enter keeps)", default=s.disconfirming_signal, show_default=False)
        if signal.strip() != s.disconfirming_signal:
            edit["disconfirming_signal"] = signal.strip()
    return edit


@main.command("decide")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", type=click.Path(dir_okay=False), default=None,
              help="Where to write the decided export (default: overwrite PATH).")
@click.option("--decisions", "decisions_path", type=click.Path(exists=True, dir_okay=False), default=None,
              help="JSON list of {section_id, origin, action, edit?, note?}; skips the prompts.")
@click.option("--origin", type=click.Choice(ORIGINS), default=None,
              help="Which guide to walk through interactively (default: the lead guide).")
def decide_cmd(path: str, output: Optional[str], decisions_path: Optional[str], origin: Optional[str]) -> None:
    """Accept, revise or reject each section of an export. Nothing is final until you decide."""
    report = _load_export(path)
    if decisions_path:
        with open(decisions_path, encoding="utf-8") as fh:
            raw = json.load(fh)
        try:
            report = decide(report, raw if isinstance(raw, list) else raw.get("decisions", []))
        except (ValueError, TypeError) as exc:
            raise click.UsageError(str(exc))
    else:
        gc = report.check_for(origin) if origin else report.lead
        if gc is None:
            raise click.UsageError(f"The export has no {origin} guide.")
        done = {(d.origin, d.section_id) for d in report.decisions}
        new: list[Decision] = []
        for s in gc.guide.sections:
            if (s.origin, s.id) in done:
                continue
            _show_section(s)
            for f in gc.section_findings(s.id):
                click.echo(f"  ! [{f.severity}] {f.rule_id} @ {f.location}: {f.message}")
            choice = click.prompt("  [a]ccept, [r]evise, re[j]ect, [s]kip, [q]uit",
                                  type=click.Choice(["a", "r", "j", "s", "q"]), show_choices=False)
            if choice == "q":
                break
            if choice == "s":
                continue
            if choice == "r":
                edit = _prompt_edit(s)
                action = "revise" if edit else "accept"
            else:
                edit, action = None, {"a": "accept", "j": "reject"}[choice]
            note = click.prompt("  Note (optional)", default="", show_default=False)
            new.append(Decision(section_id=s.id, origin=s.origin, action=action, edit=edit or None, note=note.strip(),
                                decided_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))
        report = decide(report, new) if new else report
    _write(json.dumps(to_export(report), indent=2), output or path)
    kept = len(report.final.guide.sections) if report.final else 0
    click.echo(f"{len(report.decisions)} decisions recorded; {kept} sections in the final guide.", err=True)


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", type=click.Path(dir_okay=False), default=None)
def fieldwork(path: str, output: Optional[str]) -> None:
    """Render the fieldwork guide (Markdown) from a decided export: accepted and revised sections only."""
    try:
        md = render_fieldwork(_load_export(path))
    except ValueError as exc:
        raise click.UsageError(str(exc))
    _write(md, output)


@main.command()
def paradigm() -> None:
    """Print the AI paradigm and why it fits this research task."""
    click.echo(f"AI paradigm: {AI_PARADIGM}\n")
    click.echo(AI_PARADIGM_RATIONALE)


if __name__ == "__main__":
    main()
