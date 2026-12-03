# discussion-guide-architect

Designs discussion guides where every section is justified by what it could disconfirm.

CPR Phase II, Frame A (Test-Time Deliberation), tool 5. It reads a research brief and the assumptions the team holds, and a reasoning model designs a guide in which each section puts named assumptions at risk and says what a participant would say or do that weakens them. The engine verifies that guide against the brief. It never says whether an assumption is true, and nothing is final until the researcher accepts, revises or rejects each section. The human is the epistemic ground.

## What it does

discussion-guide-architect reads a brief (goal, audience, session length, the assumptions under test, optional prior evidence and an optional draft guide of your own) and produces:

1. A guide from a reasoning model, streamed section by section. Each core section carries its targets (assumption ids), a disconfirming signal, open questions with probes, minutes, and a written design rationale: why the section can disconfirm its targets and which alternative designs were weaker and why.
2. A verification of that guide by the engine: coverage of every assumption, unjustified or unanchored sections, signals that only negate the assumption, time budget, sequence, and a lint of every question and probe. The same rules check your own draft and the scaffold.
3. A scaffold guide built with no model (one section per assumption, two for high-stakes ones, minutes weighted by stakes) and a readiness check on the brief itself.
4. Revisions you ask for. Give a section, or the whole guide, a one-line instruction ("make this less leading", "cut the warm-up to 3 minutes") and the model proposes a revision. You see it as a diff with the verifier's findings before and after, and you accept or reject it. Editing by hand stays, and is the only way to revise with no model.
5. Your decisions. You accept, revise or reject each section, from any guide. The final guide is built only from accepted and revised sections, verified again, and rendered as fieldwork Markdown.

Read the coverage first. A guide that cannot disconfirm an assumption will quietly confirm it.

## Disconfirmation as the unit of design

Most guides are organised by topic. This one is organised by risk. A core section has to answer three questions, and the engine checks each answer:

| A section must say | Field | Checked by |
| --- | --- | --- |
| which assumption it puts at risk | `targets` | `UNJUSTIFIED_SECTION`, `UNANCHORED_TARGET`, `UNCOVERED_ASSUMPTION`, `THIN_HIGH_STAKES` |
| what would weaken it, observably | `disconfirming_signal` | `NO_DISCONFIRMING_SIGNAL`, `NEGATION_ONLY_SIGNAL` |
| how to get there without asking for the answer | `questions` | `LEADING`, `DOUBLE_BARRELLED`, `CLOSED_OPENER`, `HYPOTHETICAL_FUTURE`, `HYPOTHESIS_LEAK` |

The rationale on each model section is the model's written justification, produced as part of the guide. It is not a transcript of the model's internal reasoning, and it is not evidence. It is there so you can judge the design before you decide.

## AI paradigm

LLM (reasoning / test-time deliberation).

Discussion guides usually fail by confirming: the sections walk participants through the team's existing beliefs and every answer reads as support. Designing a guide where each section exists because of what it could disconfirm is open-ended design reasoning: choosing which assumption a section puts at risk, what a participant would have to say or show for that assumption to weaken, and which alternative section designs were weaker and why. A reasoning model spending deliberate compute on that, and writing a design rationale for each section, is the right fit. The deterministic layer keeps it honest: it checks every section's justification against the assumptions the researcher supplied, lints every question, checks coverage and the time budget, and never decides whether an assumption is true.

Run `dga paradigm` to print this at the tool level.

## No synthetic data, no Provenance Hash

discussion-guide-architect produces no synthetic participant data. A guide is a research instrument, not data about people, so the tool emits no `_cpr_synthetic` block and no Synthetic Provenance Hash. Model-written sections are labelled `origin: model` with the model id in the export.

It does read ancestry. `SYNTHETIC_SHARE` reads `_cpr_synthetic` recursively on `prior_evidence` items only, and fires when more than 30% of the prior evidence is synthetic: assumptions drawn from synthetic evidence may describe the generator, not people.

## Install

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -e ".[dev,ui]" --no-build-isolation
```

The model layer uses `litellm`, a core dependency. The default is `anthropic/claude-opus-5-5` at reasoning effort `medium`; `--effort high` raises it. If a model call fails or its reply is unusable, the report falls back to the `--no-llm` scaffold and verifier, and a note names the error (for example `model call failed (openai/gpt-6.2-astra): RateLimitError: ...`). The note is in the report and the export and is also printed to stderr.

### Choosing a model

Model precedence: `--model`, then `CPR_LLM_MODEL`, then the default. Any litellm id works.

Reasoning effort precedence: `--effort`, then `CPR_LLM_EFFORT`, then `medium`. The levels are `low`, `medium`, `high`, `xhigh` and `max`. The effort goes through litellm, which translates it for each provider, and it is sent only to models litellm marks as reasoning models; for others, such as a local Ollama model, no effort is sent. A provider that does not accept a level returns an error, which the note shows. No sampling settings (temperature, top_p, top_k) are sent. The export records the effort sent and the token usage the provider reported, reasoning tokens included.

Each model call has a hard time limit: `--timeout` (seconds), then `CPR_LLM_TIMEOUT`, then 300.
It is a wall-clock limit, so a provider connection that stalls while still open is cut too.
On timeout the rule-based result stands and the note says the call timed out.

```bash
dga run brief.json --model anthropic/claude-opus-5-5           # ANTHROPIC_API_KEY
dga run brief.json --model openai/gpt-6.2-astra                # OPENAI_API_KEY
dga run brief.json --model gemini/gemini-4-carbon              # GEMINI_API_KEY
dga run brief.json --model ollama/llama3.1                     # local Ollama, no key, no effort sent
dga run brief.json --effort medium                             # less reasoning, lower cost
dga run brief.json --timeout 120                               # per-call time limit in seconds (default 300)
```

### Tested models

On 2026-12-03 the ship check ran this tool once per provider with `run examples/onboarding-brief.json` at the default effort (medium):

| Model | Effort | Completed | Reasoning tokens | Output tokens | Cost | Time |
|---|---|---|---|---|---|---|
| `anthropic/claude-opus-5-5` | medium | yes | 1180 | 5638 | $0.117 | 59 s |
| `gemini/gemini-4-carbon` | medium | yes | 3850 | 6044 | $0.124 | 111 s |
| `openai/gpt-6.2-astra` | medium | yes | 0 | 2163 | $0.093 | 53 s |

GPT-6.2 Astra reported 0 reasoning tokens at medium in this check and still completed.

In wider testing the same day, this tool was run on its main example with `anthropic/claude-opus-5-5`, `gemini/gemini-4-carbon` and `openai/gpt-6.2-astra`, as part of testing across the Frame A tools. Gemini 4 Carbon stalled for 10 to 17 minutes and returned no result on 5 of its 25 runs across those tools, about one in five. The 5-minute time limit (`--timeout`) now cuts such a call, and the rule-based result stands.

## CLI

```bash
dga run examples/onboarding-brief.json              # model guide, verified, plus scaffold
dga run examples/onboarding-brief.json --no-llm     # scaffold and verifier only
dga run examples/onboarding-brief.json --effort low # less reasoning, faster and cheaper
dga check examples/confirming-draft.json            # verify your own draft, no model
dga scaffold examples/onboarding-brief.json -o draft.json   # editable scaffold, ready for check
dga export examples/onboarding-brief.json -o guide.json     # versioned JSON (cpr.dga.export/2)
dga decide guide.json                               # accept, revise or reject each section
dga decide guide.json --decisions decisions.json    # same, from a file
dga fieldwork guide.json -o discussion-guide.md     # accepted and revised sections only
dga paradigm                                        # paradigm + rationale
```

`run` and `export` accept `--no-llm`, `--model`, `--effort` and `--timeout`. `decide` works on an export, so your decisions refer to the exact guide you saw; a decisions file is a list of `{section_id, origin, action, edit?, note?, decided_at?}`, where `origin` is `model`, `human` or `scaffold` and `edit` may change `title`, `questions`, `disconfirming_signal`, `minutes` or `targets`.

## Streamlit

```bash
streamlit run discussion_guide_architect/app.py
```

Two modes, switched at the top.

**Review** is where you work with the model.

- The guide streams in. Each section appears as the model finishes writing it and is checked by the rules as it lands, with a quiet status line ("Drafting S3", "Checking S3"). Stop ends the draft and keeps the sections that already arrived, marked incomplete. With the model off, the scaffold appears at once; a saved export opens at once and never re-drafts.
- A narrow rail lists the sections with their decision mark, and an Overview row holds the brief's readiness findings, the guide-level checks, the coverage matrix and the instruction box for the whole guide. The main panel shows one section at a time.
- Findings sit in the text. A flagged phrase or question is underlined in place; the underline style and a small mark carry the severity (solid with "!!" for high, dashed with "!" for medium, dotted for low), and hovering, focusing or tapping it shows the rule id, severity and message.
- Every section and question has a margin mark for where it came from: **M** model, **S** scaffold, **Y** yours, **R** revised by you, **A** revised by the model at your instruction. One legend sits under the rail.
- Ask the model to revise a section, or the guide, in one line. The proposal comes back as a word-level diff with the rules' findings before and after. Accept it or reject it; rejecting a proposal leaves the section as it was, and a guide proposal is accepted or rejected as a whole. Accept, Revise (by hand) and Reject decide the section itself and move to the next undecided one.
- The model's rationale for each section sits in a "Model reasoning" expander. It is the model's written justification, not a transcript of its reasoning, and the engine checks every proposal: the model never grades itself.

**Fieldwork** shows only the sections you accepted or revised, as a clean document to take into a session (no marks, findings or rationale), and downloads it as Markdown.

Frame A visual language: the app follows your system's light or dark setting, with deep violet `#4f3d8f` (lightened in dark mode) as a sparing accent for the active section, the primary button and your instructions' revisions. DM Sans for guide text, DM Mono for ids and marks, few borders, and short fades when sections arrive or change, switched off when your system asks for reduced motion. The model picker, the reasoning effort picker, the input and the guide source (model, yours, scaffold) live in a Settings popover; `?example=<file>` and `?mode=fieldwork` open the app directly on an example or mode.

## The verifier

The verifier is a rule set over the brief and the guide, honest about being one. It works on structure and wording heuristics, so it is fast and reproducible, and it is not an oracle: a clean guide is not a good guide, and a flagged question may be fine in context. It applies the same rules to the model's guide, your draft and the scaffold.

Brief readiness:

- `NO_ASSUMPTIONS` no assumptions to put at risk
- `MISSING_ID`, `DUPLICATE_ID` ids on assumptions, evidence and sections
- `MISSING_SESSION_LENGTH` no session length (the scaffold assumes 60 minutes)
- `VAGUE_ASSUMPTION` too short, or a preference with nothing a session could observe
- `SYNTHETIC_SHARE` more than 30% of prior evidence is synthetic

Guide:

- `UNJUSTIFIED_SECTION` a core section targets no assumption
- `UNANCHORED_TARGET` a target that is not an assumption in the brief
- `NO_DISCONFIRMING_SIGNAL` a core section does not say what would weaken its targets
- `NEGATION_ONLY_SIGNAL` the signal is the assumption with "not" added
- `EMPTY_SECTION` a section with no questions
- `UNCOVERED_ASSUMPTION` no section targets an assumption
- `THIN_HIGH_STAKES` a high-stakes assumption with only one section
- `TIME_BUDGET` section minutes more than 10% off the session length
- `SEQUENCE` warm-up not first, or wrap-up not last
- `PLACEHOLDER` bracketed scaffold text still to fill in

Questions and probes:

- `LEADING` leading phrasing ("don't you think", "how frustrating")
- `DOUBLE_BARRELLED` two asks joined by "and" or "or", where the second side opens its own question; "tell me about your tools and processes" and "could you share your screen and show me the workspace" (a setup step, then one ask) do not fire. In a warm-up section it is low severity: "tell me about your role and what a typical week looks like" is a common opener and low cost to leave
- `CLOSED_OPENER` a core section opens with a yes or no question (first question only, probes exempt); "could you walk me through" and "could you open X and show me" count as open asks
- `HYPOTHETICAL_FUTURE` "would you use", "if we built", "if you were to", "how likely are you to"; "if you were waiting" (the past) does not fire
- `HYPOTHESIS_LEAK` the question restates the assumption it targets

Coverage is a matrix of assumptions by sections, as counts. There is no overall score.

## Input format

A brief is a JSON or YAML object. `assumptions` is the field that matters; `stakes` is `high`, `medium` or `low` (default `medium`). `guide` is optional: your own draft, in the same shape the model returns. `study_id` and `researcher_id` are optional and label the friction events in the export.

```json
{
  "goal": "Understand why first-time admins abandon setup",
  "audience": "Admins who started setup in the last 60 days",
  "session_minutes": 60,
  "assumptions": [
    {"id": "A1", "statement": "Admins stall at single sign-on because configuring it needs IT approval", "stakes": "high"}
  ],
  "prior_evidence": [{"id": "E1", "text": "Support tickets tagged SSO, Q3"}],
  "guide": [
    {"id": "S1", "kind": "core", "title": "Last setup", "minutes": 20, "targets": ["A1"],
     "disconfirming_signal": "Setup finished in one sitting with no IT ticket raised",
     "questions": [{"text": "Walk me through the last time you set up a new tool.", "probes": ["What happened next?"]}]}
  ]
}
```

See `examples/`:

- `onboarding-brief.json` a clean brief with five assumptions of mixed stakes and no draft
- `onboarding-brief.export.json` a real export of that brief from `anthropic/claude-opus-5-5`, to open without a key (written by v0.1 as `cpr.dga.export/1`, which the tool still reads)
- `confirming-draft.json` a researcher draft that fires every guide and question rule
- `thin-brief.json` vague, duplicate and missing-id assumptions with no session length
- `topic-brief.json` a brief that lists topics instead of assumptions
- `synthetic-evidence.json` prior evidence with nested synthetic ancestry above 30%

## Export schema

`cpr.dga.export/2` holds the brief, the readiness findings, every guide with its checks, your decisions, the final guide and two additions over `/1`:

- **Decision provenance.** A revision records who wrote it (`edit_source`: `researcher`, or `model` with the `instruction` you gave and the model id) and when (`decided_at`).
- **Proposals log.** Every revision you asked the model for, with the instruction, the proposed sections, the model's rationale, the rules' findings before and after, and whether you accepted or rejected it.

A top-level `events` list gives one event per action you took on model output (accepting, rejecting or editing a model section; accepting or rejecting a model proposal), in the field names epistemic-friction-logger reads, so `efl report --log guide-export.json` profiles where you overrode the model. Decisions on scaffold or hand-written sections are not friction with a model and are left out. Exports written as `/1` still open.

## Build

- Reasoning-model guide verified by a deterministic rule set; scaffold and verifier as the fallback.
- `paradigm` command and `--no-llm` flag, per the Phase II conventions.
- pytest suite, CI on Python 3.10, 3.11, 3.12.
- Versioned export `cpr.dga.export/2` (reads `/1`), recording the model id, every researcher decision and every proposal.

## IP

Clean. A single-model design tool for a research instrument: no synthetic participants, no simulated fieldwork, no agents. It designs and checks; the researcher decides.

## License

MIT.
