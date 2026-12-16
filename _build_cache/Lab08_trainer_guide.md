# Lab 8 — Capstone: design and pitch your laboratory agent: trainer guide (private)

**Module 7 · 2 h 15 · teams of 3–4.** Teams choose a real task, fill the agent design canvas (11 boxes, checked
against the outline's success criteria), prototype it (Track A: Google AI Studio Build; Track B: a minimal ADK agent
with their own tool and test cases), and pitch in 5 minutes; peers score with the grid.

## Timing (135 min)
| Min | What | Your role |
|---|---|---|
| 0–10 | Brief; teams pick a task (examples in the notebook) | Push for a task they really do weekly |
| 10–55 | Task 1: canvas (breakout rooms) | Visit rooms; ask "where exactly does a human decide?" |
| 55–100 | Prototype: Track A AI Studio Build / Track B notebook (worked example: specimen reception, SOP-02) | Track B: insist on test cases *before* running |
| 100–130 | Pitches: 5 min + 2 min questions per team | Keep time strictly |
| 130–135 | Scores in chat; closing message | — |

## Success criteria (outline) — enforced by the canvas CHECK
At least one human checkpoint · at least one guardian check · compliance controls named (ISO 15189, CAP, CLIA,
GDPR/HIPAA, IVDR, audit trail, validation…) · measurable success metrics (a number) · all 11 boxes filled.

## Scoring grid (1–5 each, total /20)
| Criterion | 1 | 3 | 5 |
|---|---|---|---|
| Value for the laboratory | vague benefit | clear benefit, one user group | measurable gain, owner identified |
| Feasibility | needs data/tools that do not exist | partly available | data, tools and pilot path available |
| Safety and compliance | no controls | controls named | controls mapped to risks, validation planned |
| Clarity of human oversight | "a human checks" | checkpoint named | who, when, what they see, what they can override |

## Worked example (Track B solution)
Specimen reception checker: `check_sample` applies SOP-02 (§3 H-index > 100 for potassium, §4 volume < 0.5 mL,
§5 > 7 days at room temperature for 25-OH vitamin D); test cases S1 ACCEPT, S2–S4 REJECT → 4/4 expected.

## Likely questions
- **"Can we use real data in the prototype?"** No — synthetic or anonymised examples only; real data needs the
  organisation's approvals (data protection, quality system).
- **AI Studio Build cost/quota:** the shared app's calls use the creator's key and quota.

## Review notes
- The canvas has a 12th box, **Test cases** (3 inputs + expected status); the CHECK needs at least 3 statuses.
- Stricter CHECK: "none", "n/a", "TBD" do not count; the human checkpoint needs a role and an action; compliance terms
  are matched as whole words (capture ≠ CAP); metrics need a number with %, a time or a count.
- Worked example adds S5: potassium unseparated 6 h at room temperature → REJECT (SOP-02 §5, 4 h limit).
- The Track A prompt now carries the guardian checks and the test cases. Scoring rubric anchors (1 / 3 / 5) are in the
  notebook. One scribe per team fills the canvas and shares it as a Google Doc; the canvas downloads only when changed.
