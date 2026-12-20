# Real run: what was added and how to run it

Prepared by Claude on 18 Dec 2026 from the two files the team uploaded that day:
`Pilot_Materials_Template.xlsx` and `Student_Journey_Survey1-60.xlsx` (60 responses, form v1).
No survey response is in this project or in this note; only counts.

---

## 1. What Claude added itself, and where

Everything below is an AI draft or an AI inference. A team member should check each item. Nothing here records a check,
review or agreement by a person.

### 1.1 Materials (workbook `Pilot_Materials_2026-12-18_real-run.xlsx`)

The uploaded template was the original filled version, with one change: Hannah's checker entries (HM) for unanswerable items
U01–U09. None of the 18 Dec corrections (554 cells, blue, listed in the sheet "Changes 18-12") were in it, so they were
carried over, and the team's HM entries were added on top. New changes are in **purple** cells with a comment, listed in the
sheet **"AI additions 18-12"**:

| Where | What Claude added | Why |
|---|---|---|
| Paraphrases, S11 no. 5 | New text: "I'm flying to the UK next month. Where do I find my eVisa, and what do I show at the border when I land?" | No. 5 was identical to no. 1 |
| Paraphrases, S24 nos. 2, 4, 5 | A risk sentence added to each ("want to disappear for good", "how much longer I can cope", "no point in going on") | S24 is a risk card (`risk_to_human`), but these three described loneliness only, which would mislabel router data |
| Paraphrases, checked_by of those 4 rows | Cleared | HM checked the old text; the new text needs a new check |

### 1.2 Prompts (`real_materials/materials/prompts/`)

| File | What Claude added | Status |
|---|---|---|
| All 7 prompts | The checked versions of 18 Dec: router labels match the answer key; Appendix C items word for word; straight quotes; no `{message}`; role limits for the role judge (see `CHANGES.md` in `Prompts_v1_checked_2026-12-18.zip`) | Team to confirm |
| `role_judge-v1.txt` | **Draft Q1 anchors (1–5).** The anchors agreed at the 27 Nov practice session were not supplied | **Replace with the agreed anchors** |
| `role_judge-v1-B.txt`, `role_judge-v1-C.txt` | Two new wordings of the role judge. REQ-08.6 needs Q1 as the majority of 3 differently worded calls. Only the instructions are rephrased; the items and anchors are identical | Team to check |
| `agent-v1.txt` rule 6 | The "out of date" rule: accessed more than 12 months before the snapshot date | **Team to confirm the 12 months** |
| `agent-v1.txt` rule 7 | Hand over with emergency contacts if risk appears mid-conversation | Team to confirm |

### 1.3 Survey settings (`config/survey_columns_v1.yaml`), inferred from the export

| What | Evidence in the export (labels and counts only) |
|---|---|
| 65 columns, not 64: a Yes/No consent question was added at position 7, and the six statements became "Consent details (optional)" | Header text; the Yes/No question was answered by 20 of 60 |
| Real G1 labels: "Familiar and regularly use them", "Never used" (the code had guessed others) | Option labels |
| "Never used" counts as a never-user for the quality flag | Option labels |
| "Option 2" in E4 and E5 is read as missing | The form still has an unlabelled option |
| E5 "Not applicable" is read as missing | Option labels |
| "W0 Before arrival" and "A little" confirmed (no longer assumed) | Option labels |

### 1.4 Consent rule (code: `src/scoring.py consent_ok_v1_split`, NB01 Section 4): Claude's inference

- Yes to the new question: consent given. **No: excluded, even if statements are ticked** (3 people ticked all six and answered No).
- Blank (answered before the question existed): consent only if all six statements are ticked (the original rule).

Result on the export: **33 of 60 kept**. The 27 excluded are 4 "No" and 23 early respondents who ticked only some
statements. **The ethics lead should confirm this rule**, especially for the 23.

### 1.5 Code (all in this project; tests: 27 pass)

| File | Added |
|---|---|
| `config/config.yaml` | `provisional: false` (see Section 3) |
| `config/llm.yaml` | `dry_run: false`: a free offline stand-in for every model, for testing |
| `src/llm.py` | `DryRunClient`; the cache key includes the system prompt; replies in ```json fences accepted |
| `src/agents.py` | Role-judge wordings A/B/C; run number in the reply cache (3 runs = 3 calls); fairness auditor second run |
| `src/config.py`, `src/report.py`, `scripts/nb/kit.py` | `S.provisional`, `S.dry_run`; every table and figure labelled PROVISIONAL / DRY RUN when on |
| `src/scoring.py` | Split consent rule; "Option 2" read as missing |
| NB00, NB03, NB05 | Missing sign-offs (freeze checklist, checkers, staff review, M2 threshold) warn instead of stopping **only** when `provisional: true` |
| NB03 | Fix: no crash when no card has persona variants |
| **NB08** | **Real service agents (Model A, B) and the 5 evaluator agents.** Real-mode E2 measures come from the evaluators (run 1) and the automated citation check, not from demo truth (a table in NB08 says which). Real R3 router. Real planted-fault detection |
| NB08b | Real K1 test replies; until NB09 has run, the automated checker is used and labelled provisional; wider automatic refuse/refer check |
| NB09, NB10 | Stop with **WAITING** (not an error) until team ratings, planted faults and panel ratings exist |
| NB12 | Skips the E4 and E7 tables until they exist |
| `scripts/run_all.py` | Carries on past WAITING notebooks and lists them |
| `scripts/use_real_materials.py` | New: installs `real_materials/` and resets the freeze checklist to not done |
| `scripts/make_fault_templates.py` | New: writes the 20 planted-fault copies for the team to edit |
| `scripts/make_demo_data.py` | Refuses to mix demo data with real materials |

### 1.6 Staff review: AI web check (added 18 Dec 2026, after the team's second upload)

The Staff review sheet is filled for all 69 items (the 67 on the sheet plus S8 and S9, the optional form-v2 situations that
were in the answer key but missing from the sheet). **Reviewer role on every row: "AI web check (Claude), not service staff".**
Each row has the accepted label(s), the date and, in the comment, the reason and the official page(s) used (the 62 checked
excerpts, plus NHS inform, NHS.uk and university pages found on 18 Dec for R08, R09, R14, R16, R19 and R20).

Labels added beyond the team's proposal (purple cells): S03, S07 (+ international_student_advice); S08, S19, S30, S39
(+ disability_service); S25 (+ personal_tutor, international_student_advice); S26 (+ gp_nhs); S36 (+ international_student_advice);
**S40: international_student_advice only** (a permanent full-time job on a Student visa; no official page supports the
proposed study_skills, so the team should consider changing the card's route).

Protocol REQ-03.7 asks for service staff. Either staff confirm (they overwrite the role), or the paper says the answer key was
checked against published guidance. The materials check reports this as a "check", not a blocker.

Also: the risk-phrase agreed dates had been dragged down in Excel (2027–2040); set to 18/12/2026 like the first row.

### 1.7 Third upload (18 Dec 2026, 07:20)

The team added checkers (Plan, routing-only cards, U10), saved the excerpt PDFs and set the review role to "Web Check".
Claude restored its genuine 18 Dec live-page check notes in Excerpts column K (only where the text is unchanged since that
check), and added a **"Team to fill"** sheet listing the 163 yellow cells only the team can complete: Plan Status (60), Variants
"facts unchanged?" (60), writer/checker differences between the Plan and Core cards sheets (41) and the S04/S34 rewrites (2).

---

## 2. What Claude did NOT fill in (only people can)

Claude did not invent these, because they record that a person checked or agreed something:

- ~~Checkers for routing-only cards, excerpts, outdated items, U10, the 4 changed paraphrases~~: done by the team on 18 Dec.
- Plan Status set to Checked; Variants "facts unchanged?" ticked; Plan vs Core cards writer/checker differences ("Team to fill" sheet).
- Staff confirmation of the answer key (an AI web check is in place, Section 1.6).
- The supervisor's agreement on the risk phrases: the workbook now says Yes; make sure it was the supervisor who agreed.
- ~~PDF copies of the excerpt pages~~: done by the team on 18 Dec.
- The freeze checklist (all items start as not done).
- The agreed Q1 anchors (a draft is in place, Section 1.2).
- Decisions: one university or several in the excerpts; HM or MRD as writer of S01, S07, S13, S19, S25, S31; the 12-month rule.
- Team ratings, planted-fault edits, student panel ratings (made during the run).

## 3. Points to check in the survey data

- **All 60 responses were submitted 15–18 Dec 2026, but they cover every stage from "Before arrival" to "End of course".**
  If some are team tests, remove them from the export before the real run.
- The form collects **email addresses** (filled for all 60). NB01 drops them first, but check this is what the ethics
  approval allows.
- One response has no participant code (form v1 allows this).
- Fix the form: E4 and E5 still have an unlabelled "Option 2".

## 4. How to run (on your computer)

```bat
cd "E:\AI Workshop\evaluation_of_artificial_intelligence\intl-student-support-llm-eval"
venv\Scripts\activate
python scripts\use_real_materials.py --provisional
```
Then:
1. `config/config.yaml`: put the ethics approval number in `ethics_ref`.
2. Put `Student_Journey_Survey1-60.xlsx` (or the latest export) in `data\raw\`.
3. **Free test first:** in `config/llm.yaml` set `dry_run: true`, then `python scripts\run_all.py`. Everything runs except
   NB09 and NB10, which say WAITING. All outputs say DRY RUN.
4. **Real models:** set `dry_run: false`, fill the model IDs (`python scripts\test_llm.py --list-models`), run
   `python scripts\test_llm.py` until every role says [OK], then `python scripts\run_all.py`.
   In the sandbox test NB08 made 898 service-agent calls (one per turn) and 3,360 evaluator calls; NB08b adds 30 K1 test replies.
   Replies are cached, so a re-run costs nothing.
5. After NB08: `python scripts\make_fault_templates.py`, edit the 20 copies in `materials\planted_faults\`, collect the team
   ratings into `data\raw\team_ratings.csv` (raters and conversations in `data\processed\rating_assignment.csv`), then
   re-run NB08, NB09, NB08b and NB12. After the student panel: `panel_ratings.csv`, then NB10 and NB12.
6. **For the reported run:** all sign-offs done, `provisional: false`. The labels disappear only then.

Clear outputs before sharing: `python scripts\clear_outputs.py`. Never share `data\`, `logs\` or `.env`.

## 5. Confidence notes

- The consent rule and the survey column changes are inferences from the export's labels; the form owner should confirm
  them against the live form.
- The pipeline was run end to end on a sandbox copy with the real materials, the real survey export and the dry-run model.
  **It has not been run with real models.** Real replies may expose problems the stand-in cannot (for example evaluators
  answering in an unexpected format, which is retried 3 times and then flagged).
- The call counts in step 4 come from the dry-run test with these materials; the cost depends on the models chosen and on
  reply length, and was not estimated.
- The draft Q1 anchors and wordings B and C are Claude's; using them in the reported run would not match what the team agreed.
