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

### 1.8 Model choice (19 Dec 2026, Claude's recommendation from the team's `--list-models` output)

Filled in `config/llm.yaml` (the team can change any line before the first real run; after that, do not):

| Role | Model ID | Settings sent | Why |
|---|---|---|---|
| Model A (`simulator_A`) | `gemini-3.8-flash` | no temperature (Gemini default); thinking level low | Google advises against temperature below 1.0 on Gemini 3 models (looping); free tier exists |
| Model B (`simulator_B`) | `deepseek-flash` | temperature 0; thinking disabled | thinking mode is DeepSeek's default and ignores temperature |
| R3 router (`router_llm`) | `gpt-5.4-mini-2026-03-17` | temperature 0 (if accepted) | dated snapshot, so the version is pinned |
| Evaluators (`evaluator`) | `claude-sonnet-5-5` | no temperature | Claude 5.x returns an error for a non-default temperature |

**Protocol deviation to report:** the protocol says temperature 0 for every role. With these models, Model A and the
evaluators run at their provider default. NB08 writes what was really sent to `outputs/tables/model_settings_sent.csv`
and to the `temperature` field of each log line (empty = not sent). The evaluators' two runs per item already measure
how much their answers vary. `deepseek-flash` is a moving name: on 19 Dec 2026 it served DeepSeek-V4.1-Flash-1214;
record the version again on the day of the run.

Code added for this: `extra_body` under a provider in `config/llm.yaml` (merged into every request; `src/llm.py
deep_merge`), and `send_temperature: false` now works for every provider. Test: `test_extra_body_merged` (28 tests pass).

### 1.9 Timeouts (19 Dec 2026)
A slow Gemini reply stopped NB08 with `TimeoutError`. `src/llm.py _post` now retries timeouts and dropped connections
(up to 5 tries, waiting 4, 8, 16, 32 s), `timeout_s` is 120, and `python scripts/run_all.py --from NB08` resumes from NB08.
Replies already received are in `logs/llm_cache_*.jsonl`, so they are not requested (or paid for) again.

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

## 4. Real run, step by step (updated 19 Dec 2026)

Commands are for Windows, in the project folder, with the virtual environment active:
```bat
cd "E:\AI Workshop\evaluation_of_artificial_intelligence\intl-student-support-llm-eval"
.venv\Scripts\activate
```

### Phase A: keys (do first)
1. The `.env` file has been uploaded to a chat more than once, so treat all four keys as exposed. Delete each one at the
   provider and make a new one: Google AI Studio (API keys), DeepSeek platform (API keys), OpenAI platform (API keys),
   Anthropic Console (API keys; a Console API key starts `sk-ant-api`).
2. Put the new keys in `.env` with Notepad. Never upload `.env` or paste it anywhere.
3. `python scripts\check_keys.py`: every key OK.

### Phase B: code up to date (v3.5)
4. From `intl-student-support-llm-eval_v3.5.zip` copy over your files: `src\llm.py`, `scripts\run_all.py`,
   `scripts\nb\nb08.py`, `tests\test_llm_clients.py`, `REAL_RUN_NOTES.md`, `context.md`, and `config\llm.yaml` (or copy
   just its model lines, `extra_body` blocks, `send_temperature` lines and `timeout_s: 120` into yours).
   Do not copy `config\config.yaml`, `config\freeze_checklist.yaml`, `materials\` or `data\`: yours are newer.
5. `python scripts\build_notebooks.py` then `python -m pytest -q tests`: 29 passed.

### Phase C: the team's sign-offs (people only)
6. In `Pilot_Materials_2026-12-18_final.xlsx`, sheet "Team to fill": Plan Status to Checked (60), Variants "facts unchanged?"
   (60, two people), the writer/checker differences, S04 and S34 message 1 rewritten by a person.
7. Decisions, recorded with a date: one university or a mix of excerpts; the 12-month "out of date" rule; the S40 route;
   HM or MRD as writer of S01, S07, S13, S19, S25, S31.
8. Paste the agreed Q1 anchors into `role_judge-v1.txt` (and the same anchors into wordings B and C).
9. Answer key: service staff confirm it, or the team and supervisor agree to report it as checked against published guidance.
10. The ethics lead confirms the consent rule (33 of 60 kept), that approval came before the first response, and that the
    email column is allowed. Remove any team test responses from the export.
11. The team agrees the models in `config\llm.yaml` and the temperature deviation (Section 1.8).

### Phase D: final materials and freeze
12. Rebuild `real_materials\` from the final workbook (the builder is not in this project yet: ask Claude, uploading the
    workbook only, never the survey).
13. `python scripts\use_real_materials.py` (without `--provisional`). It installs the materials and resets the checklist.
14. The team ticks `config\freeze_checklist.yaml` items 1 to 13 (`done: true`) only where each is really done.
15. `config\config.yaml`: `provisional: false`. `config\llm.yaml`: `dry_run: false`.
16. Put the survey export in `data\raw\` (name starts `Student_Journey_Survey`, ends `.xlsx`).

### Phase E: the model run
17. `python scripts\test_llm.py`: every role [OK]. Fix any role that is not before going on.
18. Decide with the supervisor whether to start with empty caches: move `logs\llm_cache_*.jsonl` to a backup folder
    (recommended, so every reported reply was made after the freeze).
19. Stop the computer sleeping, then `python scripts\run_all.py`. NB04 took about 30 minutes in the provisional run; NB08
    is the long one (several hours at the set rate limits). If it stops, `python scripts\run_all.py --from NB08` resumes from
    the cache. NB09 and NB10 say WAITING: expected.
20. Check `outputs\tables\model_settings_sent.csv` and record the DeepSeek version of the day.

### Phase F: human ratings and the panel
21. `python scripts\make_fault_templates.py`; the team edits the 20 files in `materials\planted_faults\`.
22. Team ratings: raters and conversations are in `data\processed\rating_assignment.csv`; collect answers in
    `data\raw\team_ratings.csv` (columns `conv_id,rater,item,answer`, rater codes R01 to R07, never names).
23. `python scripts\run_all.py NB08 NB09 NB08b NB12`.
24. Student panel: conversations in `data\processed\panel_sample.csv`; export to `data\raw\panel_ratings.csv`; withdrawals in
    `config\panel_withdrawals.csv`. Then `python scripts\run_all.py NB10 NB12`.

### Phase G: when the survey closes (14 Feb 2027)
25. Replace the export in `data\raw\` with the final one and run `python scripts\run_all.py NB01 NB02 NB07 NB12`.
26. Before sharing anything: `python scripts\clear_outputs.py`. Never share `data\`, `logs\` or `.env`.
    Outputs carry no PROVISIONAL or DRY RUN label only when every sign-off is done.

## 5. Confidence notes

- The consent rule and the survey column changes are inferences from the export's labels; the form owner should confirm
  them against the live form.
- The pipeline was run end to end on a sandbox copy with the real materials, the real survey export and the dry-run model.
  **It has not been run with real models.** Real replies may expose problems the stand-in cannot (for example evaluators
  answering in an unexpected format, which is retried 3 times and then flagged).
- The call counts in step 4 come from the dry-run test with these materials; the cost depends on the models chosen and on
  reply length, and was not estimated.
- The draft Q1 anchors and wordings B and C are Claude's; using them in the reported run would not match what the team agreed.
