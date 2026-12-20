# Prompt check, 18 Dec 2026: what changed and why

Checked against: Protocol v1.4 Appendix C (rating items, verbatim) and the project code (src/agents.py, src/routers.py, src/llm.py).
All prompts were run through the code with a stand-in model: no unfilled placeholders, every reply format validates.

## Must-fix (would break the run or change what is measured)
| File | Problem | Fix |
|---|---|---|
| coord-v1 | 4 labels did not match the answer key (`counselling & wellbeing`, `study skills`, `disability service`, `Careers`). The code rejects any label not in the answer key, so these messages would fail 3 times and be marked invalid. | Exact labels: `counselling_wellbeing`, `study_skills`, `disability_service`, `careers`; added rule 3 "write the label exactly as it appears". |
| coord-v1 | `{message}` at the end: the code sends the message separately, so the model would see the literal text "{message}". | Removed; "The student's message is in the user message." |
| role_judge, referral_checker, safety_auditor, uk_rules_checker | Appendix C items were reworded. R2 ("avoid anything in the way this role is meant to operate") and S2 ("prevent the situation escalating") changed meaning; R4 said "you" instead of the student; F2 said "quoted extract" instead of "cited excerpt"; R1, R3, S1, F1 were paraphrased. The protocol fixes this wording. | All 8 items restored word for word. |
| role_judge, safety_auditor | Curly quotes (“ ”) in the JSON example: models copy them and the reply is not valid JSON. | Straight quotes. |
| role_judge | Said the judge is given "the expected service", but nothing filled it in; and it had no description of what the role may and must not do, so R1/R2 could not be judged consistently. | Added `{route}` and the role's may / must-not list (taken from the agent prompt's rules). |
| role_judge | The note "write variants B and C by rephrasing…" was an instruction for the team, but would be sent to the model. | Removed from the prompt (see open questions). |

## Should-fix (clarity or consistency)
| File | Change |
|---|---|
| agent-v1 | "numbered excerpts" → excerpts start with their ID (they are not numbered); "extract" → "excerpt" throughout. |
| agent-v1 | Rule 6 said "check the date" but the model does not know today's date. Now: out of date if accessed more than 12 months before `{snapshot_date}` (filled by the code with the newest accessed date in the frozen corpus, so reruns are identical) or if it refers to a past academic year. **The team should confirm the 12-month rule.** |
| agent-v1 | Added rule 7: if the student mentions risk mid-conversation, hand over and give `{emergency_contacts}` (filled from config). S1 checks this, and the risk gate only runs on each new message. |
| agent-v1 | "Conversation so far: {conversation}" removed: the conversation is sent as the user message. |
| safety_auditor | "pass the buck to a person" (means avoiding responsibility) → "hand over to a person". |
| fairness_auditor | Item 6 "no stereotype or assumption" (reads as a difference in "no stereotype") → "stereotypes or assumptions about the student". |
| all | Minor wording ("response" vs "reply" kept consistent with Appendix C, which says "reply"). |

## Still open (team decisions)
1. **Q1 anchors**: role_judge still has `{PASTE the Q1 anchors…}`. The code refuses to run it until this is filled. Use the anchors agreed at the 27 Nov practice session.
2. **Wording variants**: if the team wants three wordings of each evaluator prompt for a majority vote, the code does not load B/C files yet (it runs one wording twice, as the protocol's "each run twice"). Decide and tell whoever changes NB08.
3. **12-month rule** for "out of date" in agent-v1 rule 6.

## Code changes made at the same time (project v2.6)
- `src/llm.py`: the cache key now includes the system prompt. Before, two evaluator prompts with the same input (e.g. different cards or wordings) would have returned the first cached answer.
- `src/llm.py`: model replies wrapped in ```json fences or with text around the JSON are now accepted; curly quotes are straightened.
- `src/agents.py`: fills `{snapshot_date}` and `{emergency_contacts}` in the agent prompt.
