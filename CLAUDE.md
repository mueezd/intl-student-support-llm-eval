# Claude Code instructions for this project

Read the full project context before doing anything:

@context.md

The most important rules (details in context.md, section 2):
- Never send survey or student data to any LLM or external service. LLMs get only invented scenario text and public excerpts.
- API keys live only in `.env`. Never print, write or commit them.
- Do not edit `notebooks/*.ipynb`: edit `scripts/nb/nbXX.py`, then run `python scripts/build_notebooks.py NBXX`.
- Do not change frozen files (answer key, keywords, risk wording, retrieval settings, materials) or re-run NB00 without the user's agreement.
- Never invent citations, quotes, numbers or model IDs. References come only from `src/refs.py`, with checked quotes.
- Groups smaller than 5 are never reported.
- After changing `src/`, run `python -m pytest -q tests`. The user is on Windows: activate the venv first (`venv\Scripts\activate`).
