# intl-student-support-llm-eval

Notebooks for the pilot **"An evaluation into the suitability of LLM-based support for international students"**, Hybrid + ML design.

- Protocol: *Pilot Experimental Process* v1.4 (Section 14, including K1)
- Requirements: *Notebook Implementation Requirements* v2.1 (REQ IDs are cited in every notebook)
- Team: Mueez Rahman Deepro, Sumanth Madara, Prem Bharath Yeluri, KEKENGBAM SINGH, Allwyn Jose, Md Shamim Mia, Hannah Mc Cormick


## Quick start

```bash
pip install -r requirements.txt
python -m ipykernel install --user --name python3
python scripts/run_all.py          
python scripts/clear_outputs.py    
```

The notebooks in this package were, so you can read the tables and figures straight away
(the figures are also in `outputs/figures/` as 300-dpi PNG with CSV data). Clear the outputs before committing.

To edit a notebook's text or code, edit `scripts/nb/nbXX.py` and run `python scripts/build_notebooks.py NBXX`.
The `.ipynb` files are generated from these scripts, so changes made directly in Jupyter are overwritten by the next build.


## What is real code and what is a stand-in

| Part | In this build | Before real use |
|---|---|---|
| Survey ingest and scoring, splits, metrics, bootstrap, Wilson, permutation test, Alternative Annotator Test, Krippendorff's alpha, BM25, claim splitting, sampling, number trace | Real code, unit-tested | Check the Alternative Annotator Test against the authors' released code (REQ-09.2) |
| R1 router | TF-IDF + logistic regression **fallback** (model downloads blocked in the build environment) | Install `sentence-transformers`, set `models.r1_embedding`; the code switches automatically |
| R2 router | TF-IDF character n-grams + LinearSVC **fallback** | Add the fine-tuned encoder in `src/routers.py` (`EncoderRouter`) |
| R3 router | **Mock** in demo; real mode calls the provider set for `router_llm` (`src/llm.py make_client`) | Keys in `.env`, model ID in `config/llm.yaml`, then `python scripts/test_llm.py` |
| Service agents, evaluator agents | **Mock** in demo; real mode uses `src/agents.py` (tested offline and with the dry-run model, not yet with real models) | Keys, model IDs, then `python scripts/test_llm.py` |
| Team ratings, panel ratings, planted-fault detection | **Simulated** by `make_demo_data.py --stage post` | Real exports in `data/raw/` |
| Survey option labels in `config/survey_columns_v1.yaml` | Checked against the 18 Dec export (65 columns, split consent) | Confirm against the live form |
| `survey_columns_v2.yaml` | **Draft** layout | Rewrite from a test export the day the form changes |

## Switching to real mode

### Survey only (NB00–NB02)

To analyse the survey before the materials are frozen, set `scope: survey_only`. Only NB00, NB01 and NB02 run.

1. Ethics approval in place; put its reference in `config.ethics_ref` (NB01 stops if it is empty).
2. `python scripts/clean_demo.py` removes every demo file (your own files in `data/raw` are kept).
3. Copy the Microsoft Forms export into `data/raw/`. Its name must start with `Student_Journey_Survey` and end in `.xlsx`.
4. Copy `.env.example` to `.env` (API keys only; no salt is needed: participant codes are used only inside NB01 and never saved).
5. In `config/config.yaml`: `mode: real`, `scope: survey_only`. Keep `form_v2_start` after your last v1 response.
6. `python scripts/run_all.py`

Keep the project on university-approved storage (REQ-P2). Results stay in `outputs/`, which git ignores.

### The full pilot

See "Real run" below: `scripts/use_real_materials.py` installs the team's materials from `real_materials/`.

`make_demo_data.py` refuses to run in real mode.


## Connecting the LLMs

Everything you set by hand is in **`config/llm.yaml`** (instructions at the top of that file); keys go in `.env`.
Five providers are supported (`src/llm.py`): `gemini`, `deepseek`, `openai`, `anthropic`, `kimi`. Model A and Model B must be
different families, and the evaluators a third; `scripts/test_llm.py` warns if they are not.

1. Copy `.env.example` to `.env` and put each key there (never in a notebook, a config file or a chat).
   `python scripts/check_keys.py` then checks each key is accepted (free; no model call).
2. In `config/llm.yaml` choose a provider for each role.
3. `python scripts/test_llm.py --list-models` prints the model IDs each key can use. Copy one into `model:` per role and fill `chosen_on:`.
4. Set `requests_per_minute` to your account's limit (Gemini free tier is low).
5. `python scripts/test_llm.py` lists any setting still to fix, then sends one invented message through every role. All should say [OK].
6. Set `mode: real` in `config/config.yaml`. In demo mode the llm.yaml model IDs are ignored and the mocks are used.

Send only invented scenario text and official excerpts: on Google's free tier, prompts may be used to improve Google's products.
Every call is cached in `logs/` by prompt version, model ID and input, so a rerun does not pay twice.

## Repository layout

```text
config/      settings, column maps, answer key, keyword and risk lists, retrieval settings, freeze checklist
materials/   scenario cards (core, routing-only), excerpt corpus, K1 test sets, prompts      [demo content generated]
notebooks/   NB00–NB12 (generated from scripts/nb/)
scripts/     build_notebooks.py, run_all.py, check_keys.py, test_llm.py, use_real_materials.py, make_fault_templates.py,
             clear_outputs.py, make_demo_data.py, clean_demo.py, nb/ (notebook sources)
real_materials/  the team's materials and config, installed by use_real_materials.py
src/         shared code (scoring, routers, llm, agents, retrieval, kp, stats, metrics, sampling, evaluators, report, refs)
tests/       pytest with synthetic fixtures (requirements Section 11)
data/ logs/ outputs/   ignored by git
```

## Citations

All citations in the notebooks come from `src/refs.py`. Each entry records whether the quoted passage was checked in
the full text or only in the abstract, and quotes are exact. No page numbers are given.
