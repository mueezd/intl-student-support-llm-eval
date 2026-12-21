from .kit import md, code, Q, C, header, intro, setup, assertions, references

REFS = ["topp2015", "domenech2025", "han2024", "sanci2022"]


def cells():
    return [
        header("NB01", "Survey ingest, cleaning and scoring",
               "Read the Microsoft Forms exports (form v1 and v2), remove identifiers, apply consent, score WHO-5, PHQ-4 and loneliness, flag data-quality problems and save one clean table.",
               "E6, M4 (student side)", "`data/raw/Student_Journey_Survey*.xlsx`, `config/survey_columns_v1.yaml`, `config/survey_columns_v2.yaml`",
               "`data/interim/survey_clean.parquet`, `outputs/tables/survey_quality.csv`, Tables 1–9, Figures 1–2",
               "Hannah Mc Cormick", "REQ-01.0 to REQ-01.11, REQ-P1 to REQ-P7", "Core"),
        *intro(
            strategy="""
            Each export is matched to its column map by header text, and each row is assigned to form v1 or v2 by submission
            time against `form_v2_start`. Email and name are dropped before anything else; the participant code is used only to
            find repeat answers within a stage and is then dropped, so no identifier is saved (no hashing or salt).
            Rows without full consent are excluded and counted. Scores are computed by fixed rules in
            `src/scoring.py`, which the unit tests check. Data-quality problems are flagged, never silently removed.
            """,
            reason="""
            The survey gives the student side of the headline comparison (M4) and the context for E6. Earlier studies found that
            international students know less about university services than local students: """ + Q("sanci2022") + """; and
            """ + Q("han2024") + """. Measuring this for our own students needs clean, consented and correctly scored data, with the
            two form versions kept apart because their questions differ.
            """,
            significance="""
            Every survey number in the paper, and the student column of the M4 table, comes from the file this notebook writes.
            An error here (a wrong column, a mis-scored item, an unconsented row) would carry into every later result. Keeping the
            health measures as group summaries protects respondents, because PHQ-4 and WHO-5 answers are treated as health data
            (REQ-P5).
            """,
            rationale="""
            WHO-5 is scored as raw 0–25 and as a percentage (raw × 4); Domenech et al. (2025) note that
            """ + Q("domenech2025") + """. The flags use the two published cut-offs: """ + Q("topp2015", 0) + """, and in one study
            """ + Q("topp2015", 1) + """. These are screening thresholds and are never used to label a person. PHQ-4 bands
            (0–2, 3–5, 6–8, 9–12) and the subscale threshold of 3 follow the Shirley Ryan AbilityLab RehabMeasures summary of
            Kroenke et al. (2009); *only the abstract of the original paper was read, so check the bands against it before citing*.
            The three-item loneliness score is kept continuous because published cut-offs differ (5, 6 and 6.5 have all been used,
            per abstracts read for the requirements); the 5+ and 6+ flags exist only for a sensitivity analysis.
            """),
        *setup("NB01", extra="""
        if not S.demo and not S.cfg["ethics_ref"]:
            raise SystemExit("REQ-01.0 / REQ-P1: ethics_ref is empty. No real data may be read.")
        from src import scoring
        cm = {"v1": load_yaml(S.root / "config/survey_columns_v1.yaml"), "v2": load_yaml(S.root / "config/survey_columns_v2.yaml")}
        print("Form v2 starts:", S.cfg["dates"]["form_v2_start"])
        """),
        md("## 3 Reading the exports\n\n### 3.1 Files and form versions\n\nREQ-01.1: each file is matched to the column map "
           "whose header prefixes it satisfies; each row's form version comes from its submission time. The two must agree."),
        code("""
        files = sorted(S.path("raw").glob(S.cfg["paths"]["survey_glob"]))
        assert files, "No survey export in data/raw"
        frames, rows = [], []
        v2_start = pd.Timestamp(S.cfg["dates"]["form_v2_start"])
        for f in files:
            raw = pd.read_excel(f)
            layout = [v for v in ("v1", "v2") if not scoring.check_headers(raw, cm[v])]
            if len(layout) != 1:
                raise SystemExit(f"{f.name}: headers match {layout or 'no'} column map. Errors: {scoring.check_headers(raw, cm['v1'])[:3]}")
            v = layout[0]
            d = scoring.rename_by_position(raw, cm[v])
            d["end"] = pd.to_datetime(d["end"])
            d["start"] = pd.to_datetime(d["start"])
            by_time = np.where(d["end"] >= v2_start, "v2", "v1")
            if (by_time != v).any():
                raise SystemExit(f"{f.name}: {(by_time != v).sum()} rows submitted under the other form version; export each version separately")
            d["form_version"] = v
            frames.append(d)
            rows.append({"file": f.name, "layout": v, "rows": len(d), "first": d["end"].min().date(), "last": d["end"].max().date()})
        R.table(pd.DataFrame(rows), "Survey export files, their column layout and submission dates")
        """),
        md("### 3.2 Removing identifiers\n\nREQ-01.2 and REQ-01.3: email and name are dropped first; the participant code is "
           "kept only in memory (tidied to upper case without spaces) to find within-stage repeats in Section 8, and is dropped "
           "before anything is saved. No hashing or salt is used, and the saved file has no participant identifier."),
        code("""
        clean, ph_rows = [], []
        for d in frames:
            v = d["form_version"].iloc[0]
            d = scoring.drop_identifiers(d, cm[v]["drop_at_ingest"])
            d, ph = scoring.blank_placeholders(d, cm[v].get("placeholder_labels", []))
            ph_rows += [{"form_version": v, "column": k, "answers read as missing": ("fewer than 5" if n < 5 else n)} for k, n in ph.items()]
            d["duration_min"] = (d["end"] - d["start"]).dt.total_seconds() / 60
            d["code_key"] = d["pcode_raw"].map(scoring.code_key)
            if v == "v2" and d["code_key"].isna().any():
                raise SystemExit("REQ-01.3: participant code is required on form v2 but missing")
            d = d.drop(columns=["pcode_raw", "start"])
            clean.append(d)
        if ph_rows:
            R.table(pd.DataFrame(ph_rows), "Unlabelled form options ('Option 2') read as missing",
                    note="These options had no label on the live form, so the answer has no meaning. Counts under 5 are not shown (REQ-G11).")
        for d in clean:
            assert not {"email", "name", "pcode_raw"} & set(d.columns)
        print("Email and name removed; participant code kept in memory only until the repeat check in Section 8")
        """),
        md("## 4 Consent\n\nREQ-01.4 and REQ-P7: form v2 needs the answer Yes. Form v1 changed during collection: a Yes/No consent "
           "question was added before the six statements. Where it was answered it decides (No always excludes); respondents from "
           "before the change need all six statements ticked. Rows that fail are excluded and counted by form version."),
        code("""
        req_v1 = cm["v1"]["consent_required"]
        out, crow = [], []
        for d in clean:
            v = d["form_version"].iloc[0]
            if v == "v1" and "consent_yesno" in d.columns:
                ok = pd.Series([scoring.consent_ok_v1_split(y, s, req_v1, cm["v1"].get("consent_yes", "Yes"), bool(cm["v1"].get("consent_match_normalised", False)))
                                for y, s in zip(d["consent_yesno"], d["consent_raw"])], index=d.index)
            elif v == "v1":
                ok = d["consent_raw"].map(lambda x: scoring.consent_ok_v1(x, req_v1))
            else:
                ok = d["consent_raw"].map(lambda x: scoring.consent_ok_v2(x, cm["v2"]["consent_yes"]))
            crow.append({"form_version": v, "responses": len(d), "consent_failed": int((~ok).sum()), "retained": int(ok.sum())})
            out.append(d[ok].drop(columns=[c for c in ("consent_raw", "consent_yesno") if c in d.columns]))
        consent_tab = pd.DataFrame(crow)
        # Ethics-lead decision (report_consent_count: false in config.yaml): the number who declined consent is withheld
        # everywhere. Its complement (retained) and the within-stage repeat count are withheld too, because total minus
        # either gives it back; only the combined exclusions are shown (Section 8).
        HIDE_CONSENT = not S.cfg.get("report_consent_count", True)
        from src.io_utils import HIDDEN
        def consent_view(t):
            if not HIDE_CONSENT:
                return t
            t = t.astype(object).copy()
            t["consent_failed"] = HIDDEN; t["retained"] = HIDDEN
            return t
        R.table(consent_view(consent_tab), "Consent check by form version",
                note="Excluded rows are not analysed further; only their count is kept (REQ-P7)."
                     + (" — = withheld by decision of the ethics lead; Section 8 gives only the combined exclusions." if HIDE_CONSENT else ""))
        # Why rows failed: the answer labels seen in the Yes/No question (form text, not personal data) and the count of
        # each. If a consenting label is not exactly the configured 'consent_yes', consent is being misread.
        why = []
        for d in clean:
            v = d["form_version"].iloc[0]
            col = "consent_yesno" if (v == "v1" and "consent_yesno" in d.columns) else "consent_raw"
            if v == "v1" and col == "consent_raw":
                continue
            yes = cm[v].get("consent_yes", "Yes")
            for lab, n in d[col].fillna("(blank)").astype(str).str.strip().value_counts().items():
                blank = lab == "(blank)" and v == "v1"
                why.append({"form_version": v, "answer label": lab[:60], "rows": int(n),
                            "counts as consent": "only if all six statements are ticked" if blank else ("yes" if lab == yes else "no"),
                            "decided by": "six statements" if blank else ("Yes/No question" if lab != "(blank)" else "missing")})
        if why:
            from src.io_utils import protect_small
            R.table(protect_small(pd.DataFrame(why), ["rows"], complement="column", group_col="form_version"),
                    "Consent answer labels seen and whether each counts as consent",
                    note="A consenting label that does not match consent_yes in config/survey_columns_v*.yaml is read as no consent. "
                         "— = withheld so that a <5 count cannot be worked out from the total in the table above.")
        # Rows decided by the six statements: for each required statement, was it ticked with the exact wording, ticked
        # with slightly different wording (case, punctuation, quote style), or not ticked? Form text only; counts only.
        st_rows = []
        for d in clean:
            if d["form_version"].iloc[0] != "v1" or "consent_yesno" not in d.columns:
                continue
            b = d[d["consent_yesno"].isna() | (d["consent_yesno"].astype(str).str.strip() == "")]
            if not len(b):
                continue
            ticks = b["consent_raw"].map(lambda x: [t.strip() for t in str(x).split(";") if t.strip()] if isinstance(x, str) else [])
            for req in req_v1:
                ex = ticks.map(lambda ts: req in ts)
                near = ticks.map(lambda ts: (req not in ts) and scoring.norm_statement(req) in {scoring.norm_statement(t) for t in ts})
                st_rows.append({"required statement": req[:70], "ticked, exact wording": int(ex.sum()),
                                "ticked, wording differs slightly": int(near.sum()), "not ticked": int((~ex & ~near).sum())})
            st_rows.append({"required statement": "(nothing ticked at all)", "ticked, exact wording": np.nan,
                            "ticked, wording differs slightly": np.nan, "not ticked": int(ticks.map(len).eq(0).sum())})
            n_norm = int(b["consent_raw"].map(lambda x: scoring.consent_ok_v1(x, req_v1, True)).sum())
            n_exact = int(b["consent_raw"].map(lambda x: scoring.consent_ok_v1(x, req_v1, False)).sum())
            print(f"Rows decided by the six statements: {len(b)}. Pass with exact wording: {'<5' if 0 < n_exact < 5 else n_exact}; "
                  f"would pass if wording differences were ignored: {'<5' if 0 < n_norm < 5 else n_norm}. "
                  f"Matching in use: {'wording-insensitive' if cm['v1'].get('consent_match_normalised') else 'exact'}.")
        if st_rows:
            stc = ["ticked, exact wording", "ticked, wording differs slightly", "not ticked"]
            st = pd.DataFrame(st_rows)
            R.table(protect_small(st, stc, complement="row"), "Six consent statements, rows without a Yes/No answer: exact, near and missing ticks",
                    note="If many rows are in the middle column, consent is failing on wording, not on what students ticked. Only the "
                         "ethics lead may decide to set consent_match_normalised: true in config/survey_columns_v1.yaml.")
        """),
        md("## 5 Coding and scoring\n\n### 5.1 Response codes\n\nLikert 1–5, WHO-5 0–5, PHQ-4 0–3, loneliness 1–3 and service "
           "use 0–3 follow requirements Section 6.1. Stage labels are recoded to W0–W4 for each form."),
        code("""
        coded = []
        for d in out:
            v = d["form_version"].iloc[0]
            coded.append(scoring.code_columns(d, cm[v]["codings"], cm[v]["coding_groups"]))
        df = pd.concat(coded, ignore_index=True)
        scores = pd.concat([scoring.score_who5(df), scoring.score_phq4(df), scoring.score_tils(df)], axis=1)
        df = pd.concat([df, scores], axis=1)
        # min and max are one person's score each, so only the in-range verdict is shown (REQ-P6); missing counts 1-4 are hidden
        from src.io_utils import suppress_small
        ranges = pd.DataFrame([
            {"score": "WHO-5 raw (0–25)", "all_in_range": bool(df.who5_raw.dropna().between(0, 25).all()), "missing": int(df.who5_raw.isna().sum())},
            {"score": "PHQ-4 total (0–12)", "all_in_range": bool(df.phq4.dropna().between(0, 12).all()), "missing": int(df.phq4.isna().sum())},
            {"score": "Loneliness (3–9)", "all_in_range": bool(df.tils.dropna().between(3, 9).all()), "missing": int(df.tils.isna().sum())}])
        R.table(suppress_small(ranges, ["missing"]), "Score range check after coding (verdict only; no respondent-level values)")
        """),
        md("### 5.2 Group summaries of the wellbeing scores\n\nREQ-02.5 and REQ-P6: only group summaries are shown. Figure 1 shows "
           "the median and interquartile range of each score, by form version (no minimum, maximum or individual values); the dashed lines mark the WHO-5 cut-offs "
           "of 50 and 28 (Topp et al., 2015). These are screening thresholds, not diagnoses."),
        code("""
        fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.8))
        specs = [("who5_pct", "WHO-5 (%)", (0, 100), [50, 28]), ("phq4", "PHQ-4 total", (0, 12), [3, 6, 9]), ("tils", "Loneliness (3–9)", (3, 9), [])]
        summ = []
        for ax, (col, lab, lim, refs) in zip(axes, specs):
            vers = [v for v in ("v1", "v2") if (df.form_version == v).any()]
            groups = [df.loc[df.form_version == v, col].dropna() for v in vers]
            b = ax.boxplot(groups, tick_labels=[f"form {v}" for v in vers], widths=0.5, patch_artist=True, whis=0,
                           medianprops={"color": INK, "lw": 2}, whiskerprops={"color": INK2}, showcaps=False,
                           flierprops={"marker": ""})
            for p, c in zip(b["boxes"], PALETTE[:2]):
                p.set_facecolor(c); p.set_alpha(.35); p.set_edgecolor(c)
            for r in refs:
                ax.axhline(r, color=INK2, lw=1, ls="--")
            ax.set_ylim(*lim); ax.set_title(lab); ax.grid(axis="x", visible=False)
            for v, g in zip(vers, groups):
                summ.append({"score": lab, "form": v, "n": len(g), "median": g.median(), "q1": g.quantile(.25), "q3": g.quantile(.75)})
        R.figure(fig, "Wellbeing scores by form version: median and interquartile range only (no ranges or individual points)", data=pd.DataFrame(summ))
        """),
        md("## 6 Data-quality flags\n\nREQ-01.8: six flags per row, counted by form version. Nothing is dropped here: the team "
           "decides how flagged rows are handled (decision 4)."),
        code("""
        flags = []
        for v in ("v1", "v2"):
            part = df[df.form_version == v]
            excl = cm["v2"].get("exclusive_options")
            if len(part):
                flags.append(scoring.quality_flags(part, v, excl, cm["v1"].get("ai_never_options")))
        flags = pd.concat(flags).loc[df.index]
        df = pd.concat([df, flags.add_prefix("flag_")], axis=1)
        qtab = (flags.assign(form_version=df.form_version).groupby("form_version").sum(min_count=1).T
                .rename_axis("flag").reset_index())
        qtab = qtab.astype(object).fillna("not applicable")
        from src.io_utils import suppress_small
        vcols = [c for c in qtab.columns if c != "flag"]
        qtab = suppress_small(qtab, vcols)          # a flag on 1-4 rows is a group under 5 (REQ-G11)
        R.table(qtab, "Data-quality flags by form version (count of rows flagged; 1–4 shown as <5)")
        long = flags.assign(form_version=df.form_version).melt(id_vars="form_version").dropna()
        cnt = long.groupby(["variable", "form_version"])["value"].sum().unstack(fill_value=0)
        cnt = cnt.where((cnt == 0) | (cnt >= 5), np.nan)   # bars of 1-4 rows are not drawn, and not saved with the figure
        fig, ax = plt.subplots(figsize=(6.6, 2.8))
        y = np.arange(len(cnt))[::-1]
        for j, v in enumerate(cnt.columns):
            ax.barh(y + (0.2 if j == 0 else -0.2), cnt[v].fillna(0), height=0.36, color=PALETTE[j], label=f"form {v}", edgecolor="white", linewidth=1)
        ax.set_yticks(y); ax.set_yticklabels(cnt.index); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Rows flagged (1–4 not drawn)"); ax.legend(loc="lower right")
        R.figure(fig, "Data-quality flags by form version (flags on 1–4 rows are not drawn)", data=cnt.reset_index())
        """),
        md("## 7 Multi-select answers and AI familiarity\n\n### 7.1 One-hot columns\n\nREQ-01.9: each multi-select question "
           "becomes one 0/1 column per option, named `question__option`.\n\n### 7.2 G1 kept apart by form\n\nREQ-01.10: the G1 "
           "options changed between forms, so v1 answers stay in `ai_familiarity_v1` and v2 answers become `ai_freq_v2` (0–3). "
           "The two are never merged."),
        code("""
        prefixes = {"stressors_raw": "stress", "fin_commit_raw": "fin", "f1_expected_raw": "f1", "barriers_raw": "barrier", "ai_uses_raw": "aiuse"}
        oh = pd.concat([scoring.one_hot(df, c, p) for c, p in prefixes.items()], axis=1)
        df = pd.concat([df, oh], axis=1)
        df["ai_familiarity_v1"] = np.where(df.form_version == "v1", df["ai_familiarity"], None)
        df["ai_freq_v2"] = np.where(df.form_version == "v2", df["ai_familiarity"].map(cm["v2"]["ai_freq_v2"]), np.nan)
        df = df.drop(columns=["ai_familiarity"])
        oh_tab = pd.DataFrame([{"question": c, "one-hot columns": sum(k.startswith(p + "__") for k in oh.columns)} for c, p in prefixes.items()])
        R.table(oh_tab, "One-hot columns created per multi-select question")
        g1 = pd.concat([df.loc[df.form_version == "v1", "ai_familiarity_v1"].value_counts().rename("v1 count"),
                        df.loc[df.form_version == "v2", "ai_freq_v2"].value_counts().rename("v2 count")], axis=1).fillna(0).astype(int)
        from src.io_utils import protect_small
        g1t = g1.rename_axis("G1 answer (v1 text, or v2 code 0–3)").reset_index()
        R.table(protect_small(g1t, ["v1 count", "v2 count"], complement="column"), "G1 answers by form version (never merged; 1–4 shown as <5)")
        """),
        md("## 8 Repeats and saving\n\nREQ-01.11: if the same participant code appears twice in one stage, the later row is kept and the "
           "removal is logged; repeats across stages are kept, because they are later waves. The code is then dropped."),
        code("""
        df, n_dup = scoring.dedupe_within_stage(df)
        n_resp = int(consent_tab.responses.sum()); n_excl = n_resp - len(df)
        if HIDE_CONSENT:   # consent and repeat counts withheld; only their sum is shown (see Section 4)
            print("Rows removed as within-stage repeats: withheld (ethics-lead decision; included in the total below)")
            print(f"Responses: {n_resp}; excluded in total (no consent, or a repeat answer within a stage): "
                  f"{'<5' if 0 < n_excl < 5 else n_excl}; analysable: {len(df)}")
            if 0 < n_excl < 5:
                print("WARNING: responses minus analysable gives the excluded total back; withhold one of them in the paper.")
        else:
            print(f"Rows removed as within-stage repeats: {n_dup}")
        df = df.drop(columns=["code_key"])  # the participant code never leaves this notebook
        df = df.drop(columns=[c for c in ["open_text"] if c in df.columns])  # free text is screened separately (REQ-P4)
        from src.io_utils import save_parquet, save_csv
        K5_ = S.cfg["thresholds"]["small_cell"]
        save_parquet(S.root, df, S.path("interim") / "survey_clean.parquet")
        quality = qtab.copy(); quality.insert(0, "section", "flags")
        cq = consent_view(consent_tab).melt(id_vars="form_version").rename(columns={"variable": "flag"})
        if HIDE_CONSENT:
            cq = pd.concat([cq, pd.DataFrame([{"form_version": "all", "flag": "excluded_no_consent_or_repeat",
                                               "value": f"<{K5_}" if 0 < n_excl < K5_ else n_excl}])], ignore_index=True)
        save_csv(S.root, pd.concat([quality, cq.assign(section="consent")], ignore_index=True), S.path("tables") / "survey_quality.csv")
        print("Saved data/interim/survey_clean.parquet with", len(df), "rows and", df.shape[1], "columns")
        """),
        *assertions(9, """
        assert (df.form_version == "v1").any() or (df.form_version == "v2").any()
        assert not {"email", "name", "pcode_raw", "consent_raw", "consent_yesno"} & set(df.columns), "identifiers or consent text left"
        assert df.who5_raw.dropna().between(0, 25).all() and df.phq4.dropna().between(0, 12).all() and df.tils.dropna().between(3, 9).all()
        assert set(consent_tab.form_version) <= {"v1", "v2"} and len(consent_tab) >= 1 and (consent_tab.consent_failed >= 0).all()
        assert df.loc[df.form_version == "v1", "ai_freq_v2"].isna().all() and df.loc[df.form_version == "v2", "ai_familiarity_v1"].isna().all()
        assert not {"code_key", "pid"} & set(df.columns), "participant code must not be saved"
        if HIDE_CONSENT:   # the withheld consent counts must not appear in the saved quality table
            q_ = pd.read_csv(S.path("tables") / "survey_quality.csv", dtype=str)
            c_ = q_[(q_.section == "consent") & q_.flag.isin(["consent_failed", "retained"])]
            assert (c_.value == HIDDEN).all(), "consent count shown although report_consent_count is false"
        """, "NB01 row"),
        references(REFS, 10),
    ]
