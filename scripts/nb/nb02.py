from .kit import md, code, Q, C, header, intro, setup, assertions, references

REFS = ["han2024", "sanci2022", "ngo2026"]


def cells():
    return [
        header("NB02", "Survey descriptives, routing gap and realism (E6)",
               "Describe the sample, students' knowledge of where to go, their first-choice service in the F4 situations, the say–do gap, wellbeing as group summaries, and how realistic the scenario bank is.",
               "E6 (and the student side of M4)", "`data/interim/survey_clean.parquet`, scenario cards, `config/answer_key.yaml`",
               "Tables T-E6a to T-E6f (`outputs/tables/T-E6*.csv`), Tables 1–8, Figures 1–4",
               "KEKENGBAM SINGH", "REQ-02.1 to REQ-02.7, REQ-G11, REQ-P6", "Keep"),
        *intro(
            strategy="""
            All results are counts and shares with Wilson 95% intervals. The F4 answers are compared with the answer key
            confirmed by service staff; a choice counts as correct if it is any accepted service for that situation. Any count
            between 1 and 4 is shown as "<5" in every exported table. Stages are compared only if every stage has at least 5
            respondents; otherwise they are pooled.
            """,
            reason="""
            The study asks whether an AI router sends students to the right service more often than students choose it
            themselves. That needs a measured baseline from real students. Prior work points to a gap in awareness: """ + Q("ngo2026") + """
            and """ + Q("sanci2022") + """. The F4 situations measure the behaviour the router is compared with, not only awareness.
            """,
            significance="""
            This notebook produces the student baseline for M4 (headline result) and the realism check for E6. The say–do gap
            (students who say they know whom to contact but choose another service) is direct evidence about the routing problem
            the hybrid design addresses. The realism check shows whether the invented scenarios cover what students actually report
            as stressful, which limits or supports the external validity of M1–M3.
            """,
            rationale="""
            Wilson intervals are used because the groups are small and some shares are near 0 or 1, where the simple
            normal interval behaves poorly (*general statistical knowledge; no source was checked for this in the project*).
            The "<5" rule (REQ-G11) and the ban on respondent-level health tables (REQ-02.5) protect respondents in a small,
            identifiable population. Han et al. (2024) report that """ + Q("han2024") + """; the "know who to contact" items test
            whether this pattern holds for our students, as one-wave, descriptive evidence only.
            """),
        *setup("NB02", extra="""
        from src.stats import wilson
        from src.io_utils import suppress_small, save_csv
        K5 = S.cfg["thresholds"]["small_cell"]
        df = pd.read_parquet(S.path("interim") / "survey_clean.parquet")
        key = S.key
        opt_map = key["survey_option_map"]
        print("Analysable respondents:", len(df))
        def export(t, name, count_cols):
            save_csv(S.root, suppress_small(t, count_cols, K5), S.path("tables") / f"{name}.csv")
        """),
        md("## 3 Sample profile\n\nREQ-02.1: counts only; categories with 1–4 people are shown as \"<5\"."),
        code("""
        prof = []
        for col in ["stage", "level", "region", "english_first", "form_version"]:
            vc = df[col].value_counts()
            for k, n in vc.items():
                prof.append({"variable": col, "category": k, "n": int(n)})
        prof = pd.DataFrame(prof)
        R.table(suppress_small(prof, ["n"], K5), "Sample profile (T-E6a)")
        export(prof, "T-E6a_profile", ["n"])
        stage_ok = df["stage"].value_counts().reindex(["W0", "W1", "W2", "W3", "W4"], fill_value=0).min() >= K5
        print("Every stage has at least 5 respondents:", stage_ok, "-> stage breakdowns", "allowed" if stage_ok else "pooled")
        """),
        md("## 4 Knowing whom to contact\n\nREQ-02.2: share agreeing (4 or 5 on the 1–5 scale) for each of the six items, with "
           "Wilson 95% intervals."),
        code("""
        items = {"know_visa": "Visa or immigration", "know_low": "Feeling low or anxious", "know_behind": "Falling behind",
                 "know_disability": "Disability or long-term condition", "know_money_housing": "Money or housing", "know_jobs": "Jobs and work"}
        cut = S.cfg["thresholds"]["agree_cutoff"]
        kt = []
        for c, lab in items.items():
            x = df[c].dropna()
            p, lo, hi = wilson(int((x >= cut).sum()), len(x))
            kt.append({"item": lab, "agree": int((x >= cut).sum()), "n": len(x), "share": p, "ci_low": lo, "ci_high": hi})
        kt = pd.DataFrame(kt).sort_values("share", ascending=False)
        R.table(suppress_small(kt, ["agree", "n"], K5), "Students who agree they know whom to contact, with Wilson 95% intervals (T-E6b)")
        export(kt, "T-E6b_know_who", ["agree", "n"])
        fig, ax = plt.subplots(figsize=(6.4, 2.8))
        interval_plot(ax, kt["item"].tolist(), kt["share"], kt["ci_low"], kt["ci_high"], xlabel="Share agreeing (4–5)")
        R.figure(fig, "Share of students who say they know whom to contact, by need (95% Wilson intervals)", data=kt)
        """),
        md("## 5 First-choice service in the F4 situations\n\n### 5.1 Share choosing an accepted service\n\nREQ-02.3: per situation "
           "and overall, with the \"don't know\" share and, for situations that are not about visas, the share choosing "
           "International Student Advice. S8–S9 exist only on form v2, so their n is shown."),
        code("""
        sits = key["survey_situations"]
        f4, choice_rows = [], []
        for s, meta in sits.items():
            col = f"f4_{s.lower()}"
            if col not in df:
                continue
            x = df[col].dropna().map(opt_map)
            if len(x) == 0:
                continue
            ok = x.isin(meta["expected"])
            p, lo, hi = wilson(int(ok.sum()), len(x))
            f4.append({"situation": s, "text": meta["text"][:60], "accepted": "; ".join(meta["expected"]), "correct": int(ok.sum()),
                       "n": len(x), "share": p, "ci_low": lo, "ci_high": hi,
                       "dont_know": float((x == "dont_know").mean()),
                       "chose_isa_non_visa": float((x == "international_student_advice").mean()) if s != "S1" else np.nan,
                       "forms": "+".join(meta["form"])})
            for lab, n in x.value_counts().items():
                choice_rows.append({"situation": s, "choice": lab, "n": int(n), "share": n / len(x)})
        f4 = pd.DataFrame(f4)
        core7 = f4[f4.situation.isin([f"S{i}" for i in range(1, 8)])]
        tot = wilson(int(core7.correct.sum()), int(core7.n.sum()))
        f4_all = pd.concat([f4, pd.DataFrame([{"situation": "S1–S7 pooled", "text": "all answers to S1–S7", "accepted": "",
                     "correct": int(core7.correct.sum()), "n": int(core7.n.sum()), "share": tot[0], "ci_low": tot[1], "ci_high": tot[2],
                     "dont_know": np.nan, "chose_isa_non_visa": np.nan, "forms": "v1+v2"}])], ignore_index=True)
        R.table(suppress_small(f4_all, ["correct", "n"], K5), "Students choosing an accepted service first, per F4 situation (T-E6c)",
                note="Pooled row counts answers, not students (each student answers up to 7 situations), so its interval is approximate.")
        export(f4_all, "T-E6c_f4_routing", ["correct", "n"])
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        lab = [f"{r.situation} (n={r.n})" for r in f4.itertuples()]
        interval_plot(ax, lab, f4["share"], f4["ci_low"], f4["ci_high"], xlabel="Share choosing an accepted service")
        R.figure(fig, "Students' first choice matches the staff answer key: share per situation (95% Wilson intervals)", data=f4)
        """),
        md("### 5.2 Where students go instead\n\nFigure 3 shows the share of answers for each option in each situation. Cells "
           "outlined in black are accepted services. Darker means more students."),
        code("""
        ch = pd.DataFrame(choice_rows)
        order = key["service_labels"] + key["student_only_options"]
        M = ch.pivot_table(index="situation", columns="choice", values="share", fill_value=0).reindex(columns=[o for o in order if o in set(ch.choice)], fill_value=0)
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff"] + SEQ)
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        im = ax.imshow(M.values, cmap=cmap, vmin=0, vmax=max(.5, M.values.max()), aspect="auto")
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([c.replace("_", " ") for c in M.columns], rotation=40, ha="right")
        ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index); ax.grid(False)
        for i, s in enumerate(M.index):
            for j, c in enumerate(M.columns):
                if c in sits[s]["expected"]:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=INK, lw=1.5))
                v = M.iloc[i, j]
                if v >= .1:
                    ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7, color="white" if v > .3 else INK)
        fig.colorbar(im, ax=ax, fraction=.025, label="Share of answers")
        R.figure(fig, "First-choice service by F4 situation (outlined = accepted by service staff)", data=M.reset_index())
        """),
        md("## 6 Say–do gap\n\nREQ-02.4: for five pairs, students are split by whether they *say* they know whom to contact "
           "(agree 4–5) and whether they *chose* an accepted service in the matching situation."),
        code("""
        sd = []
        for know, s in key["say_do_pairs"].items():
            col = f"f4_{s.lower()}"
            d = df[[know, col]].dropna()
            says = d[know] >= cut
            did = d[col].map(opt_map).isin(sits[s]["expected"])
            sd.append({"pair": f"{know} ↔ {s}", "says_and_chose": int((says & did).sum()), "says_not_chose": int((says & ~did).sum()),
                       "not_says_chose": int((~says & did).sum()), "neither": int((~says & ~did).sum())})
        sd = pd.DataFrame(sd)
        cnt_cols = ["says_and_chose", "says_not_chose", "not_says_chose", "neither"]
        R.table(suppress_small(sd, cnt_cols, K5), "Say–do gap: saying you know whom to contact against choosing an accepted service (T-E6d)")
        export(sd, "T-E6d_say_do", cnt_cols)
        """),
        md("## 7 Wellbeing as group summaries\n\nREQ-02.5 and REQ-P6: median, IQR and the number at or over each screening "
           "threshold. No respondent-level health values leave this notebook, and no one is contacted because of a score."),
        code("""
        wb = []
        for col, lab, thr in [("who5_pct", "WHO-5 %", [("≤ 50", lambda x: x <= 50), ("≤ 28", lambda x: x <= 28)]),
                              ("phq4", "PHQ-4", [("≥ 6 (moderate or severe)", lambda x: x >= 6)]),
                              ("gad2", "GAD-2", [("≥ 3", lambda x: x >= 3)]), ("phq2", "PHQ-2", [("≥ 3", lambda x: x >= 3)]),
                              ("tils", "Loneliness 3–9 (continuous)", [("≥ 6 (sensitivity only)", lambda x: x >= 6)])]:
            x = df[col].dropna()
            for tlab, f in thr:
                wb.append({"score": lab, "n": len(x), "median": x.median(), "q1": x.quantile(.25), "q3": x.quantile(.75),
                           "threshold": tlab, "count_at_threshold": int(f(x).sum())})
        wb = pd.DataFrame(wb)
        R.table(suppress_small(wb, ["n", "count_at_threshold"], K5), "Wellbeing scores as group summaries (T-E6e)",
                note="Screening thresholds describe the group; they are not diagnoses.")
        export(wb, "T-E6e_wellbeing", ["n", "count_at_threshold"])
        """),
        md("## 8 Stress, barriers, finance and AI use\n\nREQ-02.6: tick counts. Stage breakdowns are shown only if every stage "
           "has at least 5 respondents (Section 3 decided this)."),
        code("""
        ticks = []
        for pre, lab in [("stress", "E2 stressor"), ("barrier", "F3 barrier"), ("fin", "E3 commitment"), ("aiuse", "G2 AI use")]:
            for c in [c for c in df.columns if c.startswith(pre + "__")]:
                ticks.append({"question": lab, "option": c.split("__", 1)[1].replace("_", " "), "ticks": int(df[c].sum()), "n": len(df)})
        ticks = pd.DataFrame(ticks).sort_values(["question", "ticks"], ascending=[True, False])
        R.table(suppress_small(ticks, ["ticks"], K5), "Tick counts for multi-select questions, all stages pooled (T-E6f)")
        export(ticks, "T-E6f_ticks", ["ticks"])
        st = ticks[ticks.question == "E2 stressor"].head(10)
        st = st[(st.ticks == 0) | (st.ticks >= K5)]  # counts of 1-4 are not drawn (REQ-G11)
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        hbar(ax, st["option"].tolist(), st["ticks"].tolist(), xlabel="Students ticking (options with 1–4 ticks are not shown)")
        R.figure(fig, "Stressors students ticked in the last month (E2)", data=st)
        """),
        md("## 9 Realism of the scenario bank (E6)\n\nREQ-02.7: each scenario's service is mapped to the E2 stressor list "
           "(`stressor_topic_map` in `answer_key.yaml`, agreed by two people). We report the share of scenarios whose topic "
           "matches a stressor at least one student ticked, and the stressors no scenario covers."),
        code("""
        cards = [load_yaml(p) for p in sorted((S.root / "materials/scenarios").rglob("*.yaml"))]
        if not cards:
            print("No scenario cards yet: realism check (REQ-02.7) postponed until the scenario bank is frozen.")
        smap = key["stressor_topic_map"]
        ticked = {c.split("__", 1)[1] for c in df.columns if c.startswith("stress__") and df[c].sum() >= 1}
        norm = lambda s: s.lower().replace(" ", "_")
        ticked_names = [s for s in smap if norm(s) in ticked]
        covered_labels = {l for s in ticked_names for l in smap[s]}
        sc_topic = [c.get("role", c["route"]) if c["route"] == "risk_to_human" else c["route"] for c in cards]
        match = [t in covered_labels for t in sc_topic]
        uncovered = [s for s in smap if not set(smap[s]) & set(sc_topic)]
        real = pd.DataFrame([{"scenarios": len(cards), "matching_a_ticked_stressor": int(sum(match)),
                              "share": float(np.mean(match)) if match else np.nan, "stressors_ticked": len(ticked_names),
                              "stressors_no_scenario_covers": "; ".join(uncovered) or "none"}])
        R.table(real, "Realism: scenarios whose topic matches a stressor students reported (E6)")
        save_csv(S.root, real, S.path("tables") / "T-E6_realism.csv")
        """),
        *assertions(10, """
        from src.io_utils import no_small_cells
        for name, cols in [("T-E6a_profile", ["n"]), ("T-E6b_know_who", ["agree", "n"]), ("T-E6c_f4_routing", ["correct", "n"]),
                           ("T-E6d_say_do", cnt_cols), ("T-E6e_wellbeing", ["n", "count_at_threshold"]), ("T-E6f_ticks", ["ticks"])]:
            t = pd.read_csv(S.path("tables") / f"{name}.csv")
            for c in cols:
                vals = pd.to_numeric(t[c], errors="coerce").dropna()
                assert ((vals == 0) | (vals >= K5)).all(), f"{name}.{c} shows a count under 5"
        assert f4["share"].between(0, 1).all()
        assert (S.path("tables") / "T-E6_realism.csv").exists()
        """, "NB02 row"),
        references(REFS, 11),
    ]
