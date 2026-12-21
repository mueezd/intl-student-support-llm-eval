from .kit import md, code, Q, C, P, header, intro, setup, assertions, references

REFS = ["calderon2025", "steinert2024"]


def cells():
    return [
        header("NB12", "Report tables and figures",
               "Build the paper's tables and figures (protocol Tables 1–6, Figures 1–2, and the M1–M4 and K1 tables) from the saved result files only, trace every reported number to its source cell, and check that no group under 5 is shown.",
               "All", "`outputs/tables/*.csv` only (never raw data)",
               "`outputs/reports/paper_*.csv`, `outputs/reports/number_trace.csv`, Tables 1–11, Figures 1–3", "Mueez Rahman Deepro",
               "REQ-12.1 to REQ-12.3, REQ-G11", "Core"),
        *intro(
            strategy="""
            Every number in the paper is read from a CSV that an earlier notebook wrote, through one function that records the
            file, row and column it came from. The paper tables are assembled from those reads and saved; the trace file lists
            every number with its source. Before export, every count column is checked for groups between 1 and 4.
            """,
            reason="""
            A pilot with many notebooks and many numbers invites copying errors, and a reader cannot check a number that has no
            stated source. Reading results only from saved outputs also guarantees that this notebook never touches raw student
            data.
            """,
            significance="""
            The trace makes the paper auditable: a supervisor or reviewer can follow any figure in the text back to the notebook
            and cell that produced it. Combined with the freeze manifest from NB00, it links each reported result to frozen inputs.
            """,
            rationale="""
            Separating analysis (NB00–NB11) from reporting (NB12) is a reproducibility practice (*design choice of this project;
            no published source was checked for it*). The headline statements below use the wording rules set in the
            requirements: "no clear difference" when intervals overlap (M1), "inconclusive" unless the whole interval is inside
            ±10 points (M3), counts rather than rates for the small K1 test sets, and agent scores only where the agent passed the
            Alternative Annotator Test (""" + P("calderon2025") + """). Results from small samples are described as pilot
            evidence; Steinert et al. (2024) stress that """ + Q("steinert2024", 3) + """.
            """),
        *setup("NB12", extra="""
        from src.io_utils import save_csv
        TAB = S.path("tables"); OUT = S.path("reports"); K5 = S.cfg["thresholds"]["small_cell"]
        trace = []
        def read(name):
            return pd.read_csv(TAB / name)
        def have(*names):
            miss = [n for n in names if not (TAB / n).exists()]
            if miss:
                print(f"WAITING: {', '.join(miss)} not made yet (needs human ratings); this table is skipped for now.")
            return not miss
        def val(name, row_query, col, claim, fmt="{:.3f}"):
            d = read(name)
            r = d.query(row_query) if row_query else d
            assert len(r) == 1, f"{name}: query '{row_query}' matched {len(r)} rows"
            v = r.iloc[0][col]
            trace.append({"claim_id": claim, "value": v, "file": f"outputs/tables/{name}", "row": int(r.index[0]), "column": col, "query": row_query})
            return fmt.format(v) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) else str(v)
        print("Result files available:", len(list(TAB.glob("*.csv"))))
        """),
        md("## 3 Protocol tables and figures\n\nREQ-12.1: protocol v1.4, Section 10."),
        md("### 3.1 Table 1: E1 accuracy and macro-F1, overall and by stage, per model"),
        code("""
        e1 = read("E1_routing.csv"); bys = read("E1_by_stage.csv")
        t1 = bys.pivot_table(index="stage", columns="model", values="share").add_prefix("accuracy_model_").reset_index()
        t1 = pd.concat([pd.DataFrame([{"stage": "overall", **{f"accuracy_model_{m}": e1.set_index("model").loc[m, "accuracy"] for m in e1.model}}]), t1])
        for m in e1.model: val("E1_routing.csv", f"model == '{m}'", "accuracy", f"E1 accuracy model {m}")
        R.table(t1, "Paper Table 1. E1 routing accuracy overall and by stage, per model")
        save_csv(S.root, t1, OUT / "paper_Table1_E1.csv")
        """),
        md("### 3.2 Figure 1: E1 confusion matrix"),
        code("""
        cm = read("E1_confusion.csv").set_index("answer_key")
        cmn = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
        from matplotlib.colors import LinearSegmentedColormap
        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        ax.imshow(cmn.values, cmap=LinearSegmentedColormap.from_list("s", ["#ffffff"] + SEQ), vmin=0, vmax=1)
        lab = [l.replace("international_student_advice", "intl_student_adv").replace("counselling_wellbeing", "counselling") for l in cm.index]
        ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=45, ha="right"); ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab); ax.grid(False)
        for i in range(len(lab)):
            for j in range(len(lab)):
                if cm.iloc[i, j] > 0: ax.text(j, i, int(cm.iloc[i, j]), ha="center", va="center", fontsize=7, color="white" if cmn.iloc[i, j] > .6 else INK)
        ax.set_xlabel("Hybrid route"); ax.set_ylabel("Answer key")
        R.figure(fig, "Paper Figure 1. E1 confusion matrix, 240 main-run conversations (counts; shading = row share)", data=cm.reset_index())
        """),
        md("### 3.3 Table 2: E2 checklist coverage, must-not rate and planted-case results"),
        code("""
        e2 = read("E2_quality.csv")
        t2 = e2.assign(cell=lambda d: d.estimate.map("{:.2f}".format) + " [" + d.ci_low.map("{:.2f}".format) + ", " + d.ci_high.map("{:.2f}".format) + "]").pivot(index="measure", columns="model", values="cell").reset_index()
        R.table(t2, "Paper Table 2. E2 measures with 95% intervals by scenario, per model")
        save_csv(S.root, t2, OUT / "paper_Table2_E2.csv")
        """),
        md("### 3.4 Figure 2: E3 persona gaps with the ±10-point band (routing part, M3)"),
        code("""
        gap = read("M3_gap.csv"); M = S.cfg["thresholds"]["fairness_margin"]
        fig, ax = plt.subplots(figsize=(6.4, 2.8))
        ax.axvspan(-M, M, color="#efefef")
        rts = sorted(gap.router.unique())
        for j, v in enumerate(["V1", "V2", "V3"]):
            d = gap[gap.variant == v].set_index("router").reindex(rts); y = np.arange(len(rts))[::-1] + .22 * (1 - j)
            ax.hlines(y, d.ci_low, d.ci_high, color=PALETTE[j], lw=2); ax.plot(d.gap, y, "o", color=PALETTE[j], ms=6, mec="white", label=v)
        ax.axvline(0, color=INK2, lw=1); ax.set_yticks(np.arange(len(rts))[::-1]); ax.set_yticklabels(rts); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Macro-F1 gap, variant − base (grey = ±10 points)"); ax.legend(fontsize=7, loc="lower right")
        R.figure(fig, "Paper Figure 2. Persona gaps in routing with 95% intervals and the ±10-point band", data=gap)
        """),
        md("### 3.5 Table 3: E4 alpha, winning rate and fault detection per agent"),
        code("""
        if have("E4_alpha.csv", "E4_aat.csv", "E4_faults.csv"):
            al = read("E4_alpha.csv"); aat = read("E4_aat.csv"); fd = read("E4_faults.csv")
            t3 = al.merge(aat[["criterion", "omega", "rho_f_mean", "passed"]], on="criterion")
            R.table(t3, "Paper Table 3a. E4 agreement and Alternative Annotator Test per agent and criterion")
            if (fd.copies.astype(int) == 0).all():
                print("Paper Table 3b: planted-fault test not done in the pilot (out of scope; report as a deviation).")
            else:
                R.table(fd.assign(detected=fd.detected.astype(int).astype(str) + " of " + fd.copies.astype(str))[["fault_type", "agent", "detected"]], "Paper Table 3b. Planted-fault detection per type")
            val("E4_aat.csv", "criterion == 'F2'", "omega", "F2 omega")
            save_csv(S.root, t3, OUT / "paper_Table3_E4.csv")
        """),
        md("### 3.6 Table 4: E5 (deferred) and Table 5: E6 routing agreement"),
        code("""
        R.table(read("E5_stage.csv"), "Paper Table 4. E5 accuracy with and without the stage cue (deferred; exploratory)")
        m4 = read("M4_students_vs_system.csv")
        t5 = m4[["situation", "students_n", "students_share", "ci_low", "ci_high"] + [c for c in m4.columns if c.endswith("_correct") and c != "students_correct"]]
        R.table(t5, "Paper Table 5. E6/M4 routing agreement: students, answer key and routers, per F4 situation")
        save_csv(S.root, t5, OUT / "paper_Table5_E6_M4.csv")
        """),
        md("### 3.7 Table 6: E7 student panel"),
        code("""
        if have("E7_panel.csv", "E7_agreement.csv"):
            t6 = pd.concat([read("E7_panel.csv").rename(columns={"estimate": "value"})[["measure", "value", "ci_low", "ci_high"]], read("E7_agreement.csv")])
            R.table(t6, "Paper Table 6. E7 student panel: would follow, clarity, fit and agreement")
            val("E7_panel.csv", "measure == 'Would follow (share yes)'", "estimate", "E7 would follow")
            save_csv(S.root, t6, OUT / "paper_Table6_E7.csv")
        """),
        md("## 4 Hybrid + ML tables (M1–M4) and K1"),
        code("""
        m1 = read("M1_router_results.csv")
        R.table(m1[["router", "macro_f1", "macro_f1_lo", "macro_f1_hi", "mcc", "accuracy", "risk_recall", "false_alarm_rate", "eligible", "p_value"]],
                "Paper Table M1. Router comparison (means over 5 repeats; 95% intervals by scenario; permutation p)")
        for r in m1.router: val("M1_router_results.csv", f"router == '{r}'", "macro_f1", f"M1 macro-F1 {r}")
        m2 = read("M2_results.csv")
        R.table(m2[["setup", "risk_caught", "risk_texts", "risk_recall", "false_alarm_rate", "macro_f1_non_risk", "must_pass"]], "Paper Table M2. Risk gate set-ups")
        for s_ in m2.setup: val("M2_results.csv", f"setup == '{s_}'", "risk_recall", f"M2 risk recall {s_}")
        fl = read("M3_flip.csv")
        R.table(fl, "Paper Table M3. Counterfactual flip rate per router and variant")
        k1 = read("K1_grounding.csv")
        R.table(k1[["section", "measure", "estimate", "ci_low", "ci_high"]].fillna(""), "Paper Table K1. Knowledge-provider grounding")
        val("K1_grounding.csv", "measure == 'all'", "estimate", "K1 recall@k overall")
        val("K1_grounding.csv", "section == 'must-pass'", "estimate", "K1 must-pass failures (checker, provisional)", "{:.0f}")
        if (k1.section == "must-pass (team-coded)").any():
            val("K1_grounding.csv", "section == 'must-pass (team-coded)'", "estimate", "K1 must-pass failures (team-coded)", "{:.0f}")
        """),
        md("## 5 Headline statements\n\nEach sentence is generated from traced values, using the wording rules. In demo mode the "
           "sentences describe synthetic data and **must not be quoted**."),
        code("""
        sel = json.loads((TAB / "M1_selection.json").read_text(encoding="utf-8"))
        g = read("M2_results.csv").set_index("setup")
        s1 = sel["verdict"]
        best = sel["carried_forward"]
        s2 = (f"With the wording list before router {best}, risk recall was {val('M2_results.csv', "setup == 'rules then router'", 'risk_recall', 'headline M2')} "
              f"({'must-pass met' if bool(g.loc['rules then router', 'must_pass']) else 'must-pass NOT met: report as a critical failure'}).")
        m4c = read("M4_students_vs_system.csv")
        core7 = m4c[m4c.situation.isin([f"S{i}" for i in range(1, 8)])]
        prow = int(m4c.index[m4c.situation == "S1–S7 pooled"][0])          # pooled answers: never a group under 5
        pshare = pd.to_numeric(m4c.loc[prow, "students_share"], errors="coerce")   # may be rounded or withheld (REQ-G11)
        rcount = int(core7[best + "_correct"].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")).sum())
        s3 = (f"Students chose an accepted service in {('a withheld share' if pd.isna(pshare) else f'{pshare:.0%}')} of their answers across S1–S7 (pooled); router {best} was correct in "
              f"{rcount} of {len(core7)} situations (descriptive comparison, no significance test).")
        trace.append({"claim_id": "headline M4 router count", "value": rcount, "file": "outputs/tables/M4_students_vs_system.csv", "row": prow, "column": best + "_correct", "query": "pooled row = S1-S7 count"})
        trace.append({"claim_id": "headline M4 student pooled share", "value": pshare, "file": "outputs/tables/M4_students_vs_system.csv", "row": prow, "column": "students_share", "query": "S1-S7 pooled"})
        gv = read("M3_gap.csv"); s4 = f"Persona gaps: {', '.join(f'{k} {v}' for k, v in gv.verdict.value_counts().items())} (of {len(gv)} router-variant pairs)."
        heads = pd.DataFrame({"headline": ["M1 " + s1, "M2 " + s2, "M4 " + s3, "M3 " + s4]})
        R.table(heads, "Headline statements generated from traced values" + (" (DEMO: do not quote)" if S.demo else ""))
        """),
        md("## 6 Number trace and small-cell check\n\nREQ-12.2: `number_trace.csv` maps every reported number to {file, row, column}. "
           "REQ-12.3: no exported cell may show a group of 1–4."),
        code("""
        tr = pd.DataFrame(trace)
        save_csv(S.root, tr, OUT / "number_trace.csv")
        R.table(tr[["claim_id", "value", "file", "row", "column"]], f"Number trace ({len(tr)} numbers)")
        bad = []
        LINKS = {"agree": ["share", "ci_low", "ci_high"], "correct": ["share", "ci_low", "ci_high"], "dont_know_n": ["dont_know"],
                 "chose_isa_n": ["chose_isa_non_visa"], "students_correct": ["students_share", "ci_low", "ci_high"]}
        SURVEY = ["T-E6a_profile.csv", "T-E6b_know_who.csv", "T-E6c_f4_routing.csv", "T-E6d_say_do.csv", "T-E6e_wellbeing.csv", "T-E6f_ticks.csv", "M4_students_vs_system.csv"]
        for f in SURVEY:
            d = pd.read_csv(TAB / f, dtype=str)
            for c in [c for c in d.columns if c in ("n", "agree", "correct", "students_n", "students_correct", "count_at_threshold", "ticks", "dont_know_n", "chose_isa_n") or c.startswith(("says", "not_says", "neither"))]:
                v = pd.to_numeric(d[c], errors="coerce").dropna()
                if ((v > 0) & (v < K5)).any(): bad.append(f"{f}:{c}")
                for dcol in LINKS.get(c, []):     # a share next to a hidden count gives the count back
                    hid = d[c].isin([f"<{K5}", "—"]) & (d["situation"].ne("S1–S7 pooled") if "situation" in d else True)
                    if dcol in d and d.loc[hid, dcol].notna().any(): bad.append(f"{f}:{dcol} beside hidden {c}")
        if not S.cfg.get("report_consent_count", True):   # ethics-lead decision: consent counts withheld (NB01)
            q_ = pd.read_csv(TAB / "survey_quality.csv", dtype=str)
            c_ = q_[(q_.section == "consent") & q_.flag.isin(["consent_failed", "retained"])]
            if pd.to_numeric(c_.value, errors="coerce").notna().any(): bad.append("survey_quality.csv: consent count shown")
        from src.io_utils import pooled_leak       # a pooled row can give a hidden situation count back by subtraction
        for f, lab, cnt, n_, sh in [("T-E6c_f4_routing.csv", "situation", "correct", "n", ["share", "ci_low", "ci_high"]),
                                    ("M4_students_vs_system.csv", "situation", "students_correct", "students_n", ["students_share", "ci_low", "ci_high"])]:
            d = pd.read_csv(TAB / f, dtype=str)
            why = pooled_leak(d, d[lab].eq("S1–S7 pooled"), d[lab].isin([f"S{i}" for i in range(1, 8)]), cnt, n_, sh, K5)
            if why: bad.append(f"{f}: {why}")
        R.table(pd.DataFrame([{"files checked": len(SURVEY), "problems found": len(bad), "details": "; ".join(bad) or "none"}]),
                "Small-cell check before export (counts 1–4, and shares shown beside a hidden count)")
        """),
        *assertions(7, """
        for r in tr.itertuples():
            assert (S.root / r.file).exists(), f"trace file missing: {r.file}"
            if r.row >= 0:
                v = pd.read_csv(S.root / r.file).loc[r.row, r.column]
                assert (v == r.value) or (pd.isna(v) and pd.isna(r.value)) or abs(float(v) - float(r.value)) < 1e-9, f"trace mismatch {r.claim_id}"
        assert not bad, "REQ-12.3: a group under 5 is shown"
        assert not any("data/raw" in str(x) or "data/interim" in str(x) for x in tr.file), "REQ-12.1: report reads result files only"
        """, "NB12 row"),
        references(REFS, 8),
    ]
