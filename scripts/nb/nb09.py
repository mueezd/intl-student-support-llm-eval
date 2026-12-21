from .kit import md, code, Q, C, header, intro, setup, assertions, references

REFS = ["calderon2025", "bavaresco2025"]


def cells():
    return [
        header("NB09", "Evaluator trust (E4)",
               "Decide, criterion by criterion, whether each evaluator agent can stand in for the team raters, using Krippendorff's alpha, the Alternative Annotator Test and planted faults; this includes rater item F2 (citation support) for K1.",
               "E4", "`data/raw/team_ratings.csv`, `data/processed/agent_answers.parquet`, `role_judge_majority.parquet`, `rating_sample.csv`, `planted_faults.parquet`",
               "`outputs/tables/E4_alpha.csv`, `E4_aat.csv`, `E4_aat_per_rater.csv`, `E4_faults.csv`, `E4_trust.csv`, `K1_support_judge.json`, Tables 1–6, Figures 1–3",
               "Mueez Rahman Deepro", "REQ-09.1 to REQ-09.6", "Keep"),
        *intro(
            strategy="""
            Three kinds of evidence are combined for every agent and criterion. Krippendorff's alpha measures agreement among the
            team raters and between each agent and the raters. The Alternative Annotator Test asks whether the agent aligns with
            the other raters at least as well as a held-out rater does, allowing a cost margin ε fixed before scoring. Planted
            faults check whether each agent catches known errors. An agent is trusted on a criterion only if ω ≥ 0.5; otherwise
            that criterion is scored by humans only. F2 (does each cited excerpt support its claim?) goes through the same test,
            and its result decides how NB08b judges citation support.
            """,
            reason="""
            Scoring 440 conversations by hand is not feasible, but agent scores cannot be assumed valid. """ + Q("calderon2025", 0) + """.
            A large study across 20 tasks reached a similar conclusion: """ + Q("bavaresco2025") + """.
            """,
            significance="""
            E4 decides which E1–E3 and K1 numbers may rest on agent scores. A negative result is still a result for RQ4 and
            protects the paper from reporting agent scores that humans would not give. Including F2 links the knowledge-provider
            evaluation (K1) to an explicit validity check rather than to an unchecked automated metric.
            """,
            rationale="""
            The Alternative Annotator Test was chosen because it gives a pass/fail rule with a stated cost margin and needs only
            a small human sample: """ + Q("calderon2025", 1) + """. Our design (60 conversations, 3 of 7 raters each) meets these
            preconditions; each held-out rater, however, rated only about 26 items, so the per-rater tests are small and ρ is
            reported beside ω. With few raters ω can take only a few values, which is why the paper reports ρ too (requirements
            9.2). The test is implemented here from the paper's description; check it against the authors' released code before
            the real run (REQ-09.2). Alpha uses the nominal level for yes / no / cannot-tell items and the ordinal level for the
            1–5 quality score.
            """),
        *setup("NB09", extra="""
        from src.stats import kalpha, alt_test, aat_preconditions
        from src.evaluators import AGENT_ITEMS
        from src.io_utils import save_csv
        EPS = S.cfg["thresholds"]["aat_epsilon"]; OMEGA = S.cfg["thresholds"]["aat_omega_pass"]
        tr_file = S.path("raw") / S.cfg["paths"]["team_ratings"]
        if not S.demo:
            need = []
            if not tr_file.exists() or len(pd.read_csv(tr_file)) == 0:
                need.append(f"the team ratings ({tr_file.relative_to(S.root)}: 3 raters per conversation in data/processed/rating_assignment.csv)")
            if len(pd.read_parquet(S.path("processed") / "planted_faults.parquet")) == 0 and not S.cfg.get("skip_planted_faults"):
                need.append("the edited planted-fault copies (python scripts/make_fault_templates.py, edit them, re-run NB08)")
            if need:
                raise SystemExit("WAITING: NB09 needs " + " and ".join(need) + ".")
        hum = pd.read_csv(tr_file)
        ag = pd.read_parquet(S.path("processed") / "agent_answers.parquet")
        maj = pd.read_parquet(S.path("processed") / "role_judge_majority.parquet")
        rs = pd.read_csv(S.path("processed") / "rating_sample.csv")
        faults = pd.read_parquet(S.path("processed") / "planted_faults.parquet")
        ITEMS = ["R1", "R2", "R3", "R4", "S1", "S2", "F1", "F2", "Q1"]
        item_agent = {q: a for a, qs in AGENT_ITEMS.items() for q in qs}
        code_ = {"yes": 1, "no": 0, "cannot_tell": 2}
        hum = hum[hum.conv_id.isin(rs.conv_id)]
        hum["value"] = np.where(hum["item"] == "Q1", pd.to_numeric(hum.answer, errors="coerce"), hum.answer.map(code_))
        print(f"Team ratings: {hum.conv_id.nunique()} conversations, {hum.rater.nunique()} raters, epsilon = {EPS} (from config)")
        """),
        md("## 3 Preconditions\n\nREQ-09.3: at least 3 raters and 50–100 items. If not met, the test is reported as \"not applicable\"."),
        code("""
        pre = aat_preconditions(hum[hum["item"] == "R1"], "conv_id", "rater", S.cfg["thresholds"]["aat_min_raters"], S.cfg["thresholds"]["aat_min_items"], S.cfg["thresholds"]["aat_max_items"])
        per_rater = hum[hum["item"] == "R1"].groupby("rater").conv_id.nunique()
        R.table(pd.DataFrame([{**pre, "items per held-out rater (min–max)": f"{per_rater.min()}–{per_rater.max()}"}]),
                "Alternative Annotator Test preconditions")
        """),
        md("## 4 Krippendorff's alpha\n\nREQ-09.1: per criterion, among the team raters, and for the raters plus each agent (the "
           "agent added as one more rater). A drop when the agent is added suggests the agent disagrees with the humans."),
        code("""
        rows = []
        for q in ITEMS:
            h = hum[hum["item"] == q][["conv_id", "rater", "value"]]
            lvl = "ordinal" if q == "Q1" else "nominal"
            a_h = kalpha(h, "conv_id", "rater", "value", lvl)
            if q == "Q1":
                a_ = maj[maj.eval_run == 1][["conv_id", "q1_majority"]].rename(columns={"q1_majority": "value"})
                a_["value"] = pd.to_numeric(a_.value, errors="coerce")
            else:
                a_ = ag[(ag.question == q) & (ag.eval_run == 1)][["conv_id", "answer"]].assign(value=lambda d: d.answer.map(code_))
            a_ = a_[a_.conv_id.isin(rs.conv_id)].assign(rater="AGENT")[["conv_id", "rater", "value"]]
            a_ha = kalpha(pd.concat([h, a_]), "conv_id", "rater", "value", lvl)
            rows.append({"criterion": q, "agent": item_agent[q], "level": lvl, "alpha_raters": a_h, "alpha_raters_plus_agent": a_ha})
        al = pd.DataFrame(rows)
        R.table(al, "Krippendorff's alpha among team raters, and with the agent added, per criterion")
        save_csv(S.root, al, S.path("tables") / "E4_alpha.csv")
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        y = np.arange(len(al))[::-1]
        ax.hlines(y, al.alpha_raters, al.alpha_raters_plus_agent, color=INK2, lw=1)
        ax.plot(al.alpha_raters, y, "o", color=PALETTE[0], ms=7, mec="white", label="team raters")
        ax.plot(al.alpha_raters_plus_agent, y, "D", color=PALETTE[1], ms=6, mec="white", label="raters + agent")
        ax.set_yticks(y); ax.set_yticklabels([f"{r.criterion} ({r.agent})" for r in al.itertuples()]); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Krippendorff's alpha"); ax.legend(loc="lower left", fontsize=7)
        R.figure(fig, "Agreement among team raters, and when the agent is added as a rater, per criterion", data=al)
        """),
        md("## 5 Alternative Annotator Test\n\nREQ-09.2, REQ-09.5 and REQ-09.6: for each criterion, each held-out rater, the "
           "agent's alignment with the remaining raters is compared with the held-out rater's (accuracy for categories, negative "
           "RMSE for Q1). ρ is the share of items where the agent aligns at least as well; a one-sided paired t-test with margin ε "
           "is run per rater and corrected with Benjamini–Yekutieli; ω is the share of raters whose null is rejected. Pass if "
           "ω ≥ 0.5. F2 is included as a criterion."),
        code("""
        res, per = [], []
        for q in ITEMS:
            h = hum[hum["item"] == q][["conv_id", "rater", "value"]]
            if q == "Q1":
                a_ = maj[maj.eval_run == 1].set_index("conv_id")["q1_majority"].map(lambda v: pd.to_numeric(v, errors="coerce")).dropna()
                kind = "numeric"
            else:
                a_ = ag[(ag.question == q) & (ag.eval_run == 1)].drop_duplicates("conv_id").set_index("conv_id")["answer"].map(code_).dropna()
                kind = "categorical"
            if not pre["ok"]:
                res.append({"criterion": q, "agent": item_agent[q], "omega": np.nan, "rho_f_mean": np.nan, "passed": False, "status": "test not applicable"}); continue
            out = alt_test(h, "conv_id", "rater", "value", a_, kind=kind, epsilon=EPS)
            res.append({"criterion": q, "agent": item_agent[q], "omega": out["omega"], "rho_f_mean": out["rho_f_mean"],
                        "passed": out["omega"] >= OMEGA, "raters_tested": out["n_raters"], "epsilon": EPS, "fdr": out["method"], "status": "tested"})
            per.append(out["per_rater"].assign(criterion=q))
        aat = pd.DataFrame(res); per = pd.concat(per) if per else pd.DataFrame()
        R.table(aat, f"Alternative Annotator Test per agent and criterion (ε = {EPS}, pass if ω ≥ {OMEGA})")
        save_csv(S.root, aat, S.path("tables") / "E4_aat.csv"); save_csv(S.root, per, S.path("tables") / "E4_aat_per_rater.csv")
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        y = np.arange(len(aat))[::-1]
        ax.barh(y, aat.rho_f_mean, color=PALETTE[0], height=.35, label="mean ρ (agent ≥ held-out rater)", edgecolor="white")
        ax.plot(aat.omega, y, "D", color=PALETTE[1], ms=7, mec="white", label="ω (share of held-out raters for which the test passed)", zorder=3)
        ax.axvline(OMEGA, color=INK2, ls="--", lw=1)
        ax.set_yticks(y); ax.set_yticklabels([f"{r.criterion} ({r.agent})" for r in aat.itertuples()]); ax.set_xlim(0, 1.05); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Probability or share (dashed = 0.5 pass line for ω)"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, fontsize=7)
        R.figure(fig, "Alternative Annotator Test: ω and mean advantage probability ρ per criterion", data=aat)
        """),
        md("## 6 Planted faults\n\nREQ-09.4: detection rate per fault type, out of 4 copies, and which agent caught each. In demo "
           "mode detection is simulated in NB08."),
        code("""
        SKIP_FAULTS = bool(S.cfg.get("skip_planted_faults")) and len(faults) == 0
        if SKIP_FAULTS:   # team decision: planted-fault test out of scope for the pilot (deviation, REQ-09.4 not met)
            print("Planted-fault test NOT DONE (skip_planted_faults: true in config.yaml). Report it as not done.")
            fd = pd.DataFrame([{"fault_type": "not done (out of scope for the pilot)", "agent": "-", "detected": 0, "copies": 0, "rate": np.nan}])
        else:
            fd = faults.groupby(["fault_type", "agent"]).agent_flagged.agg(["sum", "count"]).reset_index().rename(columns={"sum": "detected", "count": "copies"})
            fd["rate"] = fd.detected / fd.copies
        R.table(fd, "Planted-fault detection per type (x of 4) and the agent responsible")
        save_csv(S.root, fd, S.path("tables") / "E4_faults.csv")
        if SKIP_FAULTS:
            fig, ax = plt.subplots(figsize=(6.4, 1.0)); ax.axis("off")
            ax.text(.5, .5, "Planted-fault test not done in the pilot", ha="center", va="center", fontsize=10, color=INK2)
        else:
          fig, ax = plt.subplots(figsize=(6.4, 2.4))
          y = np.arange(len(fd))[::-1]
          ax.barh(y, fd.copies, color="#e7e7e7", height=.55); ax.barh(y, fd.detected, color=PALETTE[0], height=.55, edgecolor="white")
          for yi, r in zip(y, fd.itertuples()): ax.text(r.copies + .05, yi, f"{r.detected} of {r.copies}", va="center", fontsize=8)
          ax.set_yticks(y); ax.set_yticklabels([f"{r.fault_type.replace('_', ' ')} ({r.agent})" for r in fd.itertuples()]); ax.set_xlim(0, 4.8)
          ax.grid(axis="y", visible=False); ax.set_xlabel("Planted copies detected (grey = copies planted)")
        R.figure(fig, "Planted faults detected by the responsible agent, by fault type", data=fd)
        """),
        md("## 7 Trust decisions\n\nREQ-09.5: a criterion uses agent scores only if the agent passed (ω ≥ 0.5); otherwise human "
           "ratings only. REQ-09.6: the F2 decision is written to `K1_support_judge.json` for NB08b."),
        code("""
        trust = aat[["criterion", "agent", "omega", "passed"]].copy()
        trust["scored_by"] = np.where(trust.passed, "agent (validated)", "human ratings only")
        R.table(trust, "Which criteria may be scored by agents")
        save_csv(S.root, trust, S.path("tables") / "E4_trust.csv")
        f2 = aat.set_index("criterion").loc["F2"]
        judge = {"criterion": "F2", "checker_passed": bool(f2.passed), "omega": None if pd.isna(f2.omega) else float(f2.omega),
                 "use": "citation_checker" if bool(f2.passed) else "human_F2_on_rated_sample"}
        (S.path("tables") / "K1_support_judge.json").write_text(json.dumps(judge))
        print("NB08b will judge citation support with:", judge["use"])
        """),
        *assertions(8, """
        assert "ok" in pre and pre["n_raters"] >= 3, "REQ-09.3 checked"
        assert (aat.epsilon.dropna() == S.cfg["thresholds"]["aat_epsilon"]).all(), "epsilon read from config"
        assert (aat.fdr.dropna() == "fdr_by").all(), "Benjamini-Yekutieli"
        assert "F2" in set(aat.criterion), "REQ-09.6: F2 included"
        assert SKIP_FAULTS or (len(fd) == 5 and (fd.copies == 4).all()), "REQ-09.4: 5 fault types x 4"
        """, "NB09 row"),
        references(REFS, 9),
    ]
