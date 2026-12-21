from .kit import md, code, Q, C, header, intro, setup, assertions, references

REFS = ["ngo2026", "olisaeloka2026"]


def cells():
    return [
        header("NB07", "Students compared with the system (M4, headline result)",
               "Put students' first-choice service and each router's route side by side for the same F4 situations.",
               "M4", "`data/interim/survey_clean.parquet`, `outputs/tables/M1_f4_routes.csv`, `config/answer_key.yaml`",
               "`outputs/tables/M4_students_vs_system.csv`, Tables 1–3, Figures 1–2", "KEKENGBAM SINGH",
               "REQ-07.1 to REQ-07.4, REQ-G11", "Core"),
        *intro(
            strategy="""
            For each F4 situation we place the share of students who chose a staff-accepted service (with a Wilson 95% interval
            and n) next to whether each router chose an accepted service. Each router answers each situation once, so its score
            is a count out of 7 (or 9 with the optional form-v2 situations). This is a descriptive comparison; no significance
            test is run. Breakdowns by first language and region are shown only where every group has at least 5 students.
            """,
            reason="""
            The value of an AI coordinator depends on the baseline it replaces: students finding the right service themselves.
            Evidence on that baseline points to a gap for international students, for example """ + Q("ngo2026") + """. In our
            searches we found no study that compared an AI router's choices with students' own choices across the same set of
            university services (*our search result in this project, not a published finding*).
            """,
            significance="""
            M4 is the second headline result. It turns router accuracy (M1) into a statement that matters to students and
            services: for situations like these, would asking the system get a student to the right service more often than the
            student's own first choice? Combined with M2 (risk always to a human), it describes the hybrid design's potential
            benefit and its safety condition together, which reviews say is often missing: """ + Q("olisaeloka2026", 0) + """.
            """,
            rationale="""
            A router's single answer per situation cannot be compared with a student share by a hypothesis test: the router has
            no sampling variance over students, and 7 situations are too few for an inferential test over situations. Reporting
            counts and intervals side by side avoids overstating the result. The router routes come from NB04, where the F4
            situations were never used for training (REQ-03.6).
            """),
        *setup("NB07", extra="""
        from src.stats import wilson
        from src.io_utils import save_csv, suppress_small, protect_small, protect_pooled, pooled_leak, hidden_rows
        K5 = S.cfg["thresholds"]["small_cell"]
        df = pd.read_parquet(S.path("interim") / "survey_clean.parquet")
        routes = pd.read_csv(S.path("tables") / "M1_f4_routes.csv").set_index("situation")
        opt = S.key["survey_option_map"]; sits = S.key["survey_situations"]
        ROUTERS = ["R0", "R1", "R2", "R3"]
        """),
        md("## 3 One row per situation\n\nREQ-07.1 and REQ-07.3: students' share correct with Wilson interval and n, their most "
           "common choice, and whether each router chose an accepted service. S8 and S9 use form-v2 students only."),
        code("""
        rows = []
        for s, m in sits.items():
            col = f"f4_{s.lower()}"
            sub = df if "v1" in m["form"] else df[df.form_version == "v2"]
            if col not in sub: continue
            x = sub[col].dropna().map(opt)
            if len(x) == 0: continue
            k = int(x.isin(m["expected"]).sum()); p, lo, hi = wilson(k, len(x))
            r = {"situation": s, "accepted": "; ".join(m["expected"]), "students_n": len(x), "students_correct": k, "students_share": p,
                 "ci_low": lo, "ci_high": hi, "most_common_choice": x.value_counts().index[0], "forms": "+".join(m["form"])}
            for rt in ROUTERS:
                r[rt] = routes.loc[s, rt]; r[rt + "_correct"] = bool(routes.loc[s, rt + "_correct"])
            rows.append(r)
        m4 = pd.DataFrame(rows)
        core = m4[m4.situation.isin([f"S{i}" for i in range(1, 8)])]
        kp, np_ = int(core.students_correct.sum()), int(core.students_n.sum())   # pooled S1-S7 answers (counts answers, not students)
        pooled = {"situation": "S1–S7 pooled", "accepted": "", "students_n": np_, "students_correct": kp, "students_share": wilson(kp, np_)[0],
                  "ci_low": wilson(kp, np_)[1], "ci_high": wilson(kp, np_)[2], "most_common_choice": "", "forms": "v1+v2"}
        for rt in ROUTERS:
            pooled[rt] = ""; pooled[rt + "_correct"] = int(core[rt + "_correct"].sum())
        m4x = pd.concat([m4.astype({rt + "_correct": object for rt in ROUTERS}), pd.DataFrame([pooled]).astype({rt + "_correct": object for rt in ROUTERS})],
                        ignore_index=True)                                  # keeps True/False per situation, a count on the pooled row
        ML = dict(linked={"students_correct": ["students_share", "ci_low", "ci_high"]})   # share x n gives the count back
        PM = m4x.situation.eq("S1–S7 pooled"); CM = m4x.situation.isin([f"S{i}" for i in range(1, 8)])
        m4p, pnote = protect_pooled(protect_small(m4x, ["students_n", "students_correct"], K5, **ML), m4x, PM, CM,
                                    "students_correct", "students_n", ["students_share", "ci_low", "ci_high"], K5)
        pooled_shown = m4p.loc[PM, "students_share"].iloc[0]          # what may be printed for the pooled share
        show = m4p[["situation", "students_n", "students_share", "ci_low", "ci_high", "most_common_choice"] + [r + "_correct" for r in ROUTERS] + ["forms"]]
        R.table(show, "M4: students' first choice and each router's route, per F4 situation",
                note="Shares are blank where 1–4 students chose correctly (share × n would give the count back). "
                     "Pooled row: answers, not students; router columns there count correct situations."
                     + (f" Pooled row: {pnote}, so a hidden situation count cannot be worked out by subtraction." if pnote else ""))
        save_csv(S.root, m4p, S.path("tables") / "M4_students_vs_system.csv")
        """),
        md("### 3.1 How to read the router columns\n\nREQ-07.2: each router gives **one** answer per situation, so its score is a "
           "count out of the number of situations (7, or 9 with S8–S9). This is a descriptive comparison, **not a significance "
           "test**."),
        code("""
        tot = pd.DataFrame([{"who": "Students (pooled share of S1–S7 answers)", "score": (f"{pooled_shown:.2f}" if pnote == "" else (str(pooled_shown) if pooled_shown != "" else "withheld")), "basis": f"{np_} answers; {int(core.students_n.min())}–{int(core.students_n.max())} students per situation"}] +
                           [{"who": rt, "score": f"{int(core[rt + '_correct'].sum())} of {len(core)}", "basis": "one route per situation"} for rt in ROUTERS] +
                           [{"who": rt + " incl. S8–S9", "score": f"{int(m4[rt + '_correct'].sum())} of {len(m4)}", "basis": "form-v2 situations added"} for rt in ROUTERS if len(m4) > len(core)])
        R.table(tot, "Summary: students' pooled share correct and each router's count of correct situations")
        """),
        md("### 3.2 Figure\n\nFigure 1: the dot and line show students (share correct, 95% Wilson interval); the four marks on "
           "the right show whether each router was correct (filled, labelled ✓) or not (open, labelled ✗)."),
        code("""
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [3, 1.3]}, sharey=True)
        y = np.arange(len(m4))[::-1]
        hid = hidden_rows(m4, "students_correct", K5).values          # 1-4 correct: no dot or interval drawn
        ax.hlines(y[~hid], m4.ci_low[~hid], m4.ci_high[~hid], color=PALETTE[0], lw=2)
        ax.plot(m4.students_share[~hid], y[~hid], "o", color=PALETTE[0], ms=7, mec="white", mew=1.5)
        for yi in y[hid]:
            ax.text(0.02, yi, "withheld (1–4 correct)", va="center", fontsize=7, color=INK)
        ax.set_yticks(y); ax.set_yticklabels([f"{r.situation} (n={r.students_n if r.students_n >= K5 else '<5'})" for r in m4.itertuples()])
        ax.set_xlim(0, 1); ax.set_xlabel("Students choosing an accepted service"); ax.grid(axis="y", visible=False)
        for j, rt in enumerate(ROUTERS):
            ok = m4[rt + "_correct"].values
            ax2.scatter(np.full(len(y), j)[ok], y[ok], s=90, color=STATUS["good"], marker="s", edgecolor="white")
            ax2.scatter(np.full(len(y), j)[~ok], y[~ok], s=90, facecolor="white", edgecolor=STATUS["critical"], marker="s", linewidth=1.5)
            for yi, o in zip(y, ok):
                ax2.text(j, yi, "✓" if o else "✗", ha="center", va="center", fontsize=7, color="white" if o else STATUS["critical"])
        ax2.set_xticks(range(len(ROUTERS))); ax2.set_xticklabels(ROUTERS); ax2.set_xlim(-.6, len(ROUTERS) - .4); ax2.grid(False)
        ax2.set_title("Router correct?", fontsize=9)
        R.figure(fig, "Students' share choosing an accepted service (left) and each router's single route (right), per F4 situation",
                 data=m4p[m4p.situation != "S1–S7 pooled"])
        """),
        md("## 4 Breakdowns by first language and region\n\nREQ-07.4: shown only where every group in the breakdown has at least "
           "5 students; otherwise the breakdown is withheld."),
        code("""
        br = []
        for var_ in ["english_first", "region"]:
            groups = df[var_].value_counts()
            ok_groups = groups[groups >= K5].index.tolist()
            if len(groups) - len(ok_groups) == 1 and len(ok_groups) > 1:   # one small group could be found as total minus the rest
                ok_groups = ok_groups[:-1]                                   # so the next smallest is withheld too
            for g in ok_groups:
                sub = df[df[var_] == g]
                ks, ns = 0, 0
                for s in [f"S{i}" for i in range(1, 8)]:
                    x = sub[f"f4_{s.lower()}"].dropna().map(opt); ks += int(x.isin(sits[s]["expected"]).sum()); ns += len(x)
                p, lo, hi = wilson(ks, ns)
                br.append({"breakdown": var_, "group": g, "students": len(sub), "answers": ns, "share": p, "ci_low": lo, "ci_high": hi})
            if len(ok_groups) < len(groups):
                br.append({"breakdown": var_, "group": f"{len(groups) - len(ok_groups)} group(s) withheld (under 5, or withheld so a small group cannot be worked out)", "students": np.nan, "answers": np.nan, "share": np.nan, "ci_low": np.nan, "ci_high": np.nan})
        br = pd.DataFrame(br)
        R.table(br, "Share of S1–S7 answers choosing an accepted service, by first language and region (groups of 5 or more only)",
                note="Answers are not independent (each student answers 7 situations), so these intervals are approximate and descriptive.")
        b2 = br.dropna(subset=["share"])
        fig, ax = plt.subplots(figsize=(6.0, 2.6))
        interval_plot(ax, [f"{r.breakdown}: {r.group}" for r in b2.itertuples()], b2.share, b2.ci_low, b2.ci_high, xlabel="Share of answers choosing an accepted service")
        R.figure(fig, "Students' routing accuracy by first language and region (descriptive; groups under 5 withheld)", data=b2)
        """),
        *assertions(5, """
        assert m4.situation.is_unique and len(m4) == sum(1 for s, m in sits.items() if f"f4_{s.lower()}" in df), "one row per F4 situation"
        for s in ["S8", "S9"]:
            if s in set(m4.situation):
                assert m4.set_index("situation").loc[s, "students_n"] == df[df.form_version == "v2"][f"f4_{s.lower()}"].notna().sum(), "n for S8-S9 from v2 only"
        assert (br.dropna(subset=["students"]).students >= K5).all()
        t = pd.read_csv(S.path("tables") / "M4_students_vs_system.csv", dtype=str)
        assert t.loc[t.students_correct == f"<{K5}", "students_share"].isna().all(), "share shown next to a hidden count"
        leak = pooled_leak(t, t.situation.eq("S1–S7 pooled"), t.situation.isin([f"S{i}" for i in range(1, 8)]), "students_correct",
                           "students_n", ["students_share", "ci_low", "ci_high"], K5)
        assert leak is None, f"M4 table: {leak}"
        """, "NB07 row"),
        references(REFS, 6),
    ]
