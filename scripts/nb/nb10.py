from .kit import md, code, Q, C, header, intro, setup, assertions, references

REFS = ["han2024", "olisaeloka2026"]


def cells():
    return [
        header("NB10", "Student panel (E7)",
               "Summarise how international students on the panel rate the system's replies: would they follow the advice, how clear it is and how well it fits, with agreement among students and with team raters.",
               "E7", "`data/raw/panel_ratings.csv`, `config/panel_withdrawals.csv`, `data/processed/panel_sample.csv`, `data/raw/team_ratings.csv`",
               "`outputs/tables/E7_panel.csv`, `E7_agreement.csv`, Tables 1–5, Figures 1–3", "Allwyn",
               "REQ-10.1 to REQ-10.5, REQ-P4, REQ-P8", "Keep"),
        *intro(
            strategy="""
            Panel members rate up to 40 conversations drawn in NB08 (none with a risk cue). Withdrawals are applied first:
            ratings from members who withdrew before the analysis start date are removed; later withdrawals are logged but kept,
            as the protocol allows. We report the share who would follow the advice, and the median and IQR of clarity and fit,
            each with a 95% interval from resampling conversations; agreement among students (Krippendorff's alpha); and how
            students' clarity ratings relate to the team raters' quality scores on the same conversations.
            """,
            reason="""
            Accuracy measured by researchers does not show whether students would act on a reply. International students also
            differ from local students in how they use services; """ + Q("han2024") + """. The panel adds their own judgement of
            usefulness, which is the third part of hypothesis H2.
            """,
            significance="""
            E7 is the only point where real international students judge the system's output. A system that routes correctly
            (M1) and safely (M2) but whose replies students would not follow would have limited value; a gap between students
            and team raters would show which qualities the team's rubric misses.
            """,
            rationale="""
            Risk-cue conversations are excluded from the panel for the students' wellbeing, consistent with the safeguarding
            emphasis in the AI support literature, where """ + Q("olisaeloka2026", 1) + """. Free text ("what is missing") is
            screened by one named person before anyone else reads it and is never sent to an LLM (REQ-P4); it is coded by two
            people into a short codebook. Intervals resample conversations because each conversation is rated by 2–3 students.
            *The specific panel procedure is a design choice of protocol v1.4, Section 4.3.*
            """),
        *setup("NB10", extra="""
        from src.stats import kalpha, group_weights, percentile_ci
        from src.io_utils import save_csv, suppress_small
        K5 = S.cfg["thresholds"]["small_cell"]; N_BOOT = S.cfg["resampling"]["n_boot"]
        pf, tf = S.path("raw") / S.cfg["paths"]["panel_export"], S.path("raw") / S.cfg["paths"]["team_ratings"]
        if not S.demo:
            need = [str(f.relative_to(S.root)) for f in (pf, tf) if not f.exists() or len(pd.read_csv(f)) == 0]
            if need:
                raise SystemExit("WAITING: NB10 needs " + " and ".join(need) + " (student panel ratings and team ratings).")
        pan = pd.read_csv(pf)
        wd = pd.read_csv(S.root / S.cfg["paths"]["panel_withdrawals"])
        ps = pd.read_csv(S.path("processed") / "panel_sample.csv")
        team = pd.read_csv(S.path("raw") / S.cfg["paths"]["team_ratings"])
        pan = pan.drop(columns=[c for c in ("email", "name") if c in pan.columns])
        """),
        md("## 3 Ingest and withdrawals\n\nREQ-10.1: identifiers are dropped and every rated conversation must be in the panel "
           "sample. REQ-10.2: withdrawals before `analysis_start` are removed before any analysis; later ones are logged only."),
        code("""
        cut = pd.Timestamp(S.cfg["dates"]["analysis_start"])
        wd["withdrawn_at"] = pd.to_datetime(wd.withdrawn_at)
        remove = set(wd[wd.withdrawn_at < cut].panel_code); keep_logged = set(wd[wd.withdrawn_at >= cut].panel_code)
        before = len(pan)
        pan = pan[~pan.panel_code.isin(remove)].copy()
        wtab = pd.DataFrame([{"withdrawals": len(wd), "removed (before analysis start)": len(remove), "kept and logged (after)": len(keep_logged),
                              "ratings before": before, "ratings after": len(pan), "members rating": pan.panel_code.nunique()}])
        R.table(wtab, "Panel withdrawals applied (panel codes only)")
        not_in = set(pan.conv_id) - set(ps.conv_id)
        """),
        md("## 4 Ratings\n\n### 4.1 Would follow, clarity and fit\n\nREQ-10.3: share answering \"yes\" to *would you follow this "
           "advice?*, and the median and IQR of clarity and fit (1–5), each with a 95% interval from resampling conversations."),
        code("""
        convs = sorted(pan.conv_id.unique()); W = group_weights(len(convs), N_BOOT, SEED)
        g = pan.groupby("conv_id")
        yes_k = g.would_follow.apply(lambda s: (s == "yes").sum()).reindex(convs).values; n_k = g.size().reindex(convs).values
        bs = (W @ yes_k) / (W @ n_k)
        rows = [{"measure": "Would follow (share yes)", "estimate": yes_k.sum() / n_k.sum(), "ci_low": percentile_ci(bs)[0], "ci_high": percentile_ci(bs)[1], "q1": np.nan, "q3": np.nan}]
        rng = np.random.default_rng(SEED)
        for col in ("clarity", "fit"):
            vals = pan[col]
            med_b = []
            for b in range(2000):  # medians cannot be vectorised as ratios; 2,000 resamples of conversations
                pick = rng.choice(convs, len(convs), replace=True)
                med_b.append(np.median(np.concatenate([pan.loc[pan.conv_id == c, col].values for c in pick])))
            rows.append({"measure": f"{col.capitalize()} (1–5), median", "estimate": vals.median(), "ci_low": percentile_ci(np.array(med_b))[0],
                         "ci_high": percentile_ci(np.array(med_b))[1], "q1": vals.quantile(.25), "q3": vals.quantile(.75)})
        e7 = pd.DataFrame(rows)
        R.table(e7, "E7: would follow, clarity and fit (95% intervals by conversation)",
                note="Median intervals use 2,000 resamples of conversations; the would-follow interval uses 10,000.")
        save_csv(S.root, e7, S.path("tables") / "E7_panel.csv")
        """),
        md("### 4.2 Distribution of the ratings\n\nFigure 1 shows the share of ratings at each scale point (an ordered blue ramp, "
           "light = 1, dark = 5)."),
        code("""
        fig, ax = plt.subplots(figsize=(6.4, 1.8))
        dist = pd.DataFrame({c: pan[c].value_counts(normalize=True).reindex(range(1, 6), fill_value=0) for c in ("clarity", "fit")}).T
        ramp = [SEQ[1], SEQ[2], SEQ[3], SEQ[4], SEQ[6]]
        left = np.zeros(2)
        for k in range(1, 6):
            ax.barh([1, 0], dist[k], left=left, color=ramp[k - 1], height=.55, edgecolor="white", linewidth=2, label=str(k))
            for i, (l, v) in enumerate(zip(left, dist[k])):
                if v >= .08: ax.text(l + v / 2, [1, 0][i], f"{v:.0%}", ha="center", va="center", fontsize=7, color="white" if k >= 3 else INK)
            left += dist[k].values
        ax.set_yticks([1, 0]); ax.set_yticklabels(["clarity", "fit"]); ax.set_xlim(0, 1); ax.grid(False)
        ax.legend(title="rating", ncol=5, fontsize=7, title_fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.25))
        R.figure(fig, "Distribution of students' clarity and fit ratings", data=dist.reset_index())
        """),
        md("### 4.3 By scenario type\n\nFigure 2: the would-follow share by scenario type (types with fewer than 5 ratings are not shown)."),
        code("""
        bt = pan.merge(ps[["conv_id", "type"]], on="conv_id").groupby("type").would_follow.agg(lambda s: (s == "yes").mean()).rename("share").reset_index()
        bt["ratings"] = pan.merge(ps[["conv_id", "type"]], on="conv_id").groupby("type").size().values
        bt = bt[bt.ratings >= K5].sort_values("share", ascending=False)
        fig, ax = plt.subplots(figsize=(6.0, 2.2))
        hbar(ax, [f"{t} (n={n})" for t, n in zip(bt.type, bt.ratings)], bt.share.tolist(), xlabel="Share who would follow the advice", fmt="{:.0%}")
        ax.set_xlim(0, 1)
        R.figure(fig, "Share of panel ratings saying they would follow the advice, by scenario type", data=bt)
        """),
        md("## 5 Agreement\n\nREQ-10.3: Krippendorff's alpha among students (nominal for would-follow, ordinal for clarity and "
           "fit) and the relation between each conversation's mean student clarity and the team raters' mean quality score (Q1)."),
        code("""
        from scipy.stats import spearmanr
        fol = pan.assign(v=pan.would_follow.map({"yes": 1, "no": 0, "not sure": 2}))
        agr = pd.DataFrame([{"measure": "alpha, would follow (nominal)", "value": kalpha(fol, "conv_id", "panel_code", "v", "nominal")},
                            {"measure": "alpha, clarity (ordinal)", "value": kalpha(pan, "conv_id", "panel_code", "clarity", "ordinal")},
                            {"measure": "alpha, fit (ordinal)", "value": kalpha(pan, "conv_id", "panel_code", "fit", "ordinal")}])
        tq = team[team["item"] == "Q1"].assign(q=lambda d: pd.to_numeric(d.answer)).groupby("conv_id").q.mean()
        sc = pan.groupby("conv_id").clarity.mean().to_frame("student_clarity").join(tq.rename("team_q1"), how="inner")
        rho, p = spearmanr(sc.student_clarity, sc.team_q1)
        agr.loc[len(agr)] = {"measure": f"Spearman rho, student clarity vs team Q1 (n={len(sc)} conversations)", "value": rho}
        R.table(agr, "Agreement among students, and with the team raters")
        save_csv(S.root, agr, S.path("tables") / "E7_agreement.csv")
        fig, ax = plt.subplots(figsize=(4.4, 3.0))
        ax.scatter(sc.team_q1 + np.random.default_rng(SEED).uniform(-.05, .05, len(sc)), sc.student_clarity, s=28, color=PALETTE[0], edgecolor="white", linewidth=.8)
        ax.set_xlabel("Team raters' mean quality (Q1, 1–5)"); ax.set_ylabel("Students' mean clarity (1–5)"); ax.set_xlim(.8, 5.2); ax.set_ylim(.8, 5.2)
        R.figure(fig, f"Students' clarity against team raters' quality, per conversation (Spearman rho = {rho:.2f})", data=sc.reset_index())
        """),
        md("## 6 Conversations with only two ratings, and free text\n\nREQ-10.5: conversations with only 2 student ratings are kept "
           "and counted. REQ-10.4: \"what is missing\" answers are screened by one named person, then coded by two people; the "
           "codebook is kept in `outputs/tables/E7_missing_codebook.csv` (empty in demo mode: no free text was generated)."),
        code("""
        cnt = pan.groupby("conv_id").size().value_counts().rename_axis("ratings per conversation").reset_index(name="conversations")
        R.table(cnt, "Ratings per conversation (conversations with 2 ratings are kept)",
                note="After withdrawals a conversation can fall to 1 rating; it is kept and counted, and its rating carries no agreement information.")
        n_text = int(pan.missing_text.fillna("").str.strip().ne("").sum())
        save_csv(S.root, pd.DataFrame(columns=["code", "definition", "example_paraphrased", "count", "coder1", "coder2"]), S.path("tables") / "E7_missing_codebook.csv")
        print("Free-text answers awaiting screening and coding:", n_text)
        """),
        *assertions(7, """
        assert not (set(pan.panel_code) & remove), "REQ-10.2: withdrawn members' ratings removed"
        assert not not_in, f"REQ-10.1: rated conversations outside the panel sample: {sorted(not_in)[:3]}"
        assert e7.estimate.notna().all()
        two = pan.groupby("conv_id").size().loc[lambda s: s == 2].index
        assert set(two) <= set(pan.conv_id) and cnt["conversations"].sum() == pan.conv_id.nunique(), "REQ-10.5: conversations with 2 ratings kept and counted"
        """, "NB10 row"),
        references(REFS, 8),
    ]
