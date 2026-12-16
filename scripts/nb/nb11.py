from .kit import md, code, Q, C, header, intro, setup, assertions, references

REFS = ["steinert2024", "ghasemzadeh2024", "topp2015"]


def cells():
    return [
        header("NB11", "Exploratory survey models (deferred)",
               "Optional, exploratory analyses run only if the survey reaches the stated size: an elastic net for WHO-5 %, and need profiles. Nothing here is a confirmatory result.",
               "None (exploratory)", "`data/interim/survey_clean.parquet`",
               "`outputs/tables/NB11_*.csv`, Tables 1–4, Figures 1–3", "KEKENGBAM SINGH", "REQ-11.1 to REQ-11.3, REQ-E2", "Defer"),
        md("> **Exploratory and deferred.** The protocol defers this notebook (priority *Defer*). It runs only when its size "
           "conditions are met, and its outputs must be labelled exploratory in any report."),
        *intro(
            strategy="""
            Two analyses are attempted only if the data are large enough. (1) An elastic net predicts WHO-5 % from knowing whom to
            contact, stressors and barriers, evaluated by repeated nested cross-validation and a permutation test; it runs only
            with 50 or more analysable respondents. (2) Need profiles from the six "know who to contact" items using Gaussian
            mixtures with 1–3 groups, reporting fit (BIC) and entropy; they run only with 40 or more respondents. Open text is not
            modelled here, and is never sent to an LLM.
            """,
            reason="""
            With a 60-response target, any model of wellbeing is fragile, and an apparently good fit can arise by chance.
            Steinert et al. (2024) note that """ + Q("steinert2024", 3) + """. The analyses are kept to find questions worth asking
            in the full study, not to make claims now.
            """,
            significance="""
            If a pattern appears (for example, students who do not know whom to contact for money problems report lower
            wellbeing), it can shape the full study's survey and scenario bank. If nothing appears, that is expected at this size
            and is reported as such.
            """,
            rationale="""
            Repeated nested cross-validation and a permutation test are used because """ + Q("steinert2024", 0) + """, and
            """ + Q("steinert2024", 1) + """; Ghasemzadeh et al. (2024) likewise found
            that """ + Q("ghasemzadeh2024") + """. WHO-5 is modelled as a continuous percentage rather than through the screening
            cut-offs (Topp et al., 2015), which would discard information. Profiles are limited to 2–3 groups and reported
            descriptively, because larger mixtures are not identifiable at this size (*general statistical caution; no source
            checked for a specific minimum*).
            """),
        *setup("NB11", extra="""
        from sklearn.linear_model import ElasticNet
        from sklearn.model_selection import KFold, GridSearchCV, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import r2_score
        from sklearn.mixture import GaussianMixture
        from src.io_utils import save_csv
        df = pd.read_parquet(S.path("interim") / "survey_clean.parquet")
        N_PERM = S.setting("resampling", "n_perm")
        know = ["know_visa", "know_low", "know_behind", "know_disability", "know_money_housing", "know_jobs"]
        feats = know + [c for c in df.columns if c.startswith(("stress__", "barrier__"))]
        d = df.dropna(subset=["who5_pct"] + know)
        print(f"Analysable respondents: {len(d)}; features: {len(feats)}")
        """),
        md("## 3 Elastic net for WHO-5 % (REQ-11.1)\n\n### 3.1 Repeated nested cross-validation\n\nOuter 5-fold × 5 repeats; inner "
           "3-fold grid over α and the L1 ratio. Out-of-fold R² is reported for each repeat."),
        code("""
        RUN_EN = len(d) >= 50
        if RUN_EN:
            X = d[feats].fillna(0).values.astype(float); y = d.who5_pct.values.astype(float)
            grid = {"elasticnet__alpha": [0.1, 1.0, 10.0], "elasticnet__l1_ratio": [0.2, 0.5, 0.8]}
            r2s, coefs = [], []
            for rep, seed in enumerate(S.cfg["cv"]["repeat_seeds"], 1):
                inner = GridSearchCV(make_pipeline(StandardScaler(), ElasticNet(max_iter=5000)), grid, cv=KFold(3, shuffle=True, random_state=seed), scoring="r2")
                pred = cross_val_predict(inner, X, y, cv=KFold(5, shuffle=True, random_state=seed))
                r2s.append({"repeat": rep, "oof_r2": r2_score(y, pred)})
                for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
                    m = inner.fit(X[tr], y[tr]).best_estimator_; coefs.append(m[-1].coef_)
            r2s = pd.DataFrame(r2s)
            R.table(r2s, "Elastic net: out-of-fold R² per repeat (exploratory)")
            cf = pd.DataFrame(coefs, columns=feats)
            cs = pd.DataFrame({"feature": feats, "mean_coef": cf.mean().values, "share_nonzero": (cf.abs() > 1e-9).mean().values}).sort_values("mean_coef")
            top = pd.concat([cs.head(5), cs.tail(5)]).drop_duplicates("feature")
            fig, ax = plt.subplots(figsize=(6.4, 3.0))
            y_ = np.arange(len(top))
            ax.barh(y_, top.mean_coef, color=[PALETTE[0] if v >= 0 else PALETTE[7] for v in top.mean_coef], height=.6, edgecolor="white")
            ax.set_yticks(y_); ax.set_yticklabels(top.feature.str.replace("__", ": ")); ax.axvline(0, color=INK2, lw=1); ax.grid(axis="y", visible=False)
            ax.set_xlabel("Mean standardised coefficient over 25 outer fits (exploratory)")
            R.figure(fig, "Elastic net coefficients with the largest mean size (blue = higher WHO-5 %, red = lower)", data=cs)
        else:
            print(f"Skipped: {len(d)} analysable respondents, fewer than 50 (REQ-11.1).")
        """),
        md("### 3.2 Permutation test\n\nRows are independent respondents, so WHO-5 % is shuffled across respondents (repeat 1 "
           "folds, hyper-parameters fixed at the most common choice). p = (C + 1)/(N + 1)."),
        code("""
        if RUN_EN:
            best = GridSearchCV(make_pipeline(StandardScaler(), ElasticNet(max_iter=5000)), grid, cv=KFold(3, shuffle=True, random_state=SEED), scoring="r2").fit(X, y).best_params_
            est = make_pipeline(StandardScaler(), ElasticNet(max_iter=5000, alpha=best["elasticnet__alpha"], l1_ratio=best["elasticnet__l1_ratio"]))
            cv = KFold(5, shuffle=True, random_state=SEED)
            obs = r2_score(y, cross_val_predict(est, X, y, cv=cv))
            rng = np.random.default_rng(SEED)
            null = np.array([r2_score(yp, cross_val_predict(est, X, yp, cv=cv)) for yp in (rng.permutation(y) for _ in range(N_PERM))])
            p = (int((null >= obs).sum()) + 1) / (N_PERM + 1)
            pt = pd.DataFrame([{"observed_oof_r2": obs, "null_mean": null.mean(), "n_perm": N_PERM, "p_value": p, "alpha": best["elasticnet__alpha"], "l1_ratio": best["elasticnet__l1_ratio"]}])
            R.table(pt, "Elastic net permutation test (exploratory)")
            fig, ax = plt.subplots(figsize=(5.2, 2.2))
            ax.hist(null, bins=25, color=PALETTE[0], alpha=.55, edgecolor="white"); ax.axvline(obs, color=PALETTE[7], lw=2)
            ax.set_xlabel("Out-of-fold R²"); ax.set_ylabel("Permutations"); ax.grid(axis="x", visible=False)
            R.figure(fig, f"Null distribution of out-of-fold R² (bars) and the observed value (red), p = {p:.3f}", data=pd.DataFrame({"null_r2": null}))
            save_csv(S.root, r2s.assign(p_value=p, n_perm=N_PERM), S.path("tables") / "NB11_elastic_net.csv")
        """),
        md("## 4 Need profiles (REQ-11.2)\n\nGaussian mixtures with 1–3 components on the standardised \"know who to contact\" "
           "items; BIC (lower is better) and normalised entropy (closer to 1 = clearer separation). Descriptive only."),
        code("""
        if len(d) >= 40:
            Z = StandardScaler().fit_transform(d[know].values.astype(float))
            fit = []
            for k in (1, 2, 3):
                gm = GaussianMixture(k, covariance_type="diag", random_state=SEED, n_init=5).fit(Z)
                pr = gm.predict_proba(Z)
                ent = 1.0 if k == 1 else 1 - (-(pr * np.log(pr + 1e-12)).sum() / (len(Z) * np.log(k)))
                fit.append({"groups": k, "BIC": gm.bic(Z), "entropy": ent, "smallest_group": int(np.bincount(pr.argmax(1), minlength=k).min())})
            fit = pd.DataFrame(fit)
            R.table(fit, "Need profiles: fit by number of groups (descriptive, exploratory)",
                    note="A group smaller than 5 people is not described further (REQ-G11).")
            fig, ax = plt.subplots(figsize=(4.4, 2.2))
            ax.plot(fit.groups, fit.BIC, "o-", color=PALETTE[0]); ax.set_xticks([1, 2, 3]); ax.set_xlabel("Groups"); ax.set_ylabel("BIC (lower is better)")
            R.figure(fig, "BIC of Gaussian mixture profiles with 1–3 groups", data=fit)
            save_csv(S.root, fit, S.path("tables") / "NB11_profiles.csv")
        else:
            print("Skipped: fewer than 40 respondents (REQ-11.2).")
        """),
        md("## 5 Open text (REQ-11.3)\n\nA topic model (e.g. BERTopic) may be used later only as an aid to the two human coders; "
           "the human codes are the result. Open text is screened first and is never sent to an LLM. Not run in this build: "
           "`bertopic` is optional (REQ-E2) and open text is not loaded into the analysis table."),
        *assertions(6, """
        if RUN_EN:
            assert N_PERM >= 999 or S.demo, "REQ-11.1: at least 999 permutations in real mode"
            assert len(r2s) == len(S.cfg["cv"]["repeat_seeds"])
        assert "open_text" not in df.columns, "open text is not in the analysis table (REQ-P4)"
        """, "NB11"),
        references(REFS, 7),
    ]
