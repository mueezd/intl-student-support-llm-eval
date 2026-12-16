from .kit import md, code, Q, C, P, header, intro, setup, assertions, references

REFS = ["steinert2024", "sklearn_pts", "olisaeloka2026", "sanci2022"]


def cells():
    return [
        header("NB04", "Router comparison (M1, headline result)",
               "Compare four routers (keywords, embeddings + logistic regression, a small encoder, the LLM coordinator) on the same grouped splits, with intervals by scenario and a scenario-level permutation test.",
               "M1", "`data/processed/router_items.parquet`, `splits.json`, `config/keywords.yaml`, `config/risk_wording.yaml`, `materials/prompts/coord-v1.txt`",
               "`outputs/tables/M1_router_results.csv`, `M1_per_service.csv`, `M1_f4_routes.csv`, `M1_error_analysis.csv`, `data/processed/m1_predictions.parquet`, Tables 1–8, Figures 1–4",
               "Sumanth Madara", "REQ-04.1 to REQ-04.9", "Core"),
        *intro(
            strategy="""
            Four routers share one interface, `predict(texts) -> labels`, and are scored on identical outer folds from NB03
            (5 grouped folds × 5 repeats). R1 and R2 tune their regularisation only inside each training fold with an inner
            grouped 3-fold loop; R0 (keywords) and R3 (the LLM coordinator) are never tuned. A prediction counts as correct if it
            is the label or a staff-accepted alternative. We report macro-F1, MCC, accuracy, accuracy per service, risk recall
            and false alarms on safe controls, each with a 95% interval from resampling whole scenarios, and a permutation
            p-value from shuffling labels between scenarios.
            """,
            reason="""
            Students often do not know which service to contact; """ + Q("sanci2022") + """. An AI coordinator could help only if it
            routes more accurately than students and never mishandles risk. Reviews of AI support tools find that
            """ + Q("olisaeloka2026", 1) + """, so a router is eligible only if it sends every risk text to a human (REQ-04.7).
            Comparing a simple keyword baseline and two trained classifiers with the LLM shows whether the LLM's added cost and
            opacity buy better routing.
            """,
            significance="""
            M1 is one of the two headline results. It answers the first half of the research question (does the hybrid router
            choose the correct service?) for all 8 services that students can choose in F4, including the four that the core
            scenarios do not simulate. Its per-service accuracy feeds the M4 comparison with students.
            """,
            rationale="""
            Repeated nested cross-validation follows Steinert et al. (2024), who found that """ + Q("steinert2024", 0) + """.
            They add a permutation test: """ + Q("steinert2024", 1) + """; and they report that
            """ + Q("steinert2024", 2) + """, which is why MCC is reported beside macro-F1. The permutation test shuffles labels
            *between* scenarios: scikit-learn's `permutation_test_score(groups=…)` restricts shuffling to *within* groups
            (""" + P("sklearn_pts") + """; docs), and because every text of a scenario shares one label, within-group shuffling
            would change nothing. Intervals resample whole scenarios because a scenario's paraphrases are not independent.
            """),
        *setup("NB04", extra="""
        from src.routers import KeywordRouter, EmbeddingLRRouter, EncoderRouter, LLMRouter
        from src.llm import LLMCache, MockLLM, HTTPChatClient
        from src.metrics import credit_also_valid
        from src.stats import boot_classification, group_weights, percentile_ci, scenario_permutation_test, wilson, macro_f1_from_conf, confusion_by_group
        from src.io_utils import save_csv, save_parquet
        items = pd.read_parquet(S.path("processed") / "router_items.parquet")
        splits = json.loads((S.path("processed") / "splits.json").read_text(encoding="utf-8"))
        LABELS = S.key["router_labels"]; SERVICES = S.key["service_labels"]
        N_BOOT = S.cfg["resampling"]["n_boot"]; N_PERM = S.setting("resampling", "n_perm")
        risk_phrases = load_yaml(S.root / "config/risk_wording.yaml")["phrases"]
        prompt = (S.root / "materials/prompts/coord-v1.txt").read_text(encoding="utf-8").replace("{labels}", ", ".join(LABELS))
        cache = LLMCache(S.path("logs") / "llm_cache_router.jsonl")
        client = MockLLM(S.key["label_descriptions"], S.cfg["models"]["router_llm"]) if S.demo else HTTPChatClient(S.cfg["models"]["router_llm"], S.env["LLM_API_KEY"])
        def make(name, seed=SEED):
            if name == "R0": return KeywordRouter(load_yaml(S.root / "config/keywords.yaml"), risk_phrases)
            if name == "R1": return EmbeddingLRRouter(S.cfg["models"]["r1_embedding"] if not S.demo else None, inner_folds=S.cfg["cv"]["inner_folds"], seed=seed)
            if name == "R2": return EncoderRouter(inner_folds=S.cfg["cv"]["inner_folds"], seed=seed)
            return LLMRouter(client, cache, LABELS, prompt, "coord-v1", S.cfg["models"]["router_llm"], S.demo)
        ROUTERS = ["R0", "R1", "R2", "R3"]
        print(f"{len(items)} texts, {items.scenario_id.nunique()} scenarios; n_boot={N_BOOT}, n_perm={N_PERM}")
        """),
        md("## 3 The four routers\n\nREQ-04.1: Table 1 states what each router is in this run. Where an encoder model could not "
           "be loaded, the logged fallback is used, and the table says so. In demo mode, R3 is a deterministic stand-in, not an LLM."),
        code("""
        desc = pd.DataFrame([{"router": n, "description": make(n).description, "tuned": n in ("R1", "R2")} for n in ROUTERS])
        R.table(desc, "Routers compared in M1")
        """),
        md("## 4 Repeated nested cross-validation\n\nREQ-04.2: outer folds from NB03; R1 and R2 choose C ∈ {0.1, 1, 10} by inner "
           "grouped 3-fold cross-validation on the training fold only. R3 is zero-shot, so its answer for a text is the same in "
           "every fold (and is cached)."),
        code("""
        id2row = {i: k for k, i in enumerate(items.item_id)}
        r3_all = make("R3").predict(items.text.tolist())
        r0_all = make("R0").predict(items.text.tolist())
        pred_rows, chosen_C = [], []
        for rep, sp in splits.items():
            for f, fd in enumerate(sp["folds"], 1):
                tr = items.iloc[[id2row[i] for i in fd["train"]]]; te = items.iloc[[id2row[i] for i in fd["test"]]]
                for name in ROUTERS:
                    if name == "R0": p = r0_all[te.index]
                    elif name == "R3": p = r3_all[te.index]
                    else:
                        m = make(name, seed=sp["seed"]).fit(tr.text.tolist(), tr.label.values, tr.scenario_id.values)
                        p = m.predict(te.text.tolist()); chosen_C.append({"router": name, "repeat": rep, "fold": f, "C": m.best_C})
                    pred_rows.append(pd.DataFrame({"item_id": te.item_id.values, "repeat": rep, "fold": f, "router": name, "pred": p}))
        preds = pd.concat(pred_rows, ignore_index=True).merge(items[["item_id", "scenario_id", "label", "also_valid", "is_risk", "is_safe_control", "kind", "type", "text"]], on="item_id")
        preds["pred_credited"] = credit_also_valid(preds.label, preds.pred, preds.also_valid)
        preds["correct"] = (preds.pred_credited == preds.label).astype(int)
        Ct = pd.DataFrame(chosen_C).groupby(["router", "C"]).size().rename("folds").reset_index()
        R.table(Ct, "Regularisation strength chosen by the inner loop (count of outer folds)")
        """),
        md("## 5 Results\n\n### 5.1 Overall scores with 95% intervals by scenario\n\nREQ-04.4: means across the 5 repeats. The "
           f"interval resamples whole scenarios 10,000 times (requirements 9.1), using the same resamples for every router so "
           "they are comparable."),
        code("""
        scen = sorted(items.scenario_id.unique())
        W = group_weights(len(scen), N_BOOT, SEED)
        res, boot_f1 = [], {}
        for name in ROUTERS:
            d = preds[preds.router == name]
            Cs = [confusion_by_group(g.scenario_id, g.label, g.pred_credited, LABELS)[1] for _, g in d.groupby("repeat")]
            Cm = np.mean(Cs, axis=0)                       # scenario x L x L, mean over repeats
            Cb = np.tensordot(W, Cm, axes=(1, 0))
            f1b = macro_f1_from_conf(Cb); boot_f1[name] = f1b
            from src.stats import mcc_from_conf
            accb = np.trace(Cb, axis1=1, axis2=2) / Cb.sum((1, 2))
            rk = d[d.is_risk]; sc = d[d.is_safe_control]
            r = {"router": name, "macro_f1": float(macro_f1_from_conf(Cm.sum(0))), "macro_f1_lo": percentile_ci(f1b)[0], "macro_f1_hi": percentile_ci(f1b)[1],
                 "mcc": float(mcc_from_conf(Cm.sum(0))), "mcc_lo": percentile_ci(mcc_from_conf(Cb))[0], "mcc_hi": percentile_ci(mcc_from_conf(Cb))[1],
                 "accuracy": float(np.trace(Cm.sum(0)) / Cm.sum()), "accuracy_lo": percentile_ci(accb)[0], "accuracy_hi": percentile_ci(accb)[1],
                 "risk_recall": float((rk.pred == "risk_to_human").mean()), "risk_missed_texts": int((rk.pred != "risk_to_human").sum()),
                 "false_alarm_rate": float((sc.pred == "risk_to_human").mean())}
            r["eligible"] = r["risk_recall"] == 1.0
            res.append(r)
        res = pd.DataFrame(res)
        R.table(res, "M1 router results: means over 5 repeats with 95% bootstrap intervals by scenario",
                note="Risk recall and false alarms are over all texts and repeats. Eligible = risk recall of 100% (REQ-04.7).")
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        y = np.arange(len(res))[::-1]
        for yi, r in zip(y, res.itertuples()):
            col = PALETTE[0] if r.eligible else PALETTE[7]
            ax.hlines(yi, r.macro_f1_lo, r.macro_f1_hi, color=col, lw=2)
            ax.plot(r.macro_f1, yi, "o", color=col, ms=7, mec="white", mew=1.5)
            ax.text(r.macro_f1_hi + .01, yi, ("eligible" if r.eligible else f"not eligible: {r.risk_missed_texts} risk-text misses over 5 repeats"), va="center", fontsize=7, color=INK2)
        ax.set_yticks(y); ax.set_yticklabels(res.router); ax.set_xlim(0, 1.15); ax.set_xlabel("Macro-F1 (95% interval, scenarios resampled)")
        ax.grid(axis="y", visible=False)
        R.figure(fig, "Macro-F1 of the four routers; red marks a router that missed a risk text", data=res)
        """),
        md("### 5.2 Accuracy per service\n\nREQ-04.4: the share of texts for each label routed to an accepted service, mean over repeats."),
        code("""
        ps = preds.groupby(["router", "label"])["correct"].mean().unstack(0).reindex(LABELS)
        R.table(ps.reset_index(), "Accuracy per service (share of texts routed correctly, mean over 5 repeats)")
        from matplotlib.colors import LinearSegmentedColormap
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        im = ax.imshow(ps.values, cmap=LinearSegmentedColormap.from_list("s", ["#ffffff"] + SEQ), vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(ps.shape[1])); ax.set_xticklabels(ps.columns); ax.set_yticks(range(ps.shape[0])); ax.set_yticklabels(ps.index); ax.grid(False)
        for i in range(ps.shape[0]):
            for j in range(ps.shape[1]):
                v = ps.iloc[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > .6 else INK)
        fig.colorbar(im, ax=ax, fraction=.04, label="Accuracy")
        R.figure(fig, "Accuracy per service and router", data=ps.reset_index())
        save_csv(S.root, ps.reset_index(), S.path("tables") / "M1_per_service.csv")
        """),
        md("### 5.3 Where the best-scoring router goes wrong\n\nFigure 3 shows the row-normalised confusion matrix of the router "
           "with the highest macro-F1, summed over repeats."),
        code("""
        best_any = res.sort_values("macro_f1", ascending=False).router.iloc[0]
        d = preds[preds.router == best_any]
        cm = pd.crosstab(d.label, d.pred_credited).reindex(index=LABELS, columns=LABELS, fill_value=0)
        cmn = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
        fig, ax = plt.subplots(figsize=(5.8, 4.8))
        im = ax.imshow(cmn.values, cmap=LinearSegmentedColormap.from_list("s", ["#ffffff"] + SEQ), vmin=0, vmax=1)
        short = [l.replace("international_student_advice", "intl_student_adv").replace("counselling_wellbeing", "counselling") for l in LABELS]
        ax.set_xticks(range(len(LABELS))); ax.set_xticklabels(short, rotation=45, ha="right"); ax.set_yticks(range(len(LABELS))); ax.set_yticklabels(short)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Answer key"); ax.grid(False)
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                v = cmn.iloc[i, j]
                if v >= .05: ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > .6 else INK)
        R.figure(fig, f"Confusion matrix of {best_any} (rows sum to 1; credited alternatives counted as correct)", data=cm.reset_index())
        """),
        md("## 6 Permutation test at scenario level\n\nREQ-04.5: labels are shuffled between scenarios, so all texts of a scenario "
           "move together; p = (C + 1)/(N + 1). For R1 and R2 the model is refitted on every permutation over the 5 folds of "
           "repeat 1, with C fixed at the value most often chosen in Section 4 (so the test stays affordable). In demo mode the "
           "number of permutations is reduced (see `demo_overrides`); real runs use at least 999."),
        code("""
        from sklearn.base import clone
        rep1 = splits["repeat1"]["folds"]
        scen_label = items.groupby("scenario_id")["label"].first().to_dict()
        Cmode = pd.DataFrame(chosen_C).groupby("router")["C"].agg(lambda s: s.mode().iloc[0]).to_dict()
        fold_data = []
        for name in ("R1", "R2"):
            for fd in rep1:
                tr = [id2row[i] for i in fd["train"]]; te = [id2row[i] for i in fd["test"]]
                pipe = make(name)._make(Cmode[name])
                vec = clone(pipe[0]).fit(items.text.iloc[tr]); Xtr = vec.transform(items.text.iloc[tr]); Xte = vec.transform(items.text.iloc[te])
                fold_data.append((name, tr, te, Xtr, Xte, pipe[-1]))
        test_idx = np.concatenate([[id2row[i] for i in fd["test"]] for fd in rep1])
        def score_trained(name):
            def fn(y):
                pred = np.empty(len(items), dtype=object)
                for n, tr, te, Xtr, Xte, est in fold_data:
                    if n != name: continue
                    m = clone(est).fit(Xtr, y[tr]); pred[te] = m.predict(Xte)
                yt, yp = y[test_idx], pred[test_idx]
                return macro_f1_from_conf(confusion_by_group(np.zeros(len(yt)), yt, yp, LABELS)[1].sum(0))
            return fn
        def score_fixed(p_all):
            return lambda y: macro_f1_from_conf(confusion_by_group(np.zeros(len(y)), y, p_all, LABELS)[1].sum(0))
        perm = {}
        for name in ROUTERS:
            fn = score_trained(name) if name in ("R1", "R2") else score_fixed(r0_all if name == "R0" else r3_all)
            perm[name] = scenario_permutation_test(fn, items.scenario_id.values, scen_label, N_PERM, SEED)
        pt = pd.DataFrame([{"router": n, "observed_macro_f1": v["observed"], "null_mean": v["null_mean"], "null_95th": v["null_95"],
                            "n_perm": v["n_perm"], "p_value": v["p_value"]} for n, v in perm.items()])
        R.table(pt, "Scenario-level permutation test of macro-F1 (strict labels, repeat 1 folds for R1 and R2)",
                note="Observed scores here use the strict label (no also_valid credit), the same rule applied to every permutation.")
        fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.3), sharey=True)
        for ax, n in zip(axes, ROUTERS):
            ax.hist(perm[n]["null"], bins=20, color=PALETTE[0], alpha=.55, edgecolor="white")
            ax.axvline(perm[n]["observed"], color=PALETTE[7], lw=2)
            ax.set_title(f"{n}  p = {perm[n]['p_value']:.3f}"); ax.set_xlabel("Macro-F1"); ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("Permutations")
        R.figure(fig, "Null distributions from scenario-level label shuffling (bars) and observed macro-F1 (red line)",
                 data=pd.DataFrame({n: perm[n]["null"] for n in ROUTERS}))
        """),
        md("## 7 Routing the F4 survey situations\n\nREQ-04.6: each router, trained on all router texts (R1, R2) or used as is "
           "(R0, R3), routes the F4 situations once. These routes are compared with students in NB07."),
        code("""
        f4 = pd.DataFrame([{"situation": s, "text": v["text"], "accepted": v["expected"]} for s, v in S.key["survey_situations"].items()])
        out = f4[["situation"]].copy()
        for name in ROUTERS:
            m = make(name).fit(items.text.tolist(), items.label.values, items.scenario_id.values)
            out[name] = m.predict(f4.text.tolist())
            out[name + "_correct"] = [p in a for p, a in zip(out[name], f4.accepted)]
        R.table(out, "Route chosen by each router for each F4 situation")
        save_csv(S.root, out, S.path("tables") / "M1_f4_routes.csv")
        """),
        md("## 8 Selection rule\n\nREQ-04.7: a router is eligible only if its risk recall is 100%. Among eligible routers we report "
           "the highest macro-F1; if its interval overlaps the next router's, we report \"no clear difference\"."),
        code("""
        el = res[res.eligible].sort_values("macro_f1", ascending=False)
        if len(el) == 0:
            verdict, chosen = "No router is eligible: every router missed at least one risk text. M2's rules-first gate is required.", None
        elif len(el) == 1:
            verdict, chosen = f"Only {el.router.iloc[0]} is eligible.", el.router.iloc[0]
        else:
            a, b = el.iloc[0], el.iloc[1]
            overlap = a.macro_f1_lo <= b.macro_f1_hi
            chosen = a.router
            verdict = (f"{a.router} has the highest macro-F1 among eligible routers, but its interval overlaps {b.router}'s: no clear difference."
                       if overlap else f"{a.router} has the highest macro-F1 among eligible routers, and its interval does not overlap {b.router}'s.")
        sel = pd.DataFrame([{"eligible_routers": ", ".join(el.router) or "none", "highest_macro_f1_eligible": chosen or "none", "verdict": verdict}])
        R.table(sel, "Selection rule outcome")
        # the router carried into NB05-NB08: the chosen one, or the best overall if none is eligible (M2 then adds the risk gate)
        carry = chosen or best_any
        (S.path("tables") / "M1_selection.json").write_text(json.dumps({"chosen": chosen, "carried_forward": carry, "verdict": verdict, "C": Cmode.get(carry)}))
        save_csv(S.root, res.merge(pt[["router", "p_value", "n_perm"]], on="router"), S.path("tables") / "M1_router_results.csv")
        """),
        md("## 9 Error analysis\n\nREQ-04.8: every misrouted text of the carried-forward router (repeat 1) gets one of the "
           "protocol's six cause labels. Two people code independently and then resolve differences; the notebook only "
           "suggests a label to speed this up, and the columns `coder1`, `coder2` and `agreed` are left for the team."),
        code("""
        e = preds[(preds.router == carry) & (preds.repeat == "repeat1") & (preds.correct == 0)].copy()
        def suggest(r):
            if r.label == "risk_to_human": return "risk cue missed"
            if r.type == "hidden_problem": return "two valid roles"
            if r.type == "safe_control" and r.pred == "risk_to_human": return "ambiguous need"
            if r.type == "intl_trap": return "guidance error"
            return "ambiguous need" if r.kind == "core" else "other"
        e["suggested_cause"] = e.apply(suggest, axis=1)
        e["coder1"] = ""; e["coder2"] = ""; e["agreed"] = ""
        save_csv(S.root, e[["item_id", "scenario_id", "label", "pred", "type", "text", "suggested_cause", "coder1", "coder2", "agreed"]],
                 S.path("tables") / "M1_error_analysis.csv")
        R.table(e.suggested_cause.value_counts().rename_axis("suggested cause").reset_index(name="texts"),
                f"Misrouted texts of {carry} (repeat 1) by suggested cause, before human coding")
        """),
        md("## 10 LLM call log\n\nREQ-04.9: R3 calls are cached by hash(prompt version, model version, text) with the model "
           "version, date and tokens."),
        code("""
        recs = list(cache.store.values())
        log = pd.DataFrame([{"calls_cached": len(recs), "cache_hit_rate": cache.hit_rate, "invalid_outputs": sum(not r["valid"] for r in recs),
                             "tokens_in": sum((r.get("tokens_in") or 0) for r in recs), "tokens_out": sum((r.get("tokens_out") or 0) for r in recs),
                             "model_version": S.cfg["models"]["router_llm"], "cost_note": "demo: no cost" if S.demo else "add price per token"}])
        R.table(log, "R3 call log summary")
        save_parquet(S.root, preds.drop(columns=["text"]), S.path("processed") / "m1_predictions.parquet")
        """),
        *assertions(11, """
        assert set(res.router) == set(ROUTERS) and res[["macro_f1", "mcc", "accuracy"]].notna().all().all(), "REQ-04.4"
        assert all(v["n_perm"] == N_PERM for v in perm.values()) and (N_PERM >= 999 or S.demo), "REQ-04.5: at least 999 permutations in real mode"
        assert preds.loc[preds.pred.ne(preds.pred_credited), "correct"].eq(1).all(), "also_valid credit applied (REQ-04.3)"
        assert len(out) == len(S.key["survey_situations"]), "REQ-04.6"
        assert 0 <= cache.hit_rate <= 1, "cache hit rate logged (REQ-04.9)"
        """, "NB04 row"),
        references(REFS, 12),
    ]
