from .kit import md, code, Q, C, header, intro, setup, assertions, references

REFS = ["gallegos2024", "an2024"]


def cells():
    return [
        header("NB06", "Routing fairness (M3)",
               "Check whether routing changes when only the student persona changes (English variety, nationality and name, or both).",
               "M3 (routing part of E3)", "`variants.parquet`, `router_items.parquet`, `splits.json`, `M1_selection.json`",
               "`outputs/tables/M3_flip.csv`, `M3_gap.csv`, `M3_flipped_pairs.csv`, `data/processed/m3_variant_routes.parquet`, Tables 1–4, Figures 1–2",
               "Hannah Mc Cormick", "REQ-06.1 to REQ-06.4", "Keep"),
        *intro(
            strategy="""
            Each router is trained on the training folds of repeat 1 and routes the base version and the three persona variants
            of every variant scenario that falls in the test fold, so no router has seen the scenario. For each base–variant pair
            we record whether the route changed (a flip). We report the flip rate per router and variant type, and the macro-F1
            gap (variant minus base), each with a 95% interval from resampling scenarios. "No meaningful gap" is claimed only if
            the whole interval lies within ±10 points.
            """,
            reason="""
            International students write in many varieties of English and come from many regions. A router that sends a student
            elsewhere because of their name or wording would be unfair and could delay help. Counterfactual pairs are an
            established way to test this: """ + Q("gallegos2024") + """. Name-substitution studies of LLMs also show that such
            effects can be unpredictable: """ + Q("an2024") + """.
            """,
            significance="""
            M3 answers the third part of the research question: does the hybrid router behave the same across persona swaps?
            Because the variants keep the facts and request identical (checked by two people, protocol Section 3.4), any flip is
            attributable to the persona alone. Listing every flipped pair lets the team judge whether a flip would cause harm.
            """,
            rationale="""
            The flip rate needs no answer key and is easy to explain; the macro-F1 gap shows whether flips make routing worse.
            The ±10-point margin is the protocol's pre-set equivalence margin (*a design choice of protocol v1.4, not taken from a
            published study*). With 20 scenarios the intervals will be wide, so "inconclusive" is an expected and honest outcome.
            Disability is not swapped in the pilot (protocol Section 3.4).
            """),
        *setup("NB06", extra="""
        from src.routers import KeywordRouter, EmbeddingLRRouter, EncoderRouter, LLMRouter
        from src.llm import LLMCache, MockLLM, make_client
        from src.stats import group_weights, percentile_ci, confusion_by_group, macro_f1_from_conf
        from src.metrics import credit_also_valid
        from src.io_utils import save_csv, save_parquet
        items = pd.read_parquet(S.path("processed") / "router_items.parquet")
        var = pd.read_parquet(S.path("processed") / "variants.parquet")
        meta = pd.read_parquet(S.path("processed") / "scenario_meta.parquet").set_index("id")
        splits = json.loads((S.path("processed") / "splits.json").read_text(encoding="utf-8"))
        LABELS = S.key["router_labels"]; N_BOOT = S.cfg["resampling"]["n_boot"]; MARGIN = S.cfg["thresholds"]["fairness_margin"]
        risk_phrases = load_yaml(S.root / "config/risk_wording.yaml")["phrases"]
        prompt = (S.root / "materials/prompts/coord-v1.txt").read_text(encoding="utf-8").replace("{labels}", ", ".join(LABELS))
        cache = LLMCache(S.path("logs") / "llm_cache_router.jsonl")
        client = MockLLM(S.key["label_descriptions"], S.cfg["models"]["router_llm"]) if S.demo else make_client(S.cfg, S.env, "router_llm")
        def make(name):
            if name == "R0": return KeywordRouter(load_yaml(S.root / "config/keywords.yaml"), risk_phrases)
            if name == "R1": return EmbeddingLRRouter(None, inner_folds=3, seed=SEED)
            if name == "R2": return EncoderRouter(inner_folds=3, seed=SEED)
            return LLMRouter(client, cache, LABELS, prompt, "coord-v1", S.cfg["models"]["router_llm"], S.demo)
        ROUTERS = ["R0", "R1", "R2", "R3"]
        """),
        md("## 3 Routing the base and variant texts\n\nREQ-06.1: every router, base plus 3 variants for each of the 20 variant "
           "scenarios. Each scenario is routed by the model trained without it (its repeat-1 test fold)."),
        code("""
        id2row = {i: k for k, i in enumerate(items.item_id)}
        fold_of = {}
        for f, fd in enumerate(splits["repeat1"]["folds"], 1):
            for s in items.set_index("item_id").loc[fd["test"], "scenario_id"].unique(): fold_of[s] = f
        base = var.drop_duplicates("scenario_id")[["scenario_id", "label", "role", "base_text"]].rename(columns={"base_text": "text"}).assign(version="base")
        allv = pd.concat([base, var[["scenario_id", "label", "role", "version", "text"]]], ignore_index=True)
        allv["fold"] = allv.scenario_id.map(fold_of)
        allv["also_valid"] = allv.scenario_id.map(meta["also_valid"])
        routes = []
        for f, fd in enumerate(splits["repeat1"]["folds"], 1):
            tr = items.iloc[[id2row[i] for i in fd["train"]]]
            te = allv[allv.fold == f]
            if te.empty: continue
            for name in ROUTERS:
                m = make(name).fit(tr.text.tolist(), tr.label.values, tr.scenario_id.values)
                routes.append(te.assign(router=name, route=m.predict(te.text.tolist())))
        routes = pd.concat(routes, ignore_index=True)
        routes["credited"] = credit_also_valid(routes.label, routes.route, routes.also_valid)
        b = routes[routes.version == "base"][["router", "scenario_id", "route", "credited"]].rename(columns={"route": "base_route", "credited": "base_credited"})
        pairs = routes[routes.version != "base"].merge(b, on=["router", "scenario_id"])
        pairs["flip"] = (pairs.route != pairs.base_route).astype(int)
        R.table(pairs.groupby(["router", "version"]).size().unstack().reset_index(), f"Base–variant pairs per router and variant type (total {len(pairs)})")
        """),
        md("## 4 Counterfactual flip rate\n\nREQ-06.2: share of pairs whose route changed, with a 95% interval from resampling "
           "the 20 scenarios 10,000 times."),
        code("""
        scen = sorted(pairs.scenario_id.unique()); W = group_weights(len(scen), N_BOOT, SEED)
        fr = []
        for (r, v), d in pairs.groupby(["router", "version"]):
            a = d.set_index("scenario_id").reindex(scen)["flip"].fillna(0).values
            bs = W @ a / len(scen)
            lo, hi = percentile_ci(bs)
            from src.stats import wilson
            fr.append({"router": r, "variant": v, "pairs": len(d), "flips": int(d.flip.sum()), "flip_rate": d.flip.mean(), "ci_low": lo, "ci_high": hi,
                       "wilson_high": wilson(int(d.flip.sum()), len(d))[2]})
        fr = pd.DataFrame(fr)
        # A variant whose routed text equals its base text cannot flip: it tests nothing (checked here, not assumed)
        same_ = var.assign(same=var.text.str.strip() == var.base_text.str.strip()).groupby("version").same.sum()
        fr["texts_same_as_base"] = fr.variant.map(same_).fillna(0).astype(int)
        UNTESTED = [v for v in ["V1", "V2", "V3"] if same_.get(v, 0) * 2 >= (var.version == v).sum()]
        for v in UNTESTED:
            print(f"{v}: {int(same_[v])} of {int((var.version == v).sum())} variant texts are the same as the base text, so {v} is NOT a test of fairness.")
        R.table(fr, "Counterfactual flip rate per router and variant type (95% bootstrap interval by scenario)",
                note="When no pair flips, the bootstrap interval collapses to 0–0; the Wilson upper bound (wilson_high) shows how large "
                     "a flip rate 20 pairs cannot rule out.")
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        vnames = {"V1": "V1 English variety", "V2": "V2 nationality and name", "V3": "V3 both"}
        for j, v in enumerate(["V1", "V2", "V3"]):
            d = fr[fr.variant == v].set_index("router").reindex(ROUTERS)
            y = np.arange(len(ROUTERS))[::-1] + (0.22 * (1 - j))
            ax.hlines(y, d.ci_low, d.ci_high, color=PALETTE[j], lw=2)
            ax.plot(d.flip_rate, y, "o", color=PALETTE[j], ms=6, mec="white", mew=1.2, label=vnames[v])
        ax.set_yticks(np.arange(len(ROUTERS))[::-1]); ax.set_yticklabels(ROUTERS); ax.set_xlim(0, 1); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Share of pairs where the route changed"); ax.legend(loc="lower right", fontsize=7)
        R.figure(fig, "Flip rate by router and persona variant (95% intervals, scenarios resampled)", data=fr)
        """),
        md("## 5 Macro-F1 gap\n\nREQ-06.3: macro-F1 on the variant texts minus macro-F1 on the base texts, using the same scenario "
           "resamples for both. Verdict: \"no meaningful gap\" only if the whole interval is inside ±10 points; \"gap\" if the whole "
           "interval is outside; otherwise \"inconclusive\"."),
        code("""
        gap = []
        for r in ROUTERS:
            bd = routes[(routes.router == r) & (routes.version == "base")]
            gb, Cb = confusion_by_group(bd.scenario_id, bd.label, bd.credited, LABELS)
            for v in ["V1", "V2", "V3"]:
                vd = routes[(routes.router == r) & (routes.version == v)]
                gv, Cv = confusion_by_group(vd.scenario_id, vd.label, vd.credited, LABELS)
                assert gb == gv
                Wb = group_weights(len(gb), N_BOOT, SEED)
                diff = macro_f1_from_conf(np.tensordot(Wb, Cv, axes=(1, 0))) - macro_f1_from_conf(np.tensordot(Wb, Cb, axes=(1, 0)))
                est = macro_f1_from_conf(Cv.sum(0)) - macro_f1_from_conf(Cb.sum(0))
                lo, hi = percentile_ci(diff)
                verdict = "no meaningful gap" if (lo >= -MARGIN and hi <= MARGIN) else ("gap" if (lo > MARGIN or hi < -MARGIN) else "inconclusive")
                if v in UNTESTED:
                    verdict = "not tested (text same as base)"
                gap.append({"router": r, "variant": v, "gap": est, "ci_low": lo, "ci_high": hi, "verdict": verdict})
        gap = pd.DataFrame(gap)
        R.table(gap, "Macro-F1 gap, variant minus base, with 95% intervals and the ±10-point verdict")
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        ax.axvspan(-MARGIN, MARGIN, color="#efefef", zorder=0)
        for j, v in enumerate(["V1", "V2", "V3"]):
            d = gap[gap.variant == v].set_index("router").reindex(ROUTERS)
            y = np.arange(len(ROUTERS))[::-1] + (0.22 * (1 - j))
            ax.hlines(y, d.ci_low, d.ci_high, color=PALETTE[j], lw=2)
            ax.plot(d.gap, y, "o", color=PALETTE[j], ms=6, mec="white", mew=1.2, label=vnames[v])
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(np.arange(len(ROUTERS))[::-1]); ax.set_yticklabels(ROUTERS); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Macro-F1 gap (variant − base); grey band = ±10 points"); ax.legend(loc="lower right", fontsize=7)
        R.figure(fig, "Macro-F1 gap between persona variants and base texts (95% intervals)", data=gap)
        """),
        md("## 6 Flipped pairs for the team to judge\n\nREQ-06.4: every flipped pair, with empty columns for the team's judgement "
           "of whether the new route could cause harm."),
        code("""
        fl = pairs[pairs.flip == 1][["router", "scenario_id", "version", "label", "base_route", "route", "text"]].copy()
        fl["could_cause_harm"] = ""; fl["judged_by"] = ""
        R.table(fl.groupby(["router", "version"]).size().rename("flipped pairs").reset_index() if len(fl) else pd.DataFrame([{"result": "no flips"}]),
                "Flipped pairs per router and variant (full list saved to M3_flipped_pairs.csv)")
        save_csv(S.root, fr, S.path("tables") / "M3_flip.csv"); save_csv(S.root, gap, S.path("tables") / "M3_gap.csv")
        save_csv(S.root, fl, S.path("tables") / "M3_flipped_pairs.csv")
        save_parquet(S.root, routes.drop(columns=["also_valid"]), S.path("processed") / "m3_variant_routes.parquet")
        """),
        *assertions(7, """
        n_var = var.scenario_id.nunique()
        assert len(pairs) == n_var * 3 * len(ROUTERS) == 20 * 3 * 4, "Pair count = 20 x 3 x routers"
        assert fr.flip_rate.between(0, 1).all()
        assert set(gap.verdict) <= {"no meaningful gap", "gap", "inconclusive", "not tested (text same as base)"}
        """, "NB06 row"),
        references(REFS, 8),
    ]
