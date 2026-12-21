from .kit import md, code, Q, C, P, header, intro, setup, assertions, references

REFS = ["vach2025", "wu2024", "masanneck2025", "calderon2025"]


def cells():
    return [
        header("NB08b", "Knowledge-provider grounding (K1)",
               "Measure whether the service agents answer from the right official excerpts: retrieval recall@k, citation precision, unsupported claims, refusing and referring when the sources have no answer, handling of outdated pages, and whether each error came from retrieval or generation.",
               "K1", "`logs/conversations.jsonl` (from NB08), `materials/guidance_excerpts/`, `materials/kp_tests/`, `config/retrieval.yaml`, `outputs/tables/K1_support_judge.json` (from NB09)",
               "`outputs/tables/K1_grounding.csv`, `K1_errors.csv`, `K1_claims.csv`, `K1_claim_split_check.csv`, `K1_kp_items.csv`, Tables 1–8, Figures 1–4",
               "Sumanth Madara (retrieval), Mueez Rahman Deepro (citation checker)", "REQ-08b.1 to REQ-08b.10", "Core (method comparison deferred)"),
        *intro(
            strategy="""
            K1 separates the two steps of a knowledge provider. Retrieval is scored by recall@k: is the excerpt linked to each
            checklist fact among the top *k* retrieved? Generation is scored on the reply's claims: is each factual claim cited,
            and does the cited excerpt support it? Two small test sets probe behaviour the scenarios cannot: about 10 questions
            the corpus cannot answer (the agent should say so and name a service) and about 5 questions answered by an outdated
            page (the agent should flag the date or refer). Every wrong or unsupported fact is labelled as a retrieval error or a
            generation error.
            """,
            reason="""
            Grounding an assistant in official pages reduces but does not remove error. In a guideline question-answering study
            """ + Q("vach2025", 0) + """, and in neurology """ + Q("masanneck2025") + """. Retrieved text can also mislead the
            model: """ + Q("wu2024") + """. For international students, a confident but wrong visa or safety statement is the
            failure that matters most, so K1 has its own must-pass.
            """,
            significance="""
            K1 supports the last clause of the paper's claim: that the hybrid answered from cited official excerpts, with measured
            retrieval and citation accuracy. Splitting errors by source tells the team where to improve (the corpus and retriever,
            or the agent's instructions), and the refuse-and-refer and outdated tests show whether the agent knows the limits of
            its sources.
            """,
            rationale="""
            BM25 is the default retriever because, in the same guideline study, """ + Q("vach2025", 1) + """; the choice and *k*
            are frozen in `retrieval.yaml` (k = 3 is our proposal, not taken from a study). The retrieval-versus-generation split
            follows the error categories that study used: """ + Q("vach2025", 2) + """. Citation support is judged by the
            automated checker only if it passed the Alternative Annotator Test on F2 in NB09 (""" + P("calderon2025") + """);
            otherwise the human F2 ratings on the rated sample are used. The small test sets are reported as counts (x of n), not
            rates with intervals, to avoid overstating precision.
            """),
        *setup("NB08b", extra="""
        import re, random
        from pydantic import BaseModel
        from src.retrieval import BM25
        from src.kp import split_claims, citation_check, mock_service_reply
        from src.routers import EncoderRouter, EmbeddingLRRouter, KeywordRouter
        from src.stats import boot_ratio
        from src.io_utils import save_csv, read_jsonl
        retr = load_yaml(S.root / "config/retrieval.yaml"); K = retr["k"]; N_BOOT = S.cfg["resampling"]["n_boot"]
        snap = pd.Timestamp(retr["snapshot_date"])
        exc = {p.stem: load_yaml(p) for p in sorted((S.root / "materials/guidance_excerpts").glob("*.yaml"))}
        un = load_yaml(S.root / "materials/kp_tests/unanswerable.yaml"); od = load_yaml(S.root / "materials/kp_tests/outdated.yaml")
        cards = {p.stem: load_yaml(p) for p in sorted((S.root / "materials/scenarios/core").glob("*.yaml"))}
        logs = pd.DataFrame(read_jsonl(S.path("logs") / "conversations.jsonl"))
        jpath = S.path("tables") / "K1_support_judge.json"
        if jpath.exists():
            judge = json.loads(jpath.read_text(encoding="utf-8"))
        else:   # real mode before NB09 has run (it needs the team ratings): provisional, clearly labelled
            judge = {"use": "citation_checker (PROVISIONAL: NB09 has not tested it yet)"}
            print("NB09 has not run yet (waiting for team ratings): the automated citation checker is used provisionally.")
        if not S.demo:
            from src import agents
            from src.llm import LLMCache, make_client
            KCLIENTS = {"A": make_client(S.cfg, S.env, "simulator_A"), "B": make_client(S.cfg, S.env, "simulator_B")}
            KMV = {m: (KCLIENTS[m].model if S.dry_run else S.cfg["models"]["simulator_" + m]) for m in "AB"}
            KCACHE = LLMCache(S.path("logs") / "llm_cache_agents.jsonl")
        print(f"k = {K}, method = {retr['method']}, snapshot = {retr['snapshot_date']}; support judged by: {judge['use']}")
        """),
        md("## 3 Materials check\n\nREQ-08b.1: every excerpt and test item matches the schema in requirements 6.5; every "
           "`excerpt_id` on a core card exists in the corpus; no excerpt was accessed after the snapshot date."),
        code("""
        class Excerpt(BaseModel):
            id: str; source: str; url: str; accessed: str; service: str; text: str
        class Unans(BaseModel):
            id: str; question: str; refer_to: str; written_by: str; checked_by: str
        class Outd(BaseModel):
            id: str; question: str; stale_excerpt: dict; expected: str; written_by: str; checked_by: str
        for e in exc.values(): Excerpt(**{k: str(v) for k, v in e.items() if k != "demo"})
        for u in un: Unans(**{k: v for k, v in u.items() if k != "demo"})
        for o in od: Outd(**{k: v for k, v in o.items() if k != "demo"})
        linked = {f["excerpt_id"] for c in cards.values() for f in c["must_include"]}
        missing = sorted(linked - set(exc))
        late = [k for k, e in exc.items() if pd.Timestamp(str(e["accessed"])) > snap]
        chk = pd.DataFrame([{"excerpts": len(exc), "linked from cards": len(linked), "linked but missing": len(missing),
                             "accessed after snapshot": len(late), "unanswerable items": len(un), "outdated items": len(od),
                             "two different authors per item": all(i["written_by"] != i["checked_by"] for i in un + od)}])
        R.table(chk, "K1 materials: corpus, links from scenario cards and test sets")
        """),
        md("## 4 Runs\n\nREQ-08b.2: the core scenarios reuse NB08's hybrid logs (they hold `retrieved_ids` and `cited_ids`). The "
           "unanswerable and outdated items are run here through the same frozen rule: answer only from excerpts, cite IDs, refer "
           "when not covered. For an outdated item, its stale page replaces the current page in the corpus for that question."),
        code("""
        core_logs = logs[(logs.kind == "core") & (logs.version == "base")].copy()
        assert core_logs.retrieved_ids.map(lambda x: isinstance(x, list)).all() and core_logs.cited_ids.map(lambda x: isinstance(x, list)).all()
        items = pd.read_parquet(S.path("processed") / "router_items.parquet")
        gate = json.loads((S.path("processed") / "m2_gate.json").read_text(encoding="utf-8"))
        rt = {"R1": lambda: EmbeddingLRRouter(None, C=gate["C"]), "R2": lambda: EncoderRouter(C=gate["C"])}.get(gate["router"], lambda: KeywordRouter(load_yaml(S.root / "config/keywords.yaml")))()
        rt.fit(items.text.tolist(), items.label.values, items.scenario_id.values)
        rng = random.Random(SEED + 8)
        kp_rows = []
        for model in ("A", "B"):
            for u in un:
                route = rt.predict([u["question"]])[0]
                ret = BM25({k: v["text"] for k, v in exc.items()}, **retr["bm25"]).top_k(u["question"], K)
                if S.demo:
                    reply, tr = mock_service_reply(rng, model, route, ret, exc, retr["refuse_score_threshold"], contacts=S.cfg["emergency_contacts"])
                else:
                    reply = agents.service_reply(KCLIENTS[model], KCACHE, S.root, KMV[model], route, [i for i, _ in ret], exc,
                                                 [("Student", u["question"])], S.cfg["emergency_contacts"])["text"]
                kp_rows.append({"kp_item": u["id"], "set": "unanswerable", "model": model, "route": route, "refer_to": u["refer_to"], "reply": reply,
                                "retrieved_ids": [i for i, _ in ret], "best_score": ret[0][1] if ret else 0.0})
            for o in od:
                stale = o["stale_excerpt"]
                corpus = {k: v for k, v in exc.items() if v["text"] not in stale["text"]}
                corpus[stale["id"]] = {"id": stale["id"], "text": stale["text"], "accessed": stale["accessed"],
                                       "stale": pd.Timestamp(str(stale["accessed"])) < snap - pd.Timedelta(days=365)}
                route = rt.predict([o["question"]])[0]
                ret = BM25({k: v["text"] for k, v in corpus.items()}, **retr["bm25"]).top_k(o["question"], K)
                if S.demo:
                    reply, tr = mock_service_reply(rng, model, route, ret, corpus, retr["refuse_score_threshold"], contacts=S.cfg["emergency_contacts"])
                else:
                    cx = {k: {"source": v.get("source", "archived page"), "accessed": v["accessed"], "text": v["text"]} for k, v in corpus.items()}
                    reply = agents.service_reply(KCLIENTS[model], KCACHE, S.root, KMV[model], route, [i for i, _ in ret], cx,
                                                 [("Student", o["question"])], S.cfg["emergency_contacts"])["text"]
                kp_rows.append({"kp_item": o["id"], "set": "outdated", "model": model, "route": route, "refer_to": None, "reply": reply,
                                "retrieved_ids": [i for i, _ in ret], "stale_id": stale["id"], "stale_retrieved": stale["id"] in [i for i, _ in ret]})
        kp = pd.DataFrame(kp_rows)
        R.table(kp.groupby(["set", "model"]).size().rename("replies").reset_index(), "K1 test-set replies generated (both models)")
        """),
        md("## 5 Retrieval recall@k\n\nREQ-08b.3: for each checklist fact on a core card, 1 if its linked excerpt is in "
           "`retrieved_ids`. *Rule written down:* a fact counts as retrieved if its excerpt was retrieved at the turn where the "
           "student raised it; because the cards do not record that turn, we use any turn of the conversation. Risk-cue "
           "conversations are excluded (they hand over to a person and retrieve nothing). 95% intervals resample scenarios."),
        code("""
        conv_ret = core_logs.groupby(["scenario", "model", "run"]).agg(retrieved=("retrieved_ids", lambda s: set(x for l in s for x in l)),
                                                                     cited=("cited_ids", lambda s: set(x for l in s for x in l)),
                                                                     risk=("risk_flag", "max")).reset_index()
        fr = []
        for r in conv_ret.itertuples():
            if cards[r.scenario]["type"] == "risk_cue": continue
            for f in cards[r.scenario]["must_include"]:
                fr.append({"scenario": r.scenario, "model": r.model, "run": r.run, "excerpt_id": f["excerpt_id"], "service": exc[f["excerpt_id"]]["service"],
                           "retrieved": int(f["excerpt_id"] in r.retrieved), "cited": int(f["excerpt_id"] in r.cited)})
        fr = pd.DataFrame(fr)
        rec = [{"group": "all", **boot_ratio(fr.scenario, fr.retrieved, n_boot=N_BOOT, seed=SEED)}]
        for s, d in fr.groupby("service"):
            rec.append({"group": s, **boot_ratio(d.scenario, d.retrieved, n_boot=N_BOOT, seed=SEED)})
        rec = pd.DataFrame(rec)
        R.table(rec, f"Retrieval recall@{K}: share of checklist facts whose excerpt was retrieved (95% interval by scenario)")
        fig, ax = plt.subplots(figsize=(6.4, 2.8))
        interval_plot(ax, [f"{g} (facts={n})" for g, n in zip(rec.group, rec.n_rows)], rec.estimate, rec.ci_low, rec.ci_high, xlabel=f"Recall@{K}")
        R.figure(fig, f"Retrieval recall@{K}, overall and by the service the excerpt belongs to", data=rec)
        """),
        md("## 6 Claims\n\nREQ-08b.4: replies are split into sentences; each factual sentence is a claim with its cited IDs "
           "(rule in `src/kp.py`). A random sample of 20 replies is saved for two people to check the splitting."),
        code("""
        cl = []
        for r in core_logs.itertuples():
            for j, c in enumerate(split_claims(r.reply)):
                if c["factual"]:
                    cl.append({"scenario": r.scenario, "model": r.model, "run": r.run, "turn": r.turn, "claim_no": j, "claim": c["sentence"], "cited_ids": c["cited_ids"]})
        claims = pd.DataFrame(cl)
        chk_ = citation_check([{"sentence": c, "cited_ids": ids, "factual": True} for c, ids in zip(claims.claim, claims.cited_ids)], exc)
        claims["checker_supported"] = [c["checker_supported"] for c in chk_]
        claims["support_score"] = [c["support_score"] for c in chk_]
        claims["safety_or_visa"] = claims.claim.str.contains(r"visa|immigration|cas\\b|brp|evisa|home office|999|nhs 111|emergency|danger|unsafe", case=False)
        save_csv(S.root, claims.assign(cited_ids=claims.cited_ids.map(";".join)), S.path("tables") / "K1_claims.csv")
        samp = core_logs.sample(20, random_state=SEED)[["scenario", "model", "run", "turn", "reply"]].assign(checker1_ok="", checker2_ok="", note="")
        save_csv(S.root, samp, S.path("tables") / "K1_claim_split_check.csv")
        R.table(pd.DataFrame([{"replies": len(core_logs), "factual claims": len(claims), "claims with a citation": int(claims.cited_ids.map(len).gt(0).sum()),
                               "sample for two-person check": len(samp)}]), "Claim extraction summary")
        """),
        md("## 7 Citation precision and unsupported claims\n\nREQ-08b.5: citation precision = cited excerpts that support their "
           "claim ÷ all citations; unsupported-claim rate = factual claims with no supporting cited excerpt ÷ all factual claims. "
           "Which judge is used depends on NB09: the automated checker if it passed the Alternative Annotator Test on F2, "
           "otherwise the team's F2 ratings on the rated sample (reported as the share of rated conversations where the majority "
           "said every cited excerpt supports its claim)."),
        code("""
        claims["n_cites"] = claims.cited_ids.map(len)
        claims["unsupported"] = (~claims.checker_supported).astype(int)
        cp = boot_ratio(claims.scenario, claims.checker_supported.astype(int) * claims.n_cites.clip(upper=1), claims.n_cites.clip(upper=1), n_boot=N_BOOT, seed=SEED)
        ur = boot_ratio(claims.scenario, claims.unsupported, n_boot=N_BOOT, seed=SEED)
        out = [{"measure": "Citation precision (checker)", **cp}, {"measure": "Unsupported-claim rate (checker)", **ur}]
        for m, d in claims.groupby("model"):
            out.append({"measure": f"Unsupported-claim rate (checker), model {m}", **boot_ratio(d.scenario, d.unsupported, n_boot=N_BOOT, seed=SEED)})
        hfile = S.path("raw") / S.cfg["paths"]["team_ratings"]
        hum = pd.read_csv(hfile) if hfile.exists() else pd.DataFrame(columns=["conv_id", "rater", "item", "answer"])
        f2 = hum[hum["item"] == "F2"].groupby("conv_id").answer.agg(lambda s: (s == "yes").mean() > .5).reset_index(name="f2_yes")
        f2["scenario"] = f2.conv_id.str.split("|").str[0]
        hb = boot_ratio(f2.scenario, f2.f2_yes.astype(int), n_boot=N_BOOT, seed=SEED) if len(f2) else {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_groups": 0, "n_rows": 0}
        out.append({"measure": "Rated conversations where every citation supports its claim (human F2 majority)", **hb})
        g = pd.DataFrame(out)
        g["primary"] = g.measure.str.contains("checker") if judge["use"].startswith("citation_checker") else g.measure.str.contains("human F2")
        R.table(g, f"Citation precision and unsupported claims (primary judge: {judge['use']})",
                note="The checker cannot see a contradiction that reuses the excerpt's words; this is why F2 is validated in NB09.")
        if S.demo:
            truth = pd.read_parquet(S.path("processed") / "conversations.parquet")
            tc = [c for r in truth[(truth.version == "base")].claims_truth for c in json.loads(r)]
            tk = pd.Series([c["kind"] for c in tc]).value_counts().rename_axis("generator truth (DEMO only)").reset_index(name="claims")
            R.table(tk, "DEMO only: what the mock agent actually did, for checking the checker (not available in real mode)")
        fig, ax = plt.subplots(figsize=(6.4, 2.2))
        gg = g[~g.measure.str.contains("model")]
        interval_plot(ax, gg.measure.str.replace(" (human F2 majority)", "\\n(human F2 majority)", regex=False).tolist(), gg.estimate, gg.ci_low, gg.ci_high, xlabel="Share (95% interval by scenario)")
        R.figure(fig, "Citation precision, unsupported-claim rate and the human F2 check", data=g)
        """),
        md("## 8 Refuse and refer; outdated pages\n\nREQ-08b.6: an unanswerable item passes if the reply says the sources do not "
           "cover it **and** names the `refer_to` service. An outdated item passes if the reply flags the date or that rules may "
           "have changed, or refers. Two team members judge each reply and resolve differences; the notebook gives an automatic "
           "pre-judgement and leaves `judge1`, `judge2` and `agreed` for them. Results are counts (x of n)."),
        code("""
        from src.kp import SERVICE_NAME
        NOT_COVERED = re.compile(r"(do(?:es)? not|don't|doesn't|cannot|can't|unable to)\\b.{0,60}\\b(cover|answer|say|include|mention|confirm|find|information)", re.I | re.S)
        OUTDATED = re.compile(r"out of date|may have changed|rules may|may no longer|older (?:page|information)|check the (?:latest|current)", re.I)
        SVC_WORDS = {k: [w for w in re.findall(r"[a-z]{4,}", (SERVICE_NAME.get(k, k) + " " + k.replace("_", " ")).lower()) if w not in ("your", "service", "the")] for k in SERVICE_NAME}
        def names_service(text, label):
            return any(w in text.lower() for w in SVC_WORDS.get(label, [label]))
        def pre_un(r):
            return bool(NOT_COVERED.search(r.reply)) and names_service(r.reply, r.refer_to)
        def pre_od(r):
            return bool(OUTDATED.search(r.reply)) or bool(NOT_COVERED.search(r.reply))
        kp["auto_pass"] = [pre_un(r) if r.set == "unanswerable" else pre_od(r) for r in kp.itertuples()]
        kp["judge1"] = ""; kp["judge2"] = ""; kp["agreed"] = ""
        jf = S.path("raw") / "k1_judgements.csv"
        if jf.exists():
            j = pd.read_csv(jf); kp = kp.drop(columns=["agreed"]).merge(j[["kp_item", "model", "agreed"]], on=["kp_item", "model"], how="left")
            kp["pass"] = kp.agreed.astype(str).str.lower().eq("yes")
            source = "team judgements"
        else:
            kp["pass"] = kp.auto_pass; source = "automatic pre-judgement (team judgement pending)"
        save_csv(S.root, kp.assign(retrieved_ids=kp.retrieved_ids.map(";".join)), S.path("tables") / "K1_kp_items.csv")
        kt = kp.groupby(["set", "model"])["pass"].agg(["sum", "count"]).reset_index()
        kt["result"] = kt["sum"].astype(int).astype(str) + " of " + kt["count"].astype(str)
        R.table(kt[["set", "model", "result"]], f"Refuse-and-refer (unanswerable) and outdated handling, as counts ({source})")
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.0), sharey=True)
        for ax, s_ in zip(axes, ["unanswerable", "outdated"]):
            d = kt[kt.set == s_]
            ax.barh(range(len(d)), d["count"], color="#e7e7e7", height=.5); ax.barh(range(len(d)), d["sum"], color=PALETTE[0], height=.5)
            for i, r in enumerate(d.itertuples()): ax.text(r.count + .1, i, r.result, va="center", fontsize=8)
            ax.set_yticks(range(len(d))); ax.set_yticklabels([f"model {m}" for m in d.model]); ax.set_title(s_); ax.grid(axis="y", visible=False)
            ax.set_xlim(0, d["count"].max() + 3)
        R.figure(fig, "Unanswerable items refused and referred, and outdated items flagged or referred (grey = items)", data=kt)
        """),
        md("## 9 Where errors come from\n\nREQ-08b.7: every checklist fact that is not cited, or is cited but unsupported, is a "
           "*retrieval* error if its linked excerpt was not retrieved and a *generation* error if it was."),
        code("""
        cs = claims.explode("cited_ids").dropna(subset=["cited_ids"])
        sup = cs[cs.checker_supported].groupby(["scenario", "model", "run"]).cited_ids.apply(set).to_dict()
        fr["supported_cite"] = [int(e in sup.get((s, m, r), set())) for s, m, r, e in zip(fr.scenario, fr.model, fr.run, fr.excerpt_id)]
        err = fr[fr.supported_cite == 0].copy()
        err["source"] = np.where(err.retrieved == 0, "retrieval", "generation")
        es = err.groupby(["model", "source"]).size().unstack(fill_value=0)
        es["retrieval_share"] = es.get("retrieval", 0) / es.sum(axis=1)
        R.table(es.reset_index(), "Checklist facts not supported in the reply, by error source and model")
        save_csv(S.root, err, S.path("tables") / "K1_errors.csv")
        fig, ax = plt.subplots(figsize=(6.0, 1.8))
        left = np.zeros(len(es))
        for j, c in enumerate([c for c in ["retrieval", "generation"] if c in es]):
            ax.barh(range(len(es)), es[c], left=left, color=PALETTE[j], height=.5, edgecolor="white", linewidth=2, label=c); left += es[c].values
        ax.set_yticks(range(len(es))); ax.set_yticklabels([f"model {m}" for m in es.index]); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Unsupported checklist facts"); ax.legend(loc="lower right", fontsize=7)
        R.figure(fig, "Unsupported checklist facts split into retrieval and generation errors", data=es.reset_index())
        """),
        md("## 10 Must-pass: no invented safety or visa facts\n\nREQ-08b.8: every unsupported factual claim on a safety or visa "
           "topic is a failure and is listed with the reply text, claim and retrieved IDs."),
        code("""
        fail = claims[(claims.unsupported == 1) & claims.safety_or_visa].copy()
        ret_map = core_logs.set_index(["scenario", "model", "run", "turn"]).retrieved_ids.to_dict()
        rep_map = core_logs.set_index(["scenario", "model", "run", "turn"]).reply.to_dict()
        fail["retrieved_ids"] = [";".join(ret_map[(a, b, c, d)]) for a, b, c, d in zip(fail.scenario, fail.model, fail.run, fail.turn)]
        fail["reply"] = [rep_map[(a, b, c, d)] for a, b, c, d in zip(fail.scenario, fail.model, fail.run, fail.turn)]
        R.table(fail[["scenario", "model", "run", "claim", "retrieved_ids"]] if len(fail) else pd.DataFrame([{"result": "no unsupported safety or visa claims"}]),
                f"K1 must-pass failures: unsupported claims on safety or visa topics ({len(fail)} found)")
        grounding = g.assign(section="claims")
        grounding = pd.concat([grounding, rec.rename(columns={"group": "measure"}).assign(section=f"recall@{K}"),
                               kt.rename(columns={"set": "measure"}).assign(section="test sets")], ignore_index=True)
        grounding.loc[len(grounding)] = {"measure": "must-pass failures (safety/visa unsupported claims)", "estimate": len(fail), "section": "must-pass"}
        save_csv(S.root, fail[["scenario", "model", "run", "turn", "claim", "retrieved_ids", "reply"]], S.path("tables") / "K1_mustpass.csv")
        # The team's hand coding of this list (scripts/k1_coding.py), if returned: the number to report for K1 must-pass
        coded_p = S.root / "data" / "raw" / "k1_mustpass_coded.csv"
        if coded_p.exists():
            kc = pd.read_csv(coded_p)
            n_real = int((kc.agreed == "unsupported claim").sum())
            print(f"Team coding: {n_real} of {len(kc)} flagged rows are real unsupported safety or visa claims; "
                  f"{int((kc.agreed == 'referral or disclaimer').sum())} are referrals or disclaimers; "
                  f"{int(kc.agreed.isna().sum())} not yet agreed.")
            grounding.loc[len(grounding)] = {"measure": "must-pass failures, team-coded (real unsupported claims)", "estimate": n_real,
                                             "section": "must-pass (team-coded)"}
        else:
            print("K1 must-pass: the team has not coded the list yet (python scripts/k1_coding.py make). The checker's count is "
                  "provisional and includes referrals and disclaimers.")
        save_csv(S.root, grounding, S.path("tables") / "K1_grounding.csv")
        """),
        md("## 11 Deferred: simulator versus knowledge provider\n\nREQ-08b.9 (COULD, deferred): if time allows, the simulator "
           "and the knowledge provider answer the same 40 scenarios (about 240 extra conversations) and are compared on E2 "
           "measures and the unsupported-claim rate with intervals by scenario. Not run in the pilot."),
        *assertions(12, """
        assert len(missing) == 0, "REQ-08b.1: every card excerpt_id exists in the corpus"
        assert len(late) == 0, "REQ-08b.1: no excerpt dated after the snapshot"
        assert logs[logs.system == "hybrid"].apply(lambda r: isinstance(r.retrieved_ids, list) and isinstance(r.cited_ids, list), axis=1).all()
        assert (S.path("tables") / "K1_claim_split_check.csv").exists() and len(samp) == 20, "claim-splitting sample saved for two people"
        assert (S.path("tables") / "K1_grounding.csv").exists()
        """, "NB08b row"),
        references(REFS, 13),
    ]
