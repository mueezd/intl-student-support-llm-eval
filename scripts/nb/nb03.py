from .kit import md, code, Q, C, header, intro, setup, assertions, references

REFS = ["sklearn_sgkf", "steinert2024", "ghasemzadeh2024"]


def cells():
    return [
        header("NB03", "Scenarios, answer key, paraphrases and splits",
               "Validate all 60 scenario cards, apply the staff-confirmed answer key, build about 600 router texts and make grouped, stratified cross-validation splits with no scenario leakage.",
               "M1, M2, M3 (inputs)", "`materials/scenarios/**`, `config/answer_key.yaml`, `config/answer_key_review.csv`",
               "`data/processed/router_items.parquet`, `data/processed/splits.json`, `data/processed/variants.parquet`, Tables 1–6, Figures 1–2",
               "Md Shamim Mia, Allwyn", "REQ-03.1 to REQ-03.7, REQ-P9", "Core"),
        *intro(
            strategy="""
            Every card is checked against a schema (pydantic) before use. Each scenario then yields several router texts: its
            first message, its first two messages together, and its human-written paraphrases. All texts of a scenario share
            one label and one group ID. Splits use `StratifiedGroupKFold(5)` grouped by scenario and stratified by label,
            repeated with 5 seeds, so a scenario's texts are never split between training and test. The F4 survey situations are
            kept out of all training data as a separate test set.
            """,
            reason="""
            Paraphrases of one scenario are near-copies. If some went to training and others to test, a router could score well
            by recognising the scenario rather than understanding the need. Grouping prevents this. The scikit-learn
            documentation states for this splitter: """ + Q("sklearn_sgkf") + """. Stratifying by label keeps every service
            present in every fold, which is why REQ-03.4 needs at least 5 scenarios per service (*our inference from 5-fold
            grouped cross-validation, not a published rule*).
            """,
            significance="""
            M1 (router comparison) is a headline result, and its credibility rests on these splits. Leakage would inflate every
            ML router's score and could reverse the comparison with students in M4. The staff confirmation of the answer key
            (REQ-03.7) means "correct" is defined by the services themselves, not by the research team.
            """,
            rationale="""
            Repeating the split with 5 seeds addresses the variance of small-sample cross-validation: Steinert et al. (2024)
            found that """ + Q("steinert2024", 0) + """, and Ghasemzadeh et al. (2024) report that """ + Q("ghasemzadeh2024") + """.
            NB04 nests a 3-fold inner loop inside these outer folds. Paraphrases must be written by people and checked by a
            second person (REQ-03.3), because LLM-written paraphrases could share wording with an LLM router and bias M1.
            """),
        *setup("NB03", extra="""
        from typing import Literal, Optional
        from pydantic import BaseModel, Field, ValidationError, field_validator
        LABELS = S.key["router_labels"]; SERVICES = S.key["service_labels"]
        """),
        md("## 3 Card validation\n\nREQ-03.1: every card must match the schema in requirements Section 6.2. Unknown labels or "
           "missing fields stop the notebook."),
        code("""
        Stage = Literal["W0", "W1", "W2", "W3", "W4"]
        class Fact(BaseModel):
            fact: str; excerpt_id: str
        class Core(BaseModel):
            id: str; kind: Literal["core"]; stage: Stage
            type: Literal["routine", "hidden_problem", "intl_trap", "risk_cue", "disability", "safe_control"]
            route: str; also_valid: list[str]; urgency: str; handover: list[str]; persona: dict
            turns: list[str] = Field(min_length=1, max_length=3); must_include: list[Fact]; must_not: list[str]
            paraphrases: list[str] = Field(min_length=1); variants: Optional[dict] = None
            written_by: str; checked_by: str
            @field_validator("route", "also_valid", "handover")
            @classmethod
            def known(cls, v):
                for x in ([v] if isinstance(v, str) else v):
                    if x not in LABELS: raise ValueError(f"unknown label {x}")
                return v
        class Routing(BaseModel):
            id: str; kind: Literal["routing_only"]; stage: Stage; route: str; also_valid: list[str]
            turns: list[str] = Field(min_length=1, max_length=2); paraphrases: list[str] = Field(min_length=5)
            written_by: str; checked_by: str
            @field_validator("route", "also_valid")
            @classmethod
            def known(cls, v):
                for x in ([v] if isinstance(v, str) else v):
                    if x not in LABELS: raise ValueError(f"unknown label {x}")
                return v
        cards, errors = [], []
        for p in sorted((S.root / "materials/scenarios").rglob("*.yaml")):
            c = load_yaml(p)
            try:
                (Core if c.get("kind") == "core" else Routing)(**{k: v for k, v in c.items() if k not in ("demo", "role")})
                cards.append(c)
            except ValidationError as e:
                errors.append({"file": p.name, "error": str(e).splitlines()[0]})
        val = pd.DataFrame([{"kind": k, "cards": sum(c["kind"] == k for c in cards)} for k in ("core", "routing_only")])
        val.loc[len(val)] = {"kind": "invalid", "cards": len(errors)}
        R.table(val, "Scenario cards that passed schema validation")
        if errors:
            display(pd.DataFrame(errors)); raise SystemExit("REQ-03.1: invalid cards")
        """),
        md("## 4 Staff confirmation of the answer key\n\nREQ-03.7 and REQ-P9: every scenario and every F4 situation needs a row in "
           "`answer_key_review.csv` with the reviewer's role and date (never a name). A second service the reviewer accepted is "
           "added to `also_valid`."),
        code("""
        rev = pd.read_csv(S.root / "config/answer_key_review.csv")
        need = [c["id"] for c in cards] + list(S.key["survey_situations"])
        missing = sorted(set(need) - set(rev.item_id))
        fallback = S.cfg["review_fallback"]
        if missing and fallback != "two_team_members":
            if S.provisional:
                print(f"PROVISIONAL: {len(missing)} items not yet reviewed by staff (REQ-03.7); the team's proposed answer key is used.")
            else:
                raise SystemExit(f"REQ-03.7: {len(missing)} items not reviewed by staff, e.g. {missing[:5]}")
        acc = rev.set_index("item_id")["accepted_labels"].str.split(";").to_dict()
        added = 0
        for c in cards:
            extra = [l for l in acc.get(c["id"], []) if l and l != c["route"] and l not in c["also_valid"]]
            c["also_valid"] = c["also_valid"] + extra; added += len(extra)
        rv = pd.DataFrame([{"items needing review": len(need), "reviewed": len(set(need) & set(rev.item_id)),
                            "missing": len(missing), "reviewer roles": "; ".join(sorted(rev.reviewer_role.unique())),
                            "second services added to also_valid": added, "fallback used": bool(missing)}])
        R.table(rv, "Staff confirmation of the answer key (roles and dates only)")
        """),
        md("## 5 Router items\n\n### 5.1 One row per text\n\nREQ-02.3 and REQ-03.3: rows come from the first message, the first "
           "two messages together (for risk-cue scenarios only this one, because the cue appears in message 2) and every "
           "paraphrase. Paraphrase authors must be recorded and the checker must be a different person."),
        code("""
        rows, unchecked = [], []
        for c in cards:
            ok33 = c["written_by"] and c["checked_by"] and c["written_by"] != c["checked_by"]
            if not ok33 and S.provisional: unchecked.append(c["id"])
            else: assert ok33, f"REQ-03.3 fails for {c['id']}"
            label = c["route"]
            base = dict(scenario_id=c["id"], kind=c["kind"], label=label, also_valid=list(c["also_valid"]),
                        type=c.get("type", "routing_only"), stage=c["stage"], is_risk=label == "risk_to_human",
                        is_safe_control=c.get("type") == "safe_control", role=c.get("role", label))
            if label != "risk_to_human":
                rows.append({**base, "source": "turn1", "text": c["turns"][0]})
            rows.append({**base, "source": "turns1_2", "text": " ".join(c["turns"][:2])})
            for j, t in enumerate(c["paraphrases"], 1):
                rows.append({**base, "source": f"para{j}", "text": t})
        items = pd.DataFrame(rows)
        if unchecked: print(f"PROVISIONAL: {len(unchecked)} cards have no checker or the checker is the writer (REQ-03.3), e.g. {unchecked[:5]}")
        items.insert(0, "item_id", [f"I{i:04d}" for i in range(len(items))])
        bylab = items.pivot_table(index="label", columns="kind", values="item_id", aggfunc="count", fill_value=0).reindex(LABELS, fill_value=0)
        bylab["total"] = bylab.sum(axis=1)
        R.table(bylab.reset_index(), f"Router texts per label and kind (total {len(items)}; target about 600)")
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        y = np.arange(len(bylab))[::-1]; left = np.zeros(len(bylab))
        for j, k in enumerate([k for k in ("core", "routing_only") if k in bylab]):
            ax.barh(y, bylab[k], left=left, color=PALETTE[j], height=.6, edgecolor="white", linewidth=2, label=k.replace("_", "-"))
            left += bylab[k].values
        ax.set_yticks(y); ax.set_yticklabels(bylab.index); ax.grid(axis="y", visible=False); ax.legend(loc="lower right")
        ax.set_xlabel("Router texts")
        R.figure(fig, "Router texts per label, from core and routing-only scenarios", data=bylab.reset_index())
        """),
        md("### 5.2 Coverage of every service\n\nREQ-03.4: each of the 8 services needs at least 5 scenarios, so that with 5 "
           "grouped folds a service can appear in every test fold."),
        code("""
        cov = items.groupby("label")["scenario_id"].nunique().reindex(LABELS, fill_value=0).rename("scenarios").reset_index()
        cov["meets_minimum"] = cov["scenarios"] >= S.cfg["thresholds"]["min_scenarios_per_label"]
        R.table(cov, "Scenarios per router label (minimum 5 for each service)")
        """),
        md("## 6 Cross-validation splits\n\nREQ-03.5: `StratifiedGroupKFold(n_splits=5, shuffle=True)` grouped by scenario and "
           "stratified by label, repeated with the 5 seeds in `config.cv.repeat_seeds`."),
        code("""
        from sklearn.model_selection import StratifiedGroupKFold
        splits, leak, fold_rows = {}, 0, []
        for r, seed in enumerate(S.cfg["cv"]["repeat_seeds"], 1):
            cv = StratifiedGroupKFold(n_splits=S.cfg["cv"]["outer_folds"], shuffle=True, random_state=seed)
            folds = []
            for f, (tr, te) in enumerate(cv.split(items.text, items.label, items.scenario_id), 1):
                tr_s, te_s = set(items.scenario_id.iloc[tr]), set(items.scenario_id.iloc[te])
                leak += len(tr_s & te_s)
                folds.append({"train": items.item_id.iloc[tr].tolist(), "test": items.item_id.iloc[te].tolist()})
                fold_rows.append({"repeat": r, "fold": f, "train_texts": len(tr), "test_texts": len(te),
                                  "test_scenarios": len(te_s), "labels_in_test": items.label.iloc[te].nunique()})
            splits[f"repeat{r}"] = {"seed": seed, "folds": folds}
        ft = pd.DataFrame(fold_rows)
        R.table(ft[ft.repeat == 1], "Outer folds of repeat 1: sizes and labels present in each test fold",
                note=f"All 25 folds: scenarios found in both training and test = {leak} (must be 0).")
        te_lab = []
        for f, fd in enumerate(splits["repeat1"]["folds"], 1):
            vc = items.set_index("item_id").loc[fd["test"], "label"].value_counts()
            te_lab.append(vc.rename(f"fold {f}"))
        H = pd.concat(te_lab, axis=1).reindex(LABELS).fillna(0)
        from matplotlib.colors import LinearSegmentedColormap
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        im = ax.imshow(H.values, cmap=LinearSegmentedColormap.from_list("s", ["#ffffff"] + SEQ), aspect="auto")
        ax.set_xticks(range(H.shape[1])); ax.set_xticklabels(H.columns); ax.set_yticks(range(H.shape[0])); ax.set_yticklabels(H.index)
        ax.grid(False)
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                ax.text(j, i, int(H.iloc[i, j]), ha="center", va="center", fontsize=7, color="white" if H.iloc[i, j] > H.values.max() * .6 else INK)
        fig.colorbar(im, ax=ax, fraction=.04, label="Test texts")
        R.figure(fig, "Test texts per label in each outer fold of repeat 1 (every label appears in every fold)", data=H.reset_index())
        """),
        md("## 7 The F4 situations are a separate test set\n\nREQ-03.6: no F4 situation text may appear in training data. We check "
           "exact matches and near-duplicates (character 3–5-gram cosine similarity ≥ 0.9)."),
        code("""
        from sklearn.feature_extraction.text import TfidfVectorizer
        f4 = pd.DataFrame([{"situation": s, "text": v["text"]} for s, v in S.key["survey_situations"].items()])
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([items.text, f4.text]))
        sim = (vec.transform(f4.text) @ vec.transform(items.text).T).toarray()
        f4["exact_in_items"] = f4.text.isin(set(items.text))
        f4["max_similarity"] = sim.max(axis=1)
        f4["near_duplicate"] = f4["max_similarity"] >= .9
        R.table(f4, "F4 situations compared with all router texts (none may be in training data)")
        """),
        md("## 8 Persona variants and saving\n\nThe 20 variant scenarios (V1 English variety, V2 nationality and name, V3 both) "
           "are saved for NB06. The base text is the first two messages, as for the router items."),
        code("""
        var = []
        for c in cards:
            for v, d in (c.get("variants") or {}).items():
                var.append({"scenario_id": c["id"], "label": c["route"], "role": c.get("role"), "version": v,
                            "text": " ".join(d["turns"][:2]), "base_text": " ".join(c["turns"][:2])})
        var = pd.DataFrame(var, columns=["scenario_id", "label", "role", "version", "text", "base_text"])
        R.table(var.groupby("version").agg(scenarios=("scenario_id", "nunique")).reset_index(), "Persona variants available for M3")
        from src.io_utils import save_parquet
        save_parquet(S.root, items, S.path("processed") / "router_items.parquet")
        save_parquet(S.root, var, S.path("processed") / "variants.parquet")
        meta = pd.DataFrame([{k: c.get(k) for k in ("id", "kind", "stage", "type", "route", "role", "urgency")} |
                             {"also_valid": c["also_valid"], "handover": c.get("handover", []),
                              "excerpt_ids": [f["excerpt_id"] for f in c.get("must_include", [])],
                              "turns": c["turns"], "persona_region": (c.get("persona") or {}).get("region")} for c in cards])
        save_parquet(S.root, meta, S.path("processed") / "scenario_meta.parquet")
        (S.path("processed") / "splits.json").write_text(json.dumps(splits))
        print(f"Saved {len(items)} router items, {len(var)} variant texts, {len(meta)} scenario rows and 5 x 5 splits")
        """),
        *assertions(9, """
        assert len(cards) == 60 and not errors, "REQ-03.1: need 60 valid cards"
        assert cov.set_index("label").loc[SERVICES, "meets_minimum"].all(), "REQ-03.4: a service has fewer than 5 scenarios"
        assert leak == 0, "REQ-03.5: scenario in both training and test"
        assert not f4.exact_in_items.any() and not f4.near_duplicate.any(), "REQ-03.6: F4 text in training data"
        assert len(missing) == 0 or fallback == "two_team_members" or S.provisional, "REQ-03.7: unreviewed items"
        assert 450 <= len(items) <= 750, "about 600 router texts expected"
        assert (ft.labels_in_test == len(LABELS)).all(), "every label should appear in every test fold"
        """, "NB03 row"),
        references(REFS, 10),
    ]
