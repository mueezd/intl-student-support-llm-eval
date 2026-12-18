from .kit import md, code, Q, C, header, intro, setup, assertions, references

REFS = ["steinert2024", "calderon2025"]


def cells():
    return [
        header("NB00", "Setup, configuration and freeze check",
               "Check the environment, the repository's safety settings and the unit tests, then freeze every material that later notebooks depend on.",
               "All (M1–M4, K1, E1–E7)", "`config/*.yaml`, `materials/**`, `tests/`",
               "`outputs/reports/freeze_manifest.json`, `outputs/reports/environment.csv`, Tables 1–5, Figures 1–2",
               "Prem Bharath Yeluri", "REQ-00.1 to REQ-00.5, REQ-E1, REQ-G1 to REQ-G3", "Core"),
        *intro(
            strategy="""
            This notebook runs first and once. It records the software versions, confirms that data, logs, outputs and secrets
            are excluded from git, runs the unit tests, and then computes a SHA-256 hash of every frozen input: the answer key and
            its staff review, the keyword and risk lists, the retrieval settings, all 60 scenario cards, the excerpt corpus, the two
            K1 test sets and all prompts. The hashes are written to a manifest. Every later notebook recomputes the hashes and stops
            if anything changed after freezing.
            """,
            reason="""
            The pilot is small (60 scenarios, about 600 router texts, a 60-response survey), so many analysis choices could be
            adjusted after seeing results without anyone noticing. Steinert et al. (2024) conclude that
            """ + Q("steinert2024", 3) + """. Fixing the inputs before any model is scored removes one route to such bias:
            changing the answer key, the keyword list or the threshold after seeing test results.
            """,
            significance="""
            The headline claims (M1 router accuracy, M4 students compared with the system, M2 every risk case to a human, K1 answers
            grounded in cited excerpts) are only credible if the scenarios, answer key and thresholds were fixed beforehand. The
            manifest lets a supervisor or reviewer check this from one file. It also implements protocol Section 13, whose freeze
            checklist must be complete before generation.
            """,
            rationale="""
            Hashing is used because it detects any edit, however small, without storing a second copy of the materials. The
            checklist is read from `config/freeze_checklist.yaml` rather than typed here, so the notebook cannot pass by itself
            (REQ-00.5). The ε used later by the Alternative Annotator Test is part of the frozen settings. The test builds in the
            cost of annotation: """ + Q("calderon2025", 2) + """; ε expresses how large that allowance is, so choosing it after
            seeing the ratings would undermine the test (*our reading of the method*). *No published source prescribes this particular freeze procedure; it is a design
            choice of protocol v1.4, Section 13.*
            """),
        *setup("NB00", freeze=False),
        md("## 3 Environment\n\n### 3.1 Package versions\n\nREQ-00.1 and REQ-E1: log Python, the operating system and the "
           "package versions. Table 1 is also saved as `outputs/reports/environment.csv`."),
        code("""
        import platform, importlib
        pkgs = ["pandas", "numpy", "scipy", "sklearn", "statsmodels", "krippendorff", "openpyxl", "matplotlib",
                "pydantic", "yaml", "nbformat", "nbclient", "papermill", "sentence_transformers", "transformers", "torch"]
        rows = [{"component": "python", "version": platform.python_version()},
                {"component": "os", "version": platform.platform()}, {"component": "seed", "version": str(SEED)}]
        for p in pkgs:
            try:
                m = importlib.import_module(p)
                rows.append({"component": p, "version": getattr(m, "__version__", "installed")})
            except Exception:
                rows.append({"component": p, "version": "not installed (fallback used where relevant)"})
        env = pd.DataFrame(rows)
        (S.root / "outputs/reports").mkdir(parents=True, exist_ok=True)
        env.to_csv(S.root / "outputs/reports/environment.csv", index=False)
        R.table(env, "Software environment used for this run", note="Versions differ from the pinned list in requirements Section 5 "
                "where the build environment had older releases; the lock file records what actually ran.")
        """),
        md("## 4 Repository safety\n\n### 4.1 What git must ignore\n\nREQ-00.2 and REQ-G8: data, logs, outputs and `.env` must be "
           "listed in `.gitignore`, so no student data or key can be committed."),
        code("""
        gi = (S.root / ".gitignore").read_text(encoding="utf-8").split()
        need = ["data/", "logs/", "outputs/", ".env"]
        t2 = pd.DataFrame({"entry": need, "present": [n in gi for n in need]})
        R.table(t2, "Required .gitignore entries")
        env_keys = sorted(S.env)  # names only, never values
        print("Keys found in .env (names only):", env_keys or "none (fine for demo mode)")
        """),
        md("## 5 Unit tests\n\nREQ-00.3: the unit tests use synthetic fixtures only (requirements Section 11). The notebook stops on any failure."),
        code("""
        import subprocess
        res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(S.root / "tests")],
                             capture_output=True, text=True, cwd=S.root)
        last = [l for l in res.stdout.strip().splitlines() if l.strip()][-1]
        t3 = pd.DataFrame([{"command": "pytest -q tests", "summary": last, "exit_code": res.returncode}])
        R.table(t3, "Unit test result")
        if res.returncode != 0:
            print(res.stdout[-3000:])
            raise SystemExit("Unit tests failed: stop (REQ-00.3)")
        """),
        md("## 6 Freeze check\n\n### 6.1 Protocol Section 13 checklist\n\nREQ-00.5: every required item must be marked done in "
           "`config/freeze_checklist.yaml`. The wording is copied from the protocol."),
        code("""
        fc = pd.DataFrame(load_yaml(S.root / "config/freeze_checklist.yaml")["items"])
        R.table(fc[["id", "text", "required", "done"]], "Freeze checklist (protocol v1.4, Section 13)")
        survey_only = S.cfg.get("scope", "full") == "survey_only"
        if survey_only:  # only the items a survey-only run depends on
            fc["required"] = fc.id.isin([7, 8])
            print("scope = survey_only: only items 7 and 8 are required; scenario materials are frozen later.")
        missing = fc[(fc.required) & (~fc.done)]
        if len(missing):
            if S.provisional:
                print(f"PROVISIONAL: freeze checklist items {missing.id.tolist()} are not done (REQ-00.5). Outputs are labelled; not for reporting.")
            else:
                raise SystemExit(f"Freeze checklist incomplete: items {missing.id.tolist()} (REQ-00.5)")
        """),
        md("### 6.2 Manifest of frozen files\n\nREQ-00.4: SHA-256 of every frozen file, with the date. The settings that must not "
           "change after freezing (ε, k, permutation count, fairness margin, F4 key) are stored in the manifest too."),
        code("""
        from src.io_utils import write_manifest, frozen_files
        retr = load_yaml(S.root / "config/retrieval.yaml")
        frozen_settings = {"aat_epsilon": S.cfg["thresholds"]["aat_epsilon"], "fairness_margin": S.cfg["thresholds"]["fairness_margin"],
                           "n_perm": S.setting("resampling", "n_perm"), "n_boot": S.cfg["resampling"]["n_boot"],
                           "retrieval_method": retr["method"], "k": retr["k"], "snapshot_date": retr["snapshot_date"],
                           "seed": SEED, "mode": S.cfg["mode"]}
        man = write_manifest(S.root, frozen_settings)
        files = pd.DataFrame([{"file": f, "sha256": h[:16] + "…"} for f, h in man["files"].items()])
        files["folder"] = files["file"].str.rsplit("/", n=1).str[0]
        summary = files.groupby("folder").size().rename("files").reset_index()
        R.table(summary, f"Frozen files by folder (manifest written {man['created']})")
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        hbar(ax, summary["folder"].tolist(), summary["files"].tolist(), xlabel="Files hashed")
        R.figure(fig, "Number of files covered by the freeze manifest, by folder", data=summary)
        """),
        md("### 6.3 Materials inventory\n\nA quick look at what was frozen: the number of scenario cards per router label. "
           "REQ-03.4 later requires at least 5 scenarios for each of the 8 services."),
        code("""
        cards = [load_yaml(p) for p in sorted((S.root / "materials/scenarios").rglob("*.yaml"))]
        if not cards:
            print("No scenario cards yet: inventory skipped (survey-only run).")
        inv = pd.DataFrame([{"label": c["route"], "kind": c["kind"]} for c in cards] or [{"label": "personal_tutor", "kind": "core"}]).iloc[:len(cards)]
        tab = (inv.pivot_table(index="label", columns="kind", aggfunc="size", fill_value=0).reset_index() if len(inv)
               else pd.DataFrame({"label": S.key["router_labels"], "core": 0}))
        tab = tab.set_index("label").reindex(S.key["router_labels"]).fillna(0).astype(int).reset_index()
        R.table(tab, "Scenario cards per router label and kind")
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        y = range(len(tab))[::-1]
        left = np.zeros(len(tab))
        for j, k in enumerate([c for c in ["core", "routing_only"] if c in tab]):
            ax.barh(list(y), tab[k], left=left, color=PALETTE[j], height=0.6, edgecolor="white", linewidth=2, label=k.replace("_", "-"))
            left += tab[k].values
        ax.set_yticks(list(y)); ax.set_yticklabels(tab["label"]); ax.grid(axis="y", visible=False)
        ax.axvline(S.cfg["thresholds"]["min_scenarios_per_label"], color=INK2, ls="--", lw=1)
        ax.set_xlabel("Scenario cards (dashed line: minimum of 5 per service)")
        ax.legend(loc="lower right")
        R.figure(fig, "Scenario cards per router label, core and routing-only", data=tab)
        """),
        *assertions(7, """
        assert t2["present"].all(), "REQ-00.2: .gitignore incomplete"
        assert res.returncode == 0, "REQ-00.3: tests failed"
        assert (S.root / "outputs/reports/freeze_manifest.json").exists(), "REQ-00.4: manifest missing"
        assert len(missing) == 0 or S.provisional, "REQ-00.5: freeze checklist incomplete"
        if not survey_only:
            assert len(man["files"]) >= 60 + 2, "manifest should cover all 60 cards and config files"
        if not S.demo:
            assert S.cfg["ethics_ref"], "REQ-P1: ethics reference required in real mode"
        """, "NB00 row"),
        references(REFS, 8),
    ]
