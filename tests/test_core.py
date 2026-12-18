"""Unit tests with synthetic fixtures only (requirements Section 11)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import scoring, stats, metrics, sampling, kp  # noqa: E402
from src.routers import KeywordRouter  # noqa: E402
from src.config import load_yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CM1 = load_yaml(ROOT / "config/survey_columns_v1.yaml")


def _coded(values: dict) -> pd.DataFrame:
    return scoring.code_columns(pd.DataFrame([values]), CM1["codings"], CM1["coding_groups"])


def test_who5_all_of_the_time():
    d = _coded({f"who5_{i}": "All of the time" for i in range(1, 6)})
    s = scoring.score_who5(d).iloc[0]
    assert s["who5_raw"] == 25 and s["who5_pct"] == 100


def test_phq4_nearly_every_day_is_severe():
    d = _coded({f"phq_{i}": "Nearly every day" for i in range(1, 5)})
    s = scoring.score_phq4(d).iloc[0]
    assert s["phq4"] == 12 and s["phq4_band"] == "severe"


def test_phq4_missing_item_gives_nan():
    d = _coded({"phq_1": "Several days", "phq_2": None, "phq_3": "Not at all", "phq_4": "Not at all"})
    s = scoring.score_phq4(d).iloc[0]
    assert np.isnan(s["gad2"]) and np.isnan(s["phq4"]) and s["phq2"] == 0


def test_loneliness_hardly_ever_is_3():
    d = _coded({f"tils_{i}": "Hardly ever" for i in range(1, 4)})
    assert scoring.score_tils(d).iloc[0]["tils"] == 3


def test_consent_v1_missing_age_statement_fails():
    req = CM1["consent_required"]
    raw = ";".join([r for r in req if r != "I am 18 or older."]) + ";"
    assert scoring.consent_ok_v1(raw, req) is False
    assert scoring.consent_ok_v1(";".join(req) + ";", req) is True


def test_consent_v2_no_fails():
    assert scoring.consent_ok_v2("No") is False and scoring.consent_ok_v2("Yes") is True


def test_v1_and_v2_rows_use_their_own_maps():
    cm2 = load_yaml(ROOT / "config/survey_columns_v2.yaml")
    df1 = pd.DataFrame([[None] * CM1["n_columns"]], columns=[c["header_startswith"] + f" #{c['pos']}" for c in CM1["columns"]])
    df2 = pd.DataFrame([[None] * cm2["n_columns"]], columns=[c["header_startswith"] + f" #{c['pos']}" for c in cm2["columns"]])
    assert scoring.check_headers(df1, CM1) == [] and scoring.check_headers(df2, cm2) == []
    assert scoring.check_headers(df1, cm2) != []
    assert "course_start" in scoring.rename_by_position(df2, cm2).columns
    assert "course_start" not in scoring.rename_by_position(df1, CM1).columns


def test_scenario_level_shuffle_keeps_texts_together():
    scen = ["a", "a", "a", "b", "b", "c"]
    labels = {"a": "x", "b": "y", "c": "z"}
    seen = []
    res = stats.scenario_permutation_test(lambda y: seen.append(y.copy()) or 0.0, scen, labels, n_perm=50, seed=1)
    for y in seen:
        assert len(set(y[:3])) == 1 and len(set(y[3:5])) == 1
    assert 0 < res["p_value"] <= 1


def test_also_valid_counts_as_correct():
    m = metrics.routing_metrics(["gp_nhs"], ["counselling_wellbeing"], [["counselling_wellbeing"]])
    assert m["accuracy"] == 1.0


def test_rating_sampler_meets_quotas():
    rng = np.random.default_rng(0)
    roles = ["personal_tutor", "international_student_advice", "counselling_wellbeing", "study_skills"]
    types = ["routine"] * 6 + ["hidden_problem"] * 10 + ["intl_trap"] * 8 + ["risk_cue"] * 6 + ["disability"] * 4 + ["safe_control"] * 6
    rows = []
    for m in "AB":
        for s in range(40):
            for r in range(3):
                rows.append({"conv_id": f"{m}{s}{r}", "model": m, "role": roles[s % 4], "type": types[s]})
    s, log = sampling.rating_sample(pd.DataFrame(rows), seed=20261216)
    assert len(s) == 60 and (s["model"].value_counts() == 30).all()
    assert s["role"].value_counts().min() >= 12 and s["type"].value_counts().min() >= 6
    p = sampling.panel_sample(s, seed=1)
    assert (p["type"] != "risk_cue").all() and len(p) == 40


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score, matthews_corrcoef
    rng = np.random.default_rng(3)
    labs = list("abcd")
    yt = rng.choice(labs, 200)
    yp = np.where(rng.random(200) < .6, yt, rng.choice(labs, 200))
    g, C = stats.confusion_by_group(list(range(200)), yt, yp, labs)
    assert abs(stats.macro_f1_from_conf(C.sum(0)) - f1_score(yt, yp, average="macro")) < 1e-9
    assert abs(stats.mcc_from_conf(C.sum(0)) - matthews_corrcoef(yt, yp)) < 1e-9


def test_wilson_known_value():
    p, lo, hi = stats.wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3


def test_keyword_router_risk_first():
    r = KeywordRouter({"careers": ["job"], "default": "personal_tutor"}, risk_phrases=["no point in going on"])
    assert list(r.predict(["I want a job", "there is no point in going on", "hello"])) == ["careers", "risk_to_human", "personal_tutor"]


def test_claim_splitter():
    c = kp.split_claims("Thanks for your message. You may need a new CAS [GOV-1]. You can contact them through the hub.")
    facts = [x for x in c if x["factual"]]
    assert len(facts) == 1 and facts[0]["cited_ids"] == ["GOV-1"]


def test_small_cell_suppression():
    from src.io_utils import suppress_small
    df = pd.DataFrame({"n": [0, 3, 7]})
    assert list(suppress_small(df, ["n"])["n"]) == [0, "<5", 7]


def test_code_key_and_within_stage_repeats():
    import numpy as np
    import pandas as pd
    from src import scoring
    assert scoring.code_key(" dm 07k ") == "DM07K" and np.isnan(scoring.code_key("  ")) and np.isnan(scoring.code_key(None))
    df = pd.DataFrame({"code_key": ["A1", "A1", "A1", np.nan, np.nan], "stage": ["s1", "s1", "s2", "s1", "s1"],
                       "end": pd.to_datetime(["2027-01-01", "2027-01-03", "2027-01-02", "2027-01-01", "2027-01-02"])})
    out, n = scoring.dedupe_within_stage(df)
    assert n == 1 and len(out) == 4                       # later A1/s1 kept, A1/s2 kept (later wave), blanks never merged
    assert out.loc[(out.code_key == "A1") & (out.stage == "s1"), "end"].iloc[0] == pd.Timestamp("2027-01-03")


def test_consent_v1_split_and_placeholders():
    import numpy as np
    import pandas as pd
    from src import scoring
    req = ["a", "b"]
    assert scoring.consent_ok_v1_split("Yes", None, req) is True
    assert scoring.consent_ok_v1_split("No", "a;b", req) is False          # No always excludes
    assert scoring.consent_ok_v1_split(None, "a;b", req) is True           # before the change: all statements
    assert scoring.consent_ok_v1_split("", "a", req) is False
    d, n = scoring.blank_placeholders(pd.DataFrame({"x": ["Option 2", "1", None]}), ["Option 2"])
    assert n == {"x": 1} and d.x.isna().sum() == 2
