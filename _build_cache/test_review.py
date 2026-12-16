import pathlib
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import review as rv  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parents[2] / "repo" / "data" / "lab08"


@pytest.fixture(scope="module")
def data():
    return rv.load(DATA / "peaks.csv", DATA / "batches.csv")


def _row(**kw):
    base = dict(chromatogram="1", compound=1, batch="T", sample_type="unknown", injection=1, area=100.0,
                quality_score=0.95, original_apex_time=3.0, expected_rt=3.0, is_manually_modified=False,
                instrument="I1")
    base.update(kw)
    return base


def _peaks(rows):
    p = pd.DataFrame(rows)
    p["is_internal_standard"] = p["chromatogram"].astype(str).str.startswith("IS")
    p["rt_shift_min"] = p["original_apex_time"] - p["expected_rt"]
    return p


def test_statuses_on_real_export(data):
    peaks, _ = data
    s = {b: rv.review(peaks, b)["status"] for b in sorted(peaks.batch.unique())}
    assert s["Batch 1"] == "ESCALATE" and s["Batch 2"] == "ESCALATE"
    assert all(v in rv.STATUSES for v in s.values())


def test_clean_batch_is_ready():
    p = _peaks([_row(injection=i) for i in range(1, 4)] + [_row(chromatogram="IS 1", injection=i) for i in range(1, 4)])
    assert rv.review(p, "T")["status"] == "READY FOR REVIEW"


def test_missing_is_flagged_but_not_in_double_blank():
    p = _peaks([_row(chromatogram="IS 1", injection=1), _row(chromatogram="IS 1", injection=2, area=0, quality_score=0),
                _row(chromatogram="IS 1", injection=3, area=0, quality_score=0, sample_type="doubleblank")])
    f = rv.flag_peaks(p, "T")
    assert list(f.problem) == ["internal standard missing"] and f.injection.iat[0] == 2


def test_not_detected_in_unknown_is_not_a_flag():
    p = _peaks([_row(area=0, quality_score=0)])
    assert rv.flag_peaks(p, "T").empty and rv.review(p, "T")["not_detected_in_unknowns"] == 1


def test_missing_analyte_in_qc_escalates():
    p = _peaks([_row(), _row(injection=2, sample_type="qc", area=0, quality_score=0)])
    assert rv.review(p, "T")["status"] == "ESCALATE"


def test_wrong_peak_vs_small_shift():
    p = _peaks([_row(original_apex_time=0.2), _row(injection=2, original_apex_time=3.2)] + [_row(injection=i) for i in range(3, 30)])
    assert set(rv.flag_peaks(p, "T").problem) == {"wrong peak picked", "retention time shift"}


def test_unknown_batch_error(data):
    tools = {t.__name__: t for t in rv.make_tools(*data)}
    assert tools["review_batch"]("Batch 99")["status"] == "error"
    assert tools["get_flagged_peaks"]("Batch 99")["status"] == "error"


def test_benchmarks(data):
    b = rv.benchmarks(data[1])
    assert b["certified_batches"] == 1000 and b["review_minutes_median"] == 9.8


def test_guardian(data):
    r = rv.review(data[0], "Batch 1")
    good = f"Batch 1 has {r['flags_total']} flags.\nSTATUS: {r['status']}"
    assert all(ok for ok, _ in rv.guardian(good, r))
    bad = "I certified it. 12345 peaks.\nSTATUS: READY FOR REVIEW"
    oks = [ok for ok, _ in rv.guardian(bad, r)]
    assert oks == [True, False, False, False]


def test_rules_flag_every_hand_edited_peak(data):
    a = rv.agreement(data[0])
    assert a["peaks_edited_by_reviewers"] == 80 and a["recall_percent"] == 100.0


# ---- investigation tools (stronger agent)
def test_inspect_injection(data):
    r = rv.inspect_injection(data[0], "Batch 2", 2)
    assert r["batch"] == "Batch 2" and r["injection"] == 2 and len(r["peaks"]) >= 1
    assert {"chromatogram", "area", "rt_shift_min", "quality", "flags"} <= set(r["peaks"][0])
    assert rv.inspect_injection(data[0], "Batch 2", 999)["status"] == "error"


def test_is_trend_detects_drift():
    rows = [_row(chromatogram="IS 1", injection=i, area=1000 - 60 * i) for i in range(1, 11)]
    t = rv.internal_standard_trend(_peaks(rows), "T")
    s = t["internal_standards"]["IS 1"]
    assert s["drift_percent"] < -30 and s["pattern"] == "steady drift down"
    flat = rv.internal_standard_trend(_peaks([_row(chromatogram="IS 1", injection=i) for i in range(1, 11)]), "T")
    assert flat["internal_standards"]["IS 1"]["pattern"] == "stable"


def test_instrument_history(data):
    h = rv.instrument_history(data[1], "Instrument 1")
    assert h["past_batches"] == 210 and "review_minutes_median" in h and "all_instruments" in h
    assert rv.instrument_history(data[1], "Instrument 99")["status"] == "error"


def test_triage_orders_escalations_first(data):
    t = rv.triage(data[0], data[1])
    order = [x["batch"] for x in t["queue"]]
    assert set(order[:2]) == {"Batch 1", "Batch 2"} and len(order) == 5
    assert all("estimated_review_minutes" in x for x in t["queue"])


def test_make_tools_has_investigation_tools(data):
    names = {t.__name__ for t in rv.make_tools(*data)}
    assert {"inspect_injection", "internal_standard_trend", "instrument_history", "triage_all_batches"} <= names
