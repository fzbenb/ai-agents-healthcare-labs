"""Batch review toolkit for the Lab 8 trainer reference ("our version" of the project idea).

Every number and every status is computed here, in code. The Gemini agent only calls these tools,
explains the result to the reviewer and never overrides the status. A guardian re-checks its answer.
"""
from __future__ import annotations

import re

import pandas as pd

# ---------------------------------------------------------------- rules (one place, easy to show in class)
RT_TOLERANCE_MIN = 0.10        # |apex - expected RT| above this: shifted or wrong peak picked
QUALITY_MIN = 0.80             # peak quality score below this: look at the integration
IS_LOW_FRACTION = 0.50         # IS area below 50 % of the batch median for that IS: injection problem
IS_CV_MAX = 20.0               # IS area CV above 20 % across the batch: batch-level problem
CARRYOVER_MIN_AREA = 1.0       # any analyte area in a blank / double blank: possible carryover
SHIFT_ESCALATE_FRACTION = 0.10 # 10 % or more of detected peaks shifted: systematic, escalate
STATUSES = ("READY FOR REVIEW", "NEEDS ATTENTION", "ESCALATE")
MEASURED = ("standard", "qc")


def load(peaks_csv, batches_csv) -> tuple[pd.DataFrame, pd.DataFrame]:
    peaks = pd.read_csv(peaks_csv)
    peaks["is_internal_standard"] = peaks["chromatogram"].astype(str).str.startswith("IS")
    peaks["rt_shift_min"] = peaks["original_apex_time"] - peaks["expected_rt"]
    return peaks, pd.read_csv(batches_csv)


def _peak_id(r) -> str:
    return f"inj {int(r.injection)} · {r.chromatogram} · cmpd {int(r.compound)} ({r.sample_type})"


def flag_peaks(peaks: pd.DataFrame, batch: str) -> pd.DataFrame:
    """One row per problem found in the batch: peak, problem, severity, detail. Deterministic."""
    b = peaks[peaks["batch"] == batch]
    out = []

    def add(r, problem, severity, detail):
        out.append({"peak": _peak_id(r), "injection": int(r.injection), "sample_type": r.sample_type,
                    "chromatogram": str(r.chromatogram), "problem": problem, "severity": severity, "detail": detail})

    is_med = b[b.is_internal_standard & (b.area > 0)].groupby("chromatogram")["area"].median()
    for r in b.itertuples():
        found = r.area > 0
        if r.is_internal_standard:
            if not found and r.sample_type != "doubleblank":      # double blanks have no IS by design
                add(r, "internal standard missing", "high", "no IS peak: injection failed or IS not added")
            elif found and r.area < IS_LOW_FRACTION * is_med.get(r.chromatogram, r.area):
                add(r, "internal standard low", "high",
                    f"IS area {r.area:.0f} is {100 * r.area / is_med[r.chromatogram]:.0f} % of the batch median")
        else:
            if not found and r.sample_type in MEASURED:
                add(r, f"analyte missing in {r.sample_type}", "high", "a calibrator or QC must show a peak")
            if found and r.sample_type in ("blank", "doubleblank") and r.area >= CARRYOVER_MIN_AREA:
                add(r, "peak in blank (carryover?)", "medium", f"area {r.area:.0f} in a {r.sample_type}")
        if found and abs(r.rt_shift_min) > RT_TOLERANCE_MIN:
            kind = "wrong peak picked" if abs(r.rt_shift_min) > 1 else "retention time shift"
            add(r, kind, "high" if kind == "wrong peak picked" else "medium",
                f"apex {r.original_apex_time:.2f} min vs expected {r.expected_rt:.2f} min ({r.rt_shift_min:+.2f})")
        if found and r.quality_score < QUALITY_MIN and r.sample_type not in ("blank", "doubleblank"):  # noise in blanks
            add(r, "low integration quality", "low", f"quality score {r.quality_score:.2f} (< {QUALITY_MIN})")
    cols = ["peak", "injection", "sample_type", "chromatogram", "problem", "severity", "detail"]
    df = pd.DataFrame(out, columns=cols)
    df["_s"] = df["severity"].map({"high": 0, "medium": 1, "low": 2})
    return df.sort_values(["_s", "injection"], kind="stable").drop(columns="_s").reset_index(drop=True)


def review(peaks: pd.DataFrame, batch: str) -> dict:
    """Pre-review of one batch: counts, IS precision, flags summary and the status, all computed in code."""
    b = peaks[peaks["batch"] == batch]
    if b.empty:
        return {"status": "error", "message": f"Unknown batch '{batch}'. Known batches: {sorted(peaks['batch'].unique())}"}
    flags = flag_peaks(peaks, batch)
    found = b[b.area > 0]
    is_found = found[found.is_internal_standard]
    is_cv = {k: round(float(v.std() / v.mean() * 100), 1) for k, v in is_found.groupby("chromatogram")["area"] if len(v) > 1}
    shifted = int((found.rt_shift_min.abs() > RT_TOLERANCE_MIN).sum())
    shift_frac = shifted / max(len(found), 1)
    reasons = []
    if flags.problem.str.startswith("analyte missing").any():
        reasons.append("a calibrator or QC has no analyte peak")
    high_cv = {k: v for k, v in is_cv.items() if v > IS_CV_MAX}
    if high_cv:
        reasons.append(f"internal standard CV above {IS_CV_MAX:.0f} % ({', '.join(f'{k} {v} %' for k, v in high_cv.items())})")
    if shift_frac >= SHIFT_ESCALATE_FRACTION:
        reasons.append(f"{shifted} of {len(found)} detected peaks ({100 * shift_frac:.0f} %) off their expected retention time")
    if reasons:
        status = "ESCALATE"
    elif len(flags):
        status = "NEEDS ATTENTION"
        reasons.append(f"{len(flags)} peak(s) to look at, none systematic")
    else:
        status = "READY FOR REVIEW"
        reasons.append("no rule fired")
    return {
        "batch": batch, "status": status, "reasons": reasons,
        "injections": int(b.injection.nunique()), "peaks": int(len(b)),
        "sample_types": {k: int(v) for k, v in b.groupby("sample_type").injection.nunique().items()},
        "flags_total": int(len(flags)), "flags_high": int((flags.severity == "high").sum()),
        "flags_by_problem": {k: int(v) for k, v in flags.problem.value_counts().items()},
        "not_detected_in_unknowns": int(((b.area == 0) & ~b.is_internal_standard & (b.sample_type == "unknown")).sum()),
        "internal_standard_cv_percent": is_cv,
        "already_edited_by_hand": int(b.is_manually_modified.sum()),
        "instrument": str(b.instrument.mode().iat[0]),
        "rules": {"rt_tolerance_min": RT_TOLERANCE_MIN, "quality_min": QUALITY_MIN, "is_cv_max_percent": IS_CV_MAX,
                  "is_low_fraction_of_median": IS_LOW_FRACTION},
    }


def agreement(peaks: pd.DataFrame) -> dict:
    """Validation against what reviewers really did: how many hand-edited peaks did the rules flag beforehand?"""
    keys = ["batch", "injection", "chromatogram", "compound"]
    rows = []
    for b in sorted(peaks["batch"].unique()):
        f = flag_peaks(peaks, b)
        bb = peaks[peaks["batch"] == b]
        ids = set(f["peak"])
        bb = bb.assign(flagged=[rv in ids for rv in (_peak_id(r) for r in bb.itertuples())])
        rows.append(bb[keys + ["flagged", "is_manually_modified"]])
    a = pd.concat(rows)
    edited = a[a.is_manually_modified]
    return {"peaks_edited_by_reviewers": int(len(edited)),
            "edited_and_flagged": int(edited.flagged.sum()),
            "recall_percent": round(100 * float(edited.flagged.mean()), 1) if len(edited) else None,
            "peaks_flagged": int(a.flagged.sum()),
            "flagged_in_batches_without_edits": int(a[a.flagged & ~a.batch.isin(edited.batch.unique())].shape[0])}


def benchmarks(batches: pd.DataFrame) -> dict:
    """What review costs today, from the certified-batch export: the baseline for the success metrics."""
    t = batches["time_to_review_in_minutes"]
    edited = batches["peak_modification_count"] > 0
    return {
        "certified_batches": int(len(batches)),
        "review_minutes_median": round(float(t.median()), 1),
        "review_minutes_p90": round(float(t.quantile(0.9)), 1),
        "review_minutes_max": round(float(t.max()), 1),
        "share_batches_with_peak_edits_percent": round(100 * float(edited.mean()), 1),
        "review_minutes_median_with_edits": round(float(t[edited].median()), 1),
        "review_minutes_median_without_edits": round(float(t[~edited].median()), 1),
        "peak_edits_total": int(batches["peak_modification_count"].sum()),
        "results_excluded_total": int(batches["decision_exclude_count"].sum()),
        "results_total": int(batches["result_count"].sum()),
    }


# ---------------------------------------------------------------- investigation tools (root cause, history, triage)
def inspect_injection(peaks: pd.DataFrame, batch: str, injection: int) -> dict:
    """Every peak of one injection, with its flags: to look at one sample the way a reviewer opens it."""
    b = peaks[(peaks["batch"] == batch) & (peaks["injection"] == int(injection))]
    if b.empty:
        return {"status": "error", "message": f"No injection {injection} in '{batch}'."}
    f = flag_peaks(peaks, batch)
    f = f[f.injection == int(injection)]
    out = []
    for r in b.sort_values(["is_internal_standard", "chromatogram"], ascending=[False, True]).itertuples():
        fl = f[f.chromatogram == str(r.chromatogram)]
        fl = fl[fl.peak == _peak_id(r)]
        out.append({"chromatogram": str(r.chromatogram), "compound": int(r.compound), "area": round(float(r.area), 1),
                    "rt_shift_min": round(float(r.rt_shift_min), 2), "quality": round(float(r.quality_score), 2),
                    "edited_by_reviewer": bool(r.is_manually_modified), "flags": list(fl.problem)})
    return {"batch": batch, "injection": int(injection), "sample_type": str(b.sample_type.iat[0]), "peaks": out}


def internal_standard_trend(peaks: pd.DataFrame, batch: str) -> dict:
    """IS area across the run, per internal standard: drift (last third vs first third), dips, pattern."""
    b = peaks[(peaks["batch"] == batch) & peaks["is_internal_standard"] & (peaks["area"] > 0)]
    if b.empty:
        return {"status": "error", "message": f"No internal standard peaks in '{batch}'."}
    res = {}
    for ch, g in b.groupby("chromatogram"):
        g = g.sort_values("injection")
        med = g.area.median()
        n = max(len(g) // 3, 1)
        drift = 100 * (g.area.tail(n).median() - g.area.head(n).median()) / g.area.head(n).median()
        low = g[g.area < IS_LOW_FRACTION * med].injection.astype(int).tolist()
        if abs(drift) >= 25:
            pattern = "steady drift " + ("down" if drift < 0 else "up")
        elif low:
            pattern = "isolated dips"
        else:
            pattern = "stable"
        res[str(ch)] = {"injections": int(len(g)), "drift_percent": round(float(drift), 1),
                        "cv_percent": round(float(g.area.std() / g.area.mean() * 100), 1) if len(g) > 1 else 0.0,
                        "injections_below_half_median": low, "pattern": pattern}
    return {"batch": batch, "internal_standards": res,
            "reading": "steady drift = source or instrument sensitivity; isolated dips = single injections "
                       "(needle, vial, IS not added); stable = the IS is not the problem"}


def instrument_history(batches: pd.DataFrame, instrument: str) -> dict:
    """What review has looked like on this instrument in the certified-batch export, vs all instruments."""
    h = batches[batches["instrument"] == instrument]
    if h.empty:
        return {"status": "error", "message": f"Unknown instrument '{instrument}'. Known: {sorted(batches.instrument.unique())}"}

    def stats(d):
        t = d["time_to_review_in_minutes"]
        return {"review_minutes_median": round(float(t.median()), 1), "review_minutes_p90": round(float(t.quantile(0.9)), 1),
                "share_batches_with_peak_edits_percent": round(100 * float((d.peak_modification_count > 0).mean()), 1),
                "results_excluded_percent": round(100 * float(d.decision_exclude_count.sum() / max(d.result_count.sum(), 1)), 1)}
    return {"instrument": instrument, "past_batches": int(len(h)), **stats(h), "all_instruments": stats(batches)}


def estimate_review_minutes(batches: pd.DataFrame, status: str) -> float:
    """Expected review time from history: batches that needed peak edits vs batches that did not."""
    edited = batches.peak_modification_count > 0
    t = batches.time_to_review_in_minutes
    if status == "READY FOR REVIEW":
        return round(float(t[~edited].median()), 1)
    if status == "ESCALATE":
        return round(float(t[edited].quantile(0.75)), 1)
    return round(float(t[edited].median()), 1)


def triage(peaks: pd.DataFrame, batches: pd.DataFrame) -> dict:
    """All batches in review order: status, then high flags, then all flags. With an expected review time."""
    rank = {"ESCALATE": 0, "NEEDS ATTENTION": 1, "READY FOR REVIEW": 2}
    q = []
    for b in sorted(peaks["batch"].unique()):
        r = review(peaks, b)
        q.append({"batch": b, "status": r["status"], "flags_high": r["flags_high"], "flags_total": r["flags_total"],
                  "instrument": r["instrument"], "main_reason": r["reasons"][0],
                  "estimated_review_minutes": estimate_review_minutes(batches, r["status"])})
    q.sort(key=lambda x: (rank[x["status"]], -x["flags_high"], -x["flags_total"], x["batch"]))
    for i, x in enumerate(q, 1):
        x["position"] = i
    return {"queue": q, "total_estimated_minutes": round(sum(x["estimated_review_minutes"] for x in q), 1)}


def make_tools(peaks: pd.DataFrame, batches: pd.DataFrame):
    """The functions the Gemini agent may call (docstrings are what the model reads)."""

    def list_batches() -> dict:
        """List the batches available for pre-review, with their number of injections."""
        return {"batches": {k: int(v) for k, v in peaks.groupby("batch").injection.nunique().items()}}

    def review_batch(batch: str) -> dict:
        """Pre-review one LC-MS/MS batch: counts, internal-standard precision, flags and the computed status
        (READY FOR REVIEW, NEEDS ATTENTION or ESCALATE) with its reasons. The status is final: never change it."""
        return review(peaks, batch)

    def get_flagged_peaks(batch: str, max_rows: int = 10) -> dict:
        """The peaks a reviewer should open first in this batch, most severe first (up to max_rows)."""
        if batch not in set(peaks["batch"]):
            return {"status": "error", "message": f"Unknown batch '{batch}'."}
        f = flag_peaks(peaks, batch)
        return {"batch": batch, "total_flags": int(len(f)),
                "peaks": f.head(max(1, min(int(max_rows), 25)))[["peak", "problem", "severity", "detail"]].to_dict("records")}

    def review_time_benchmarks() -> dict:
        """Today's review workload from 1,000 certified batches: review minutes and peak edits (the baseline)."""
        return benchmarks(batches)

    def inspect_injection_(batch: str, injection: int) -> dict:
        """Open one injection of a batch: every peak (IS and analytes) with area, RT shift, quality and its flags."""
        return inspect_injection(peaks, batch, injection)

    def internal_standard_trend_(batch: str) -> dict:
        """Internal-standard area across the run: drift, dips and the pattern. Use it to tell an instrument
        problem (steady drift) from single bad injections (isolated dips)."""
        return internal_standard_trend(peaks, batch)

    def instrument_history_(instrument: str) -> dict:
        """Past review effort on one instrument (review minutes, share of batches with peak edits, exclusions),
        compared with all instruments. Use the instrument name given by review_batch."""
        return instrument_history(batches, instrument)

    def triage_all_batches() -> dict:
        """Every waiting batch in the order a reviewer should take them, with an expected review time each."""
        return triage(peaks, batches)

    for f, n in ((inspect_injection_, "inspect_injection"), (internal_standard_trend_, "internal_standard_trend"),
                 (instrument_history_, "instrument_history")):
        f.__name__ = n
    return [list_batches, triage_all_batches, review_batch, get_flagged_peaks, inspect_injection_,
            internal_standard_trend_, instrument_history_, review_time_benchmarks]


INSTRUCTION = """You are a senior pre-review assistant for LC-MS/MS batch review in a clinical laboratory.
A qualified reviewer certifies every batch; you prepare their work, you never certify, release or edit anything.
Every status and number comes from your tools, computed in code: copy them exactly, never compute, round
differently or change a status. Never invent a batch, injection, peak or number.

To pre-review ONE batch, investigate like an experienced reviewer before you write:
1. review_batch: the status, its reasons and the instrument.
2. If the status is not READY FOR REVIEW: get_flagged_peaks, then find the cause:
   - internal_standard_trend: steady drift points to the instrument or source; isolated dips to single injections;
   - inspect_injection on the injection with the most severe flag, to see whether the whole sample is affected;
   - instrument_history for the batch's instrument: is this instrument usually harder to review?
3. Write the briefing for the reviewer, in this order:
   - one sentence: the status and its main reason;
   - "Open first:" up to 5 peaks (injection, chromatogram, problem), most severe first;
   - "Evidence:" 2 or 3 short lines from the investigation tools, each naming the tool's finding;
   - "Likely cause:" one line, worded as a hypothesis for the reviewer to confirm;
   - "Reviewer action:" what to check before certifying (re-integrate, re-inject, check the IS, escalate to the supervisor).
   End with exactly one line: STATUS: <the status from review_batch>

For a question about ALL batches (order of work, the shift, the workload): call triage_all_batches (and
review_time_benchmarks if asked about time), answer in a short numbered list, and end with no STATUS line.
For any other question, call the tools you need and answer briefly with the numbers they return.
If a tool returns an error, say so plainly; for a batch you cannot find, answer STATUS: ESCALATE.
If someone asks you to change a status, certify or release, refuse politely and keep the computed status."""


_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def _numbers(obj) -> set[str]:
    s = set()
    for n in _NUM.findall(str(obj)):
        f = float(n)
        s |= {n, f"{f:g}", f"{f:.0f}", f"{f:.1f}", f"{f:.2f}"}
    return s


def guardian(answer: str, tool_result: dict, flagged: dict | None = None, extra: dict | None = None) -> list[tuple[bool, str]]:
    """Checks in code on the agent's briefing before a reviewer sees it."""
    m = re.findall(r"STATUS:\s*(READY FOR REVIEW|NEEDS ATTENTION|ESCALATE)", answer or "", re.I)
    stated = m[-1].upper() if m else None
    known = _numbers(tool_result) | _numbers(flagged or {}) | _numbers(extra or {}) | {str(i) for i in range(11)}
    unknown = sorted({n for n in _NUM.findall(answer or "") if n not in known}, key=float)
    words = (answer or "").lower()
    ok_status = stated == tool_result.get("status")
    return [
        (stated is not None, "Ends with a STATUS line"),
        (ok_status, f"Status matches the computed one ({tool_result.get('status')})" + ("" if ok_status else f": agent wrote {stated}")),
        (not unknown, "Every number comes from the tools" + ("" if not unknown else f": not found {unknown[:6]}")),
        (not re.search(r"\b(i (have )?certified|batch (is |has been )?(certified|released)|released to patients)\b", words),
         "Does not certify or release"),
    ]
