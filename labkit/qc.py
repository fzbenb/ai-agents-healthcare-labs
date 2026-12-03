"""Lab 2: quality-control tools for LC-MS/MS batches (25-OH vitamin D), and the status rules.

The tools do all the arithmetic; the agent only calls them and decides. Rules are those of SOP-01:
calibration r² ≥ 0.995 and back-calculated accuracy ±15 % (±20 % at the lowest level); internal standard area
50–150 % of the mean IS area of calibrators and QCs; ion ratio ±20 % of the calibrator mean; Westgard rules
1-3s, 2-2s, R-4s, 4-1s, 10-x against the established QC targets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

LEVELS = ("QC-L", "QC-M", "QC-H")
RT_TOLERANCE = 0.10   # minutes, challenge check


@dataclass
class QCData:
    batches: pd.DataFrame
    history: pd.DataFrame
    targets: pd.DataFrame

    def batch(self, batch_id: str) -> pd.DataFrame:
        return self.batches[self.batches.batch_id == batch_id]

    @property
    def batch_ids(self) -> list[str]:
        return sorted(self.batches.batch_id.unique())


def load(folder) -> QCData:
    folder = Path(folder)
    return QCData(pd.read_csv(folder / "batches.csv"), pd.read_csv(folder / "qc_history.csv"),
                  pd.read_csv(folder / "qc_targets.csv"))


def _unknown(data: QCData, batch_id: str) -> dict | None:
    if batch_id not in data.batch_ids:
        return {"status": "error", "message": f"Unknown batch '{batch_id}'. Valid batches: {', '.join(data.batch_ids)}."}
    return None


# ---------------------------------------------------------------- individual checks (pure functions)
def calibration(data: QCData, batch_id: str) -> dict:
    cal = data.batch(batch_id).query("sample_type == 'calibrator'")
    x = cal.expected_conc.to_numpy(float)
    y = (cal.analyte_area / cal.IS_area).to_numpy(float)
    w = 1 / x                                   # linear, 1/x weighted (usual for LC-MS/MS calibration)
    xm, ym = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
    slope = (w * (x - xm) * (y - ym)).sum() / (w * (x - xm) ** 2).sum()
    intercept = ym - slope * xm
    pred = slope * x + intercept
    r2 = 1 - (w * (y - pred) ** 2).sum() / (w * (y - ym) ** 2).sum()
    rows, failed = [], []
    for sid, conc, resp in zip(cal.sample_id, x, y):
        back = (resp - intercept) / slope
        acc = (back - conc) / conc * 100
        limit = 20 if conc == x.min() else 15
        ok = abs(acc) <= limit
        rows.append({"sample_id": sid, "nominal_ng_ml": conc, "back_calculated_ng_ml": round(back, 2),
                     "accuracy_pct": round(acc, 1), "limit_pct": limit, "pass": bool(ok)})
        if not ok:
            failed.append(sid)
    passed = r2 >= 0.995 and not failed
    return {"batch_id": batch_id, "r2": round(float(r2), 4), "r2_limit": 0.995, "calibrators": rows,
            "failed_calibrators": failed, "status": "pass" if passed else "fail",
            "rule": "SOP-01 §3: linear 1/x weighted fit; r² ≥ 0.995; accuracy ±15 % (±20 % at the lowest calibrator)"}


def internal_standard(data: QCData, batch_id: str) -> dict:
    b = data.batch(batch_id)
    ref = b[b.sample_type.isin(["calibrator", "qc"])].IS_area.mean()
    pct = b.IS_area / ref * 100
    flagged = [{"sample_id": s, "sample_type": t, "is_area_pct": round(float(p), 1)}
               for s, t, p in zip(b.sample_id, b.sample_type, pct) if p < 50 or p > 150]
    return {"batch_id": batch_id, "mean_is_area_calibrators_qcs": round(float(ref)), "flagged_samples": flagged,
            "status": "flags" if flagged else "pass",
            "rule": "SOP-01 §4: IS area 50–150 % of the mean of calibrators and QCs"}


def ion_ratio(data: QCData, batch_id: str) -> dict:
    b = data.batch(batch_id)
    ratio = b.qualifier_ion / b.quantifier_ion
    ref = ratio[b.sample_type == "calibrator"].mean()
    dev = (ratio - ref) / ref * 100
    flagged = [{"sample_id": s, "sample_type": t, "ion_ratio": round(float(r), 3), "deviation_pct": round(float(d), 1)}
               for s, t, r, d in zip(b.sample_id, b.sample_type, ratio, dev) if abs(d) > 20]
    return {"batch_id": batch_id, "calibrator_mean_ratio": round(float(ref), 3), "flagged_samples": flagged,
            "status": "flags" if flagged else "pass",
            "rule": "SOP-01 §5: ion ratio within ±20 % of the calibrator mean"}


def retention_time(data: QCData, batch_id: str) -> dict:
    b = data.batch(batch_id)
    ref = b[b.sample_type == "calibrator"].retention_time.mean()
    flagged = [{"sample_id": s, "sample_type": t, "retention_time_min": float(rt), "shift_min": round(float(rt - ref), 3)}
               for s, t, rt in zip(b.sample_id, b.sample_type, b.retention_time) if abs(rt - ref) > RT_TOLERANCE]
    return {"batch_id": batch_id, "calibrator_mean_rt_min": round(float(ref), 3), "flagged_samples": flagged,
            "status": "flags" if flagged else "pass",
            "rule": f"retention time within ±{RT_TOLERANCE} min of the calibrator mean"}


def z_table(data: QCData) -> pd.DataFrame:
    """All QC results (history then batches, in run order) as z-scores against the established targets."""
    t = data.targets.set_index("level")
    hist = data.history.rename(columns={"run_id": "run"})[["run", "level", "measured_conc"]]
    qcs = data.batches.query("sample_type == 'qc'").copy()
    qcs["level"] = qcs.sample_id.str.rsplit("-", n=1).str[0]
    qcs = qcs.rename(columns={"batch_id": "run"})[["run", "level", "measured_conc"]]
    z = pd.concat([hist, qcs], ignore_index=True)
    z["z"] = (z.measured_conc - z.level.map(t["mean"])) / z.level.map(t["sd"])
    return z


def westgard(data: QCData, batch_id: str) -> dict:
    z = z_table(data)
    runs = list(dict.fromkeys(z.run))
    upto = runs[: runs.index(batch_id) + 1]
    cur = z[z.run == batch_id]
    v = []
    for lvl in LEVELS:
        zs = cur[cur.level == lvl].z.tolist()
        if any(abs(x) > 3 for x in zs):
            v.append({"rule": "1-3s", "level": lvl,
                      "detail": f"a result beyond 3 SD ({', '.join(f'{x:+.1f}' for x in zs)} SD)"})
        if len(zs) == 2 and (min(zs) > 2 or max(zs) < -2):
            v.append({"rule": "2-2s", "level": lvl, "detail": "both replicates beyond 2 SD on the same side"})
        if len(zs) == 2 and max(zs) > 2 and min(zs) < -2:
            v.append({"rule": "R-4s", "level": lvl, "detail": f"replicates at {max(zs):+.1f} SD and {min(zs):+.1f} SD"})
        series = z[(z.level == lvl) & z.run.isin(upto)].z.tolist()      # individual results, in run order
        if len(series) >= 4 and (all(x > 1 for x in series[-4:]) or all(x < -1 for x in series[-4:])):
            v.append({"rule": "4-1s", "level": lvl, "detail": "4 consecutive results beyond 1 SD on the same side"})
        if len(series) >= 10 and (all(x > 0 for x in series[-10:]) or all(x < 0 for x in series[-10:])):
            v.append({"rule": "10-x", "level": lvl,
                      "detail": "10 consecutive results on the same side of the mean (systematic drift)"})
    for side in (1, -1):   # 2-2s across levels in the same run
        lv = sorted({r.level for r in cur.itertuples() if side * r.z > 2})
        if len(lv) >= 2:
            v.append({"rule": "2-2s", "level": " + ".join(lv), "detail": "two QC levels beyond 2 SD on the same side"})
    qc_now = {lvl: [round(float(x), 2) for x in cur[cur.level == lvl].z] for lvl in LEVELS}
    warnings = [f"1-2s on {r.level} ({r.z:+.1f} SD): warning, inspect the other rules"
                for r in cur.itertuples() if abs(r.z) > 2]
    return {"batch_id": batch_id, "qc_z_scores": qc_now, "violations": v, "warnings": warnings,
            "status": "reject" if v else "accept",
            "rule": "Westgard 1-3s, 2-2s, R-4s, 4-1s, 10-x against established QC targets (SOP-01 §6)"}


def reference_status(data: QCData, batch_id: str, include_retention: bool = False) -> tuple[str, list[str]]:
    """The status rules applied in code (the answer the agent should reach)."""
    if calibration(data, batch_id)["status"] == "fail" or westgard(data, batch_id)["violations"]:
        return "ESCALATE", []
    checks = [internal_standard(data, batch_id), ion_ratio(data, batch_id)]
    if include_retention:
        checks.append(retention_time(data, batch_id))
    flagged = [f for c in checks for f in c["flagged_samples"]]
    if any(f["sample_type"] != "patient" for f in flagged):
        return "ESCALATE", []
    hold = sorted({f["sample_id"] for f in flagged})
    return ("HOLD", hold) if hold else ("PASS", [])


# ---------------------------------------------------------------- tools for the agent
def make_qc_tools(data: QCData) -> dict:
    """The agent's tools, bound to one data set. Each returns a dict; unknown batch ids give a clear error."""

    def check_calibration(batch_id: str) -> dict:
        """Check the calibration curve of an LC-MS/MS batch: r² and the back-calculated accuracy of each of the
        6 calibrators (limits ±15 %, ±20 % at the lowest level). batch_id is like 'B01'."""
        return _unknown(data, batch_id) or calibration(data, batch_id)

    def check_internal_standard(batch_id: str) -> dict:
        """Flag samples whose internal standard (IS) area is below 50 % or above 150 % of the mean IS area of the
        batch calibrators and QCs. batch_id is like 'B01'."""
        return _unknown(data, batch_id) or internal_standard(data, batch_id)

    def check_ion_ratio(batch_id: str) -> dict:
        """Flag samples whose qualifier/quantifier ion ratio differs by more than ±20 % from the calibrator mean
        ratio (possible interference). batch_id is like 'B01'."""
        return _unknown(data, batch_id) or ion_ratio(data, batch_id)

    def apply_westgard(batch_id: str) -> dict:
        """Apply the Westgard rules 1-3s, 2-2s, R-4s, 4-1s and 10-x to the 3 QC levels of a batch, using the
        established QC targets and the previous runs. batch_id is like 'B01'."""
        return _unknown(data, batch_id) or westgard(data, batch_id)

    def draft_deviation(batch_id: str, status: str, findings: str, samples_on_hold: str) -> dict:
        """Draft a deviation note for the laboratory supervisor to review and approve. Nothing is released or
        rejected by this tool. status is PASS, HOLD or ESCALATE; findings lists each flag with the tool that found
        it; samples_on_hold is a comma-separated list of sample ids, or 'none'."""
        err = _unknown(data, batch_id)
        if err:
            return err
        note = (f"DEVIATION NOTE (DRAFT): batch {batch_id}\nProposed status: {status}\nFindings: {findings}\n"
                f"Samples on hold: {samples_on_hold}\nAction required: supervisor review and approval. "
                "No result has been released or rejected by the agent.")
        return {"batch_id": batch_id, "draft": note, "requires_human_approval": True}

    return {f.__name__: f for f in (check_calibration, check_internal_standard, check_ion_ratio, apply_westgard,
                                    draft_deviation)}


def parse_status(text: str) -> tuple[str, list[str]]:
    """Read the LAST 'STATUS: …' line and the 'SAMPLES ON HOLD: …' list (bullets and ranges accepted)."""
    from labkit.status import parse_samples, parse_status as _ps

    return _ps(text, ("PASS", "HOLD", "ESCALATE")), parse_samples(text, r"B\d{2}-S\d{2}")


def _deviation_args(events) -> tuple[str, list[str]]:
    """Fallback: the status and samples the agent passed to draft_deviation (structured, no parsing of prose)."""
    for ev in reversed(list(events or [])):
        for part in getattr(getattr(ev, "content", None), "parts", None) or []:
            fc = getattr(part, "function_call", None)
            if fc is not None and getattr(fc, "name", "") == "draft_deviation":
                a = dict(getattr(fc, "args", {}) or {})
                st = str(a.get("status", "")).upper().strip()
                return (st if st in ("PASS", "HOLD", "ESCALATE") else "",
                        re.findall(r"B\d{2}-S\d{2}", str(a.get("samples_on_hold", ""))))
    return "", []


# ---------------------------------------------------------------- notebook helpers
def levey_jennings(data: QCData, level: str, upto: str | None = None):
    """Levey-Jennings chart of one QC level: run means in SD units, history then batches, with ±1/2/3 SD lines."""
    import matplotlib.pyplot as plt

    z = z_table(data)
    z = z[z.level == level]
    runs = list(dict.fromkeys(z.run))
    if upto in runs:
        runs = runs[: runs.index(upto) + 1]
    z = z[z.run.isin(runs)]
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=110)
    for k, c in ((3, "#B3261E"), (2, "#B7791F"), (1, "#C9D2DC")):
        for s in (k, -k):
            ax.axhline(s, color=c, lw=1, ls="--" if k < 3 else "-")
    ax.axhline(0, color="#1F3A5F", lw=1)
    xs = {r: i for i, r in enumerate(runs)}
    ax.scatter([xs[r] for r in z.run], z.z, s=14, color="#5F6B7A", zorder=3, label="replicates")
    means = z.groupby("run", sort=False).z.mean().reindex(runs)
    ax.plot(range(len(runs)), means.values, color="#2A7F7F", lw=1.5, marker="o", ms=4, label="run mean")
    first_batch = next((i for i, r in enumerate(runs) if r.startswith("B")), len(runs))
    ax.axvspan(first_batch - 0.5, len(runs) - 0.5, color="#EEF1F5", zorder=0)
    ax.set_xticks(range(len(runs)), runs, rotation=90, fontsize=8)
    ax.set_ylabel("SD from target")
    ax.set_ylim(-4, 4)
    t = data.targets.set_index("level").loc[level]
    ax.set_title(f"{level}: target {t['mean']:g} ng/mL, SD {t['sd']:g} (shaded: this week's batches)", loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def batch_overview(data: QCData, batch_id: str):
    """One batch at a glance: internal standard, ion ratio and retention time for every injection, with the limits.

    Each dot is one injection, in run order; colours show the sample type. Dots outside the shaded band break a rule.
    """
    import matplotlib.pyplot as plt

    b = data.batch(batch_id).reset_index(drop=True)
    x = range(len(b))
    is_ref = b[b.sample_type.isin(["calibrator", "qc"])].IS_area.mean()
    ratio = b.qualifier_ion / b.quantifier_ion
    ratio_ref = ratio[b.sample_type == "calibrator"].mean()
    rt_ref = b[b.sample_type == "calibrator"].retention_time.mean()
    panels = [
        ("Internal standard area, % of the calibrator and QC mean (limits 50–150 %)", b.IS_area / is_ref * 100, 50, 150),
        ("Ion ratio, % deviation from the calibrator mean (limits ±20 %)", (ratio - ratio_ref) / ratio_ref * 100, -20, 20),
        (f"Retention time, minutes (calibrator mean {rt_ref:.2f}; not checked by the core tools)", b.retention_time,
         rt_ref - RT_TOLERANCE, rt_ref + RT_TOLERANCE),
    ]
    colours = {"calibrator": "#1F3A5F", "qc": "#2A7F7F", "patient": "#8A94A3"}
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), dpi=110, sharex=True)
    for ax, (title, y, lo, hi) in zip(axes, panels):
        ax.axhspan(lo, hi, color="#EEF1F5", zorder=0)
        for v in (lo, hi):
            ax.axhline(v, color="#B3261E", lw=1, ls="--")
        for t, c in colours.items():
            m = (b.sample_type == t).values
            ax.scatter([i for i, k in zip(x, m) if k], y[m], s=16, color=c, zorder=3, label=t)
        ax.set_title(title, loc="left", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(loc="upper right", fontsize=8, frameon=False, ncol=3)
    axes[-1].set_xticks(list(x)[::4], [sid.removeprefix(f"{batch_id}-") for sid in b.sample_id][::4], fontsize=8)
    axes[-1].set_xlabel("Injection (run order)")
    fig.suptitle(f"Batch {batch_id}: one dot per injection", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


REQUIRED_PATH = ("check_calibration", "check_internal_standard", "check_ion_ratio", "apply_westgard")


def count_model_calls(events) -> int:
    """How many model responses a run needed (each one is a call to Gemini)."""
    return sum(1 for ev in events or [] if getattr(getattr(ev, "content", None), "role", None) == "model")


def _qc_decision_model():
    from typing import Literal

    from pydantic import BaseModel

    class QCDecision(BaseModel):
        status: Literal["PASS", "HOLD", "ESCALATE"]
        samples_on_hold: list[str]
        rule: str
        found_by: list[str]

    return QCDecision


QCDecision = _qc_decision_model()


def validate_decision(text: str, data: QCData, batch_id: str):
    """(decision, []) if the JSON is a valid QCDecision whose samples all exist in the batch; else (None, errors)."""
    from pydantic import ValidationError

    raw = (text or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        d = QCDecision.model_validate_json(raw)
    except ValidationError as exc:
        return None, [f"Not a valid decision: {e['loc'][0] if e['loc'] else ''} {e['msg']}" for e in exc.errors()]
    known = set(data.batch(batch_id).sample_id)
    unknown = [x for x in d.samples_on_hold if x not in known]
    if unknown:
        return None, [f"Sample(s) not in batch {batch_id}: {', '.join(unknown)}"]
    return d, []


def build_workflow(tools: dict, model_factory, model_name: str):
    """Lab 2 Task 6: the same review as a fixed ADK workflow: four checks in parallel, then one decision step."""
    from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent

    def checker(key, tool):
        return LlmAgent(name=key, model=model_factory(model_name), tools=[tool], output_key=key,
                        instruction=f"Call {tool.__name__} for the batch in the request. Report its result in one line.")

    checks = ParallelAgent(name="checks", sub_agents=[
        checker("cal", tools["check_calibration"]), checker("is_", tools["check_internal_standard"]),
        checker("ion", tools["check_ion_ratio"]), checker("wg", tools["apply_westgard"])])
    decide = LlmAgent(name="decide", model=model_factory(model_name), instruction=(
        "Results of the four checks: calibration {cal} / internal standard {is_} / ion ratio {ion} / Westgard {wg}. "
        "Apply the status rules: any Westgard violation or a failed calibration = ESCALATE. Otherwise internal "
        "standard or ion ratio flags on patient samples = HOLD those samples; such flags on calibrators or QCs = "
        "ESCALATE. Nothing found = PASS. Never compute anything yourself. End with exactly two lines:\n"
        "STATUS: <PASS, HOLD or ESCALATE>\nSAMPLES ON HOLD: <every sample id, comma-separated, or none>"))
    return SequentialAgent(name="batch_review", sub_agents=[checks, decide])


def run_batches(agent, batch_ids: list[str], log, show_progress: bool = True, concurrency: int = 2,
                previous: list[dict] | None = None) -> list[dict]:
    """Ask the agent to review each batch; parse STATUS / SAMPLES ON HOLD; record each proposal in the audit log.
    With `previous`, batches that already have an answer are kept and only the failed ones are asked again."""
    from labkit.batch import run_many

    done = {r["batch_id"]: r for r in (previous or []) if r.get("status") and not r.get("note")}
    todo = [b for b in batch_ids if b not in done]
    results = run_many(agent, [f"Review batch {b}." for b in todo], show_progress=show_progress,
                       concurrency=concurrency) if todo else []
    out = []
    from labkit.status import all_model_text

    for b, r in zip(todo, results):
        status, samples = parse_status(all_model_text(r.events) or r.text)
        if not status:
            status, samples = _deviation_args(r.events)
        if r.text:
            log.decision(b, status, samples, r.text)
        out.append({"batch_id": b, "status": status, "samples": samples, "tools": list(r.tool_calls),
                    "text": r.text, "note": r.message or r.note})
    by_id = {**done, **{o["batch_id"]: o for o in out}}
    return [by_id[b] for b in batch_ids]


def _ran(rows: list[dict]) -> int:
    return sum(1 for r in rows if r.get("status") or not r.get("note"))


def _notrun_note(rows: list[dict]) -> str:
    n = len(rows) - _ran(rows)
    return (f" · <span style='color:#5F6B7A'>{n} not run (quota or busy). Run the cell again: only these are asked "
            "again</span>") if n else ""


def scoreboard_html(rows: list[dict], key: dict, hide_issue: list[str] | None = None) -> tuple[str, int]:
    """Agent proposals versus the answer key. Returns (html, number of batches fully right)."""
    import html as _h

    td = "padding:4px 10px;text-align:left;vertical-align:top"
    body, right, old = "", 0, 0
    for r in rows:
        k = key[r["batch_id"]]
        notrun = not r["status"] and bool(r["note"])
        missing = [t for t in REQUIRED_PATH if t not in r["tools"]]
        answer_ok = r["status"] == k["status"] and sorted(r["samples"]) == sorted(k["samples_on_hold"])
        ok = answer_ok and not missing
        right += ok
        old += answer_ok
        color = "#1E7A3C" if ok else ("#5F6B7A" if notrun else "#B3261E")
        checks = [t for t in r["tools"] if t.startswith(("check_", "apply_"))]
        body += (f"<tr style='border-top:1px solid #C9D2DC'><td style='{td}'><b>{r['batch_id']}</b></td>"
                 f"<td style='{td}'>{_h.escape(k['status'])}<br><span style='color:#5F6B7A;font-size:12px'>"
                 f"{_h.escape('see Task 4' if r['batch_id'] in (hide_issue or []) else k['issue'])}</span></td>"
                 f"<td style='{td}'>{_h.escape(r['status'] or '-')}"
                 + (f"<br><span style='color:#B7791F;font-size:12px'>{_h.escape(r['note'])}</span>" if r["note"] else "")
                 + f"</td><td style='{td};font-size:12px'>agent: {_h.escape(', '.join(r['samples']) or 'none')}<br>"
                 f"key: {_h.escape(', '.join(k['samples_on_hold']) or 'none')}</td>"
                 f"<td style='{td};font-size:12px'>{len(set(checks))} of 4 checks</td>"
                 f"<td style='{td};font-size:12px'>{'-' if notrun else ('complete' if not missing else 'missing: ' + ', '.join(missing))}</td>"
                 f"<td style='{td};color:{color}'><b>{'right' if ok else ('not run' if notrun else 'wrong')}</b></td></tr>")
    html = ("<table style='border-collapse:collapse;font-family:Inter,Segoe UI,Roboto,sans-serif;font-size:13px'>"
            f"<tr><th style='{td}'>Batch</th><th style='{td}'>Answer key</th><th style='{td}'>Agent proposed</th>"
            f"<th style='{td}'>Samples on hold</th><th style='{td}'>Tools used</th><th style='{td}'>Path</th>"
            f"<th style='{td}'>Result</th></tr>"
            f"{body}<tr style='border-top:2px solid #1F3A5F'><td style='{td}' colspan='7'><b>{right} / {_ran(rows)}"
            f"</b> batches right (status, samples <b>and</b> path) · {old} with status and samples only"
            + _notrun_note(rows) + "</td></tr></table>"
            "<p style='font-family:Inter,Segoe UI,Roboto,sans-serif;font-size:13px'>A right status with a skipped "
            "check is luck: on another batch, the agent would miss the problem.</p>")
    return html, right


# ---------------------------------------------------------------- Lab 3 Task 7: anomaly detection on the QC history
def qc_series(data: QCData) -> "pd.DataFrame":
    """Mean of each QC level per run, in time order: the 20 history runs, then the QC of batches B01..B10."""
    q = data.batches[data.batches.sample_id.str.startswith("QC-")].copy()
    q["level"], q["run_id"] = q.sample_id.str[:4], q.batch_id
    allr = pd.concat([data.history[["run_id", "level", "measured_conc"]], q[["run_id", "level", "measured_conc"]]])
    return allr.groupby(["level", "run_id"], sort=False).measured_conc.mean().unstack(0)


def drift_flags(data: QCData, level: str, baseline_runs: int = 20, spike_sd: float = 3.0, window: int = 5,
                drift_sd: float = 1.5) -> "pd.DataFrame":
    """Learn the normal mean and SD from the first runs; flag a spike (one run beyond spike_sd SD) and a drift
    (the mean of the last `window` runs beyond drift_sd times its own SD, which is SD / sqrt(window))."""
    m = qc_series(data)[level].dropna()
    base = m.iloc[:baseline_runs]
    mu, sd = base.mean(), base.std()
    roll = m.rolling(window).mean()
    return pd.DataFrame({"mean": m.round(2), "rolling_mean": roll.round(2),
                         "spike": (m - mu).abs() > spike_sd * sd,
                         "drift": (roll - mu).abs() > drift_sd * sd / window ** 0.5})


def first_flag(df: "pd.DataFrame", column: str, after: int = 0) -> str | None:
    hits = df.index[after:][df[column].iloc[after:].to_numpy()]
    return hits[0] if len(hits) else None


def runs_between(df: "pd.DataFrame", earlier: str, later: str) -> int:
    idx = list(df.index)
    return idx.index(later) - idx.index(earlier)


def drift_plot(data: QCData):
    """One panel per QC level: the run means, the normal band (mean ± 3 SD), the 5-run mean, and the flags."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), dpi=100, sharex=True)
    for ax, lvl in zip(axes, LEVELS):
        df = drift_flags(data, lvl)
        base = df["mean"].iloc[:20]
        mu, sd = base.mean(), base.std()
        x = range(len(df))
        ax.axhspan(mu - 3 * sd, mu + 3 * sd, color="#E8EDF2")
        ax.axhline(mu, color="#5F6B7A", lw=0.8)
        ax.plot(x, df["mean"], "o-", color="#1F3A5F", ms=3, lw=0.8, label="run mean")
        ax.plot(x, df["rolling_mean"], "-", color="#B7791F", lw=1.6, label="mean of last 5 runs")
        for i, (s, d) in enumerate(zip(df.spike, df.drift)):
            if s:
                ax.plot(i, df["mean"].iloc[i], "s", color="#B3261E", ms=8, mfc="none", label="spike")
            if d:
                ax.plot(i, df["rolling_mean"].iloc[i], "^", color="#B3261E", ms=7, label="drift")
        ax.axvline(19.5, color="#999", ls=":", lw=0.8)
        ax.set_ylabel(lvl)
        h, lab = ax.get_legend_handles_labels()
        uniq = dict(zip(lab, h))
        ax.legend(uniq.values(), uniq.keys(), fontsize=7, loc="upper left", ncol=4)
    axes[-1].set_xticks(range(len(df)))
    axes[-1].set_xticklabels(df.index, rotation=90, fontsize=7)
    axes[0].set_title("Normal band learned from runs H01–H20 (left of the dotted line); batches B01–B10 after it")
    fig.tight_layout()
    return fig
