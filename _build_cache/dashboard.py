"""Animated HTML dashboard for the Lab 8 trainer reference (black and white, no external libraries).

Inline SVG + CSS animations + a little JavaScript: runs in Colab, Jupyter and exported HTML. Base styles are
the final state; animations play from an empty start and are off when printing, so a PDF shows the finished view.
"""
from __future__ import annotations

import html as _h
import json
import uuid

INK, MID, LIGHT, FAINT = "#111111", "#6B6B6B", "#BDBDBD", "#EDEDED"
ACCENT = INK   # colour for "high" / ESCALATE; the app switches it with set_theme("warm")
RANK = {"ESCALATE": 0, "NEEDS ATTENTION": 1, "READY FOR REVIEW": 2}

CSS = """
<style>
.brd{font-family:Helvetica,Arial,sans-serif;color:#111;max-width:1120px;line-height:1.35}
.brd *{box-sizing:border-box}
.brd h2{margin:6px 0 2px;font-size:22px;letter-spacing:-.2px}
.brd .sub{color:#555;font-size:12px;margin-bottom:14px}
.brd .row{display:flex;gap:12px;flex-wrap:wrap}
.brd .tile{flex:1;min-width:170px;border:1px solid #111;border-radius:6px;padding:12px 14px;background:#fff;
  animation:brd-rise .6s cubic-bezier(.2,.7,.2,1) both;transition:transform .2s,box-shadow .2s}
.brd .tile:hover,.brd .card:hover,.brd .panel:hover{transform:translateY(-3px);box-shadow:0 6px 18px rgba(0,0,0,.12)}
.brd .tile .v{font-size:30px;font-weight:800;letter-spacing:-.5px}
.brd .tile .l{font-size:12px;color:#444}
.brd .panel{border:1px solid #CCC;border-radius:6px;padding:12px 14px;background:#fff;margin-top:12px;
  animation:brd-rise .7s cubic-bezier(.2,.7,.2,1) both;transition:transform .2s,box-shadow .2s}
.brd .panel h3{margin:0 0 8px;font-size:13px;text-transform:uppercase;letter-spacing:.8px}
.brd .badge{display:inline-block;padding:2px 9px;border:1.5px solid #111;border-radius:3px;font-weight:700;
  font-size:11px;letter-spacing:.5px;background:#fff;color:#111;white-space:nowrap}
.brd .badge.ESCALATE{background:#111;color:#fff;animation:brd-pulse 1.8s ease-in-out 1s infinite}
.brd .badge.READY{border-style:dashed}
.brd .bar{height:10px;background:#EDEDED;border-radius:5px;overflow:hidden;position:relative}
.brd .bar i{position:absolute;left:0;top:0;bottom:0;border-radius:5px;transform-origin:left;
  animation:brd-grow 1.1s cubic-bezier(.2,.7,.2,1) both}
.brd table{border-collapse:collapse;width:100%;font-size:12px}
.brd th{text-align:left !important;border-bottom:2px solid #111;padding:6px;background:#fff}
.brd td{border-bottom:1px solid #DDD;padding:6px;vertical-align:middle;text-align:left !important;background:#fff}
.brd tr.r{animation:brd-slide .55s cubic-bezier(.2,.7,.2,1) both}
.brd tr.r:hover td{background:#F5F5F5}
.brd .grow-y{transform-origin:bottom;transform-box:fill-box;animation:brd-growy .9s cubic-bezier(.2,.7,.2,1) both}
.brd .dot{transform-box:fill-box;transform-origin:center;animation:brd-pop .45s ease-out both}
.brd .draw{stroke-dasharray:var(--len);stroke-dashoffset:0;animation:brd-draw 1.8s ease-in-out both}
.brd .ring{transform:rotate(-90deg);transform-origin:50% 50%}
.brd .ring .arc{animation:brd-ring 1.6s cubic-bezier(.2,.7,.2,1) .3s both}
.brd .scan{position:relative;overflow:hidden}
.brd .scan:after{content:'';position:absolute;top:0;bottom:0;width:60px;left:-80px;
  background:linear-gradient(90deg,transparent,rgba(0,0,0,.06),transparent);animation:brd-scan 2.4s ease-in-out .8s 2}
.brd .card{border:1px solid #111;border-radius:6px;padding:12px 14px;margin:10px 0;background:#fff;
  animation:brd-slide .6s cubic-bezier(.2,.7,.2,1) both;transition:transform .2s,box-shadow .2s}
.brd .step{display:flex;gap:10px;align-items:flex-start;margin:6px 0;animation:brd-slide .45s ease-out both}
.brd .step .n{flex:none;width:22px;height:22px;border-radius:50%;background:#111;color:#fff;font-size:11px;
  font-weight:700;display:flex;align-items:center;justify-content:center}
.brd .step code{background:#F2F2F2;padding:1px 5px;border-radius:3px;font-size:11.5px}
.brd .muted{color:#555;font-size:11.5px}
.brd .check{font-size:11.5px;animation:brd-fade .4s ease-out both}
.brd .typed{white-space:pre-wrap;font-size:13px;line-height:1.5}
@keyframes brd-rise{from{opacity:0;transform:translateY(14px)}}
@keyframes brd-slide{from{opacity:0;transform:translateX(-18px)}}
@keyframes brd-fade{from{opacity:0}}
@keyframes brd-grow{from{transform:scaleX(0)}}
@keyframes brd-growy{from{transform:scaleY(0)}}
@keyframes brd-pop{from{opacity:0;transform:scale(0)}}
@keyframes brd-draw{from{stroke-dashoffset:var(--len)}}
@keyframes brd-ring{from{stroke-dashoffset:var(--circ)}}
@keyframes brd-pulse{50%{box-shadow:0 0 0 5px rgba(17,17,17,.18)}}
@keyframes brd-scan{to{left:110%}}
@media print{.brd *,.brd *:after{animation:none !important}}
</style>
"""
_MONO_CSS = CSS

_WARM_EXTRA = """
<style>
.brd{color:#1F1E1D;font-family:'Söhne','Inter','Helvetica Neue',Arial,sans-serif}
.brd h2{font-family:'Tiempos Headline','Iowan Old Style','Palatino Linotype',Georgia,serif;font-weight:500;font-size:30px;letter-spacing:-.6px}
.brd .tile{border:1px solid #E3DDD3;border-radius:14px;background:#FFFDF9;box-shadow:0 1px 0 rgba(31,30,29,.04)}
.brd .tile .v{font-family:'Tiempos Headline','Iowan Old Style',Georgia,serif;font-weight:500;font-size:36px}
.brd .panel,.brd .card{border:1px solid #E3DDD3;border-radius:14px;background:#FFFDF9}
.brd .panel h3{font-size:11px;color:#8A8378;font-weight:600;letter-spacing:1.4px}
.brd th,.brd td{background:#FFFDF9;border-color:#ECE6DC}
.brd th{border-bottom:1px solid #1F1E1D}
.brd tr.r:hover td{background:#F7F2EA}
.brd .badge{border-color:#1F1E1D;border-radius:999px;padding:3px 11px;background:#FFFDF9}
.brd .badge.ESCALATE{background:#D97757;border-color:#D97757;color:#fff}
.brd .bar{background:#F0EBE3}
.brd .step .n{background:#D97757}
.brd .step code{background:#F3EEE6}
.brd .muted{color:#7A7368}
.brd .scan:after{background:linear-gradient(90deg,transparent,rgba(217,119,87,.10),transparent)}
</style>
"""


def set_theme(name: str = "mono") -> None:
    """mono: black and white (notebook, PDF). warm: ivory, serif headings, clay accent (the live app)."""
    global INK, MID, LIGHT, FAINT, ACCENT, CSS
    if name == "warm":
        INK, MID, LIGHT, FAINT, ACCENT = "#1F1E1D", "#9A9286", "#D9D1C4", "#F0EBE3", "#D97757"
        CSS = _MONO_CSS + _WARM_EXTRA
    else:
        INK, MID, LIGHT, FAINT = "#111111", "#6B6B6B", "#BDBDBD", "#EDEDED"
        ACCENT, CSS = INK, _MONO_CSS


_JS = """
<script>
(function(){
  var root=document.getElementById('%s'); if(!root) return;
  if(window.matchMedia && window.matchMedia('print').matches) return;
  root.querySelectorAll('[data-count]').forEach(function(el){
    var end=parseFloat(el.getAttribute('data-count')), dec=parseInt(el.getAttribute('data-dec')||'0'),
        suf=el.getAttribute('data-suf')||'', t0=null, dur=1300;
    function f(ts){ if(!t0) t0=ts; var k=Math.min((ts-t0)/dur,1), e=1-Math.pow(1-k,3);
      el.textContent=(end*e).toFixed(dec)+suf; if(k<1) requestAnimationFrame(f); }
    requestAnimationFrame(f);
  });
  root.querySelectorAll('[data-type]').forEach(function(el,j){
    var full=el.textContent, i=0; el.textContent='';
    setTimeout(function tick(){ i=Math.min(i+4,full.length); el.textContent=full.slice(0,i);
      if(i<full.length) setTimeout(tick,12); }, 400+j*250);
  });
})();
</script>
"""


def _wrap(inner: str) -> str:
    uid = "brd-" + uuid.uuid4().hex[:8]
    return f"{CSS}<div class='brd' id='{uid}'>{inner}</div>" + (_JS % uid)


def _e(x) -> str:
    return _h.escape(str(x))


def badge(status: str) -> str:
    return f"<span class='badge {status.split()[0]}'>{_e(status)}</span>"


def _count(value: float, dec: int = 0, suf: str = "") -> str:
    return f"<span data-count='{value}' data-dec='{dec}' data-suf='{_e(suf)}'>{value:.{dec}f}{_e(suf)}</span>"


def _tile(value_html: str, label: str, delay: float) -> str:
    return f"<div class='tile' style='animation-delay:{delay:.2f}s'><div class='v'>{value_html}</div><div class='l'>{_e(label)}</div></div>"


def _ring(percent: float, label: str) -> str:
    r, c = 46, 2 * 3.14159 * 46
    off = c * (1 - percent / 100)
    return (f"<svg width='130' height='130' viewBox='0 0 130 130'>"
            f"<g class='ring'><circle cx='65' cy='65' r='{r}' fill='none' stroke='{FAINT}' stroke-width='12'/>"
            f"<circle class='arc' cx='65' cy='65' r='{r}' fill='none' stroke='{ACCENT}' stroke-width='12' stroke-linecap='round'"
            f" stroke-dasharray='{c:.1f}' stroke-dashoffset='{off:.1f}' style='--circ:{c:.1f}'/></g>"
            f"<text x='65' y='66' text-anchor='middle' font-size='24' font-weight='800'>{_count(percent, 0, '%')}</text>"
            f"<text x='65' y='84' text-anchor='middle' font-size='9.5' fill='#444'>{_e(label)}</text></svg>")


def rt_strip(peaks, tol: float) -> str:
    found = peaks[peaks.area > 0]
    names = sorted(found.batch.unique())
    W, H, L, T, B = 520, 230, 46, 14, 30
    lo, hi = -0.6, 0.6
    y = lambda v: T + (hi - max(lo, min(hi, v))) / (hi - lo) * (H - T - B)
    colw = (W - L - 10) / len(names)
    parts = [f"<rect x='{L}' y='{y(tol):.1f}' width='{W - L - 10}' height='{y(-tol) - y(tol):.1f}' fill='{FAINT}'/>"]
    for v in (-0.5, -0.25, 0, 0.25, 0.5):
        parts.append(f"<text x='{L - 6}' y='{y(v) + 3:.1f}' text-anchor='end' font-size='9' fill='#444'>{v:+.2f}</text>")
    k = 0
    for i, b in enumerate(names):
        cx0 = L + colw * i + colw / 2
        for j, v in enumerate(found[found.batch == b].rt_shift_min.tolist()):
            jitter = ((j * 37) % 23 - 11) / 11 * colw * 0.32
            out = abs(v) > tol
            parts.append(f"<circle class='dot' cx='{cx0 + jitter:.1f}' cy='{y(v):.1f}' r='{2.4 if out else 1.6}' "
                         f"fill='{ACCENT if out else MID}' fill-opacity='{0.9 if out else 0.35}' style='animation-delay:{0.2 + (k % 400) * 0.004:.3f}s'/>")
            k += 1
        parts.append(f"<text x='{cx0:.1f}' y='{H - 10}' text-anchor='middle' font-size='10.5' font-weight='700'>{_e(b.replace('Batch ', 'B'))}</text>")
    return f"<svg width='100%' viewBox='0 0 {W} {H}'>{''.join(parts)}</svg>"


def is_lines(peaks, low_fraction: float) -> str:
    d = peaks[peaks.is_internal_standard & (peaks.area > 0)]
    names = sorted(d.batch.unique())
    pw, ph, gap = 200, 110, 14
    W = len(names) * (pw + gap)
    parts = []
    y = lambda r: 12 + (1.6 - max(0, min(1.6, r))) / 1.6 * (ph - 26)
    for i, b in enumerate(names):
        x0 = i * (pw + gap)
        bd = d[d.batch == b]
        inj = sorted(bd.injection.unique())
        xmap = {v: x0 + 8 + (pw - 16) * k / max(len(inj) - 1, 1) for k, v in enumerate(inj)}
        parts.append(f"<rect x='{x0}' y='4' width='{pw}' height='{ph}' fill='none' stroke='{LIGHT}' rx='4'/>")
        parts.append(f"<line x1='{x0 + 4}' x2='{x0 + pw - 4}' y1='{y(low_fraction):.1f}' y2='{y(low_fraction):.1f}' stroke='{INK}' stroke-dasharray='3 3' stroke-width='.8'/>")
        parts.append(f"<line x1='{x0 + 4}' x2='{x0 + pw - 4}' y1='{y(1):.1f}' y2='{y(1):.1f}' stroke='{LIGHT}' stroke-width='.8'/>")
        for n, (ch, g) in enumerate(bd.groupby("chromatogram")):
            g = g.sort_values("injection")
            ratio = g.area / g.area.median()
            pts = [(xmap[a], y(r)) for a, r in zip(g.injection, ratio)]
            length = sum(((pts[k][0] - pts[k - 1][0]) ** 2 + (pts[k][1] - pts[k - 1][1]) ** 2) ** .5 for k in range(1, len(pts))) + 1
            path = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
            parts.append(f"<polyline class='draw' points='{path}' fill='none' stroke='{[INK, MID, '#333', '#999'][n % 4]}' stroke-width='1.3'"
                         f" style='--len:{length:.0f};animation-delay:{0.3 + i * 0.25 + n * 0.1:.2f}s'/>")
            for (px, py), r in zip(pts, ratio):
                if r < low_fraction:
                    parts.append(f"<circle class='dot' cx='{px:.1f}' cy='{py:.1f}' r='3.2' fill='#fff' stroke='{ACCENT}' stroke-width='1.5' style='animation-delay:{1.8 + i * 0.25:.2f}s'/>")
        parts.append(f"<text x='{x0 + pw / 2}' y='{ph + 18}' text-anchor='middle' font-size='10.5' font-weight='700'>{_e(b)}</text>")
    return f"<svg width='100%' viewBox='0 0 {W} {ph + 24}'>{''.join(parts)}</svg>"


def review_hist(batches, median: float) -> str:
    edges = [0, 1, 3, 10, 30, 60, 180, 600, 1e9]
    labels = ["<1", "1–3", "3–10", "10–30", "30–60", "1–3 h", "3–10 h", ">10 h"]
    t = batches.time_to_review_in_minutes
    counts = [int(((t >= edges[k]) & (t < edges[k + 1])).sum()) for k in range(len(labels))]
    W, H, B = 520, 200, 34
    bw = (W - 20) / len(labels)
    mx = max(counts)
    parts = []
    for k, (c, lab) in enumerate(zip(counts, labels)):
        h = (H - B - 22) * c / mx
        x = 10 + k * bw
        fill = ACCENT if edges[k] >= 180 else (MID if edges[k] >= 30 else LIGHT)
        parts.append(f"<rect class='grow-y' x='{x + 4:.1f}' y='{H - B - h:.1f}' width='{bw - 8:.1f}' height='{h:.1f}' fill='{fill}' rx='2' style='animation-delay:{0.15 * k:.2f}s'/>")
        parts.append(f"<text x='{x + bw / 2:.1f}' y='{H - B - h - 4:.1f}' text-anchor='middle' font-size='10' class='dot' style='animation-delay:{0.15 * k + .6:.2f}s'>{c}</text>")
        parts.append(f"<text x='{x + bw / 2:.1f}' y='{H - B + 14}' text-anchor='middle' font-size='10'>{lab}</text>")
    parts.append(f"<text x='{W / 2}' y='{H - 4}' text-anchor='middle' font-size='10' fill='#444'>minutes to review · median {median} min · {'black' if ACCENT == INK else 'clay'} = over 3 hours</text>")
    return f"<svg width='100%' viewBox='0 0 {W} {H}'>{''.join(parts)}</svg>"


def overview(reviews: dict, triage: dict, agree: dict, bench: dict, peaks, batches, rules: dict) -> str:
    q = triage["queue"]
    n_esc = sum(x["status"] == "ESCALATE" for x in q)
    mx = max(x["flags_total"] for x in q) or 1
    tiles = ("<div class='row'>"
             + _tile(_count(len(q)), "batches waiting for review", 0)
             + _tile(_count(n_esc), "to escalate to the supervisor", .1)
             + _tile(_count(sum(x["flags_total"] for x in q)), "peaks flagged by the rules", .2)
             + _tile(_count(triage["total_estimated_minutes"] / 60, 1, " h"), "expected review time for the queue", .3)
             + _tile(_count(bench["review_minutes_median"], 1, " min"), f"median review today (90th pct {bench['review_minutes_p90']:.0f} min)", .4)
             + "</div>")
    rows = []
    for k, x in enumerate(q):
        r = reviews[x["batch"]]
        cv = ", ".join(f"{a} {b}%" for a, b in r["internal_standard_cv_percent"].items())
        rows.append(
            f"<tr class='r' style='animation-delay:{.5 + .12 * k:.2f}s'><td><b style='font-size:15px'>{x['position']}</b></td>"
            f"<td><b>{_e(x['batch'])}</b><br><span class='muted'>{_e(x['instrument'])} · {r['injections']} injections</span></td>"
            f"<td>{badge(x['status'])}</td>"
            f"<td style='min-width:200px'><div class='bar'><i style='width:{100 * x['flags_total'] / mx:.1f}%;background:{LIGHT};animation-delay:{.7 + .12 * k:.2f}s'></i>"
            f"<i style='width:{100 * x['flags_high'] / mx:.1f}%;background:{ACCENT};animation-delay:{.9 + .12 * k:.2f}s'></i></div>"
            f"<span class='muted'>{x['flags_high']} high · {x['flags_total']} total</span></td>"
            f"<td class='muted'>{_e(cv)}</td><td>{_e(x['main_reason'])}</td><td><b>{x['estimated_review_minutes']:.0f}</b> min</td></tr>")
    table = ("<div class='panel scan' style='animation-delay:.4s'><h3>Review queue, computed in code</h3><table><tr><th>#</th><th>Batch</th><th>Status</th>"
             "<th>Flags (" + ('black' if ACCENT == INK else 'clay') + " = high)</th><th>IS CV</th><th>Main reason</th><th>Expected</th></tr>" + "".join(rows) + "</table></div>")
    charts = ("<div class='row'>"
              f"<div class='panel' style='flex:1.15;min-width:360px;animation-delay:.6s'><h3>Retention time vs expected</h3>{rt_strip(peaks, rules['rt'])}"
              f"<div class='muted'>Grey band: ±{rules['rt']} min tolerance. {'Black' if ACCENT == INK else 'Clay'} dots: outside it (axis clipped at ±0.6 min).</div></div>"
              f"<div class='panel' style='flex:.6;min-width:240px;display:flex;flex-direction:column;align-items:center;animation-delay:.7s'>"
              f"<h3 style='align-self:flex-start'>Rules vs reviewers</h3>{_ring(agree['recall_percent'], 'of edited peaks flagged')}"
              f"<div class='muted' style='text-align:center'>Reviewers re-integrated {agree['peaks_edited_by_reviewers']} peaks by hand; "
              f"the rules had flagged {agree['edited_and_flagged']} of them first.<br>{agree['flagged_in_batches_without_edits']} flags fell in "
              "batches nobody edited: the noise to tune.</div></div></div>"
              f"<div class='panel' style='animation-delay:.8s'><h3>Internal standard stability (area / batch median)</h3>{is_lines(peaks, rules['is_low'])}"
              f"<div class='muted'>Dashed line: {int(rules['is_low'] * 100)}% of the median. Open circles: injections below it.</div></div>"
              f"<div class='panel' style='animation-delay:.9s'><h3>Today's workload: {bench['certified_batches']:,} certified batches</h3>{review_hist(batches, bench['review_minutes_median'])}"
              f"<div class='muted'>{bench['share_batches_with_peak_edits_percent']}% of batches needed peaks edited by hand; their median review is "
              f"{bench['review_minutes_median_with_edits']} min vs {bench['review_minutes_median_without_edits']} min without.</div></div>")
    head = ("<h2>Batch pre-review dashboard</h2><div class='sub'>LC-MS/MS · de-identified export · every number computed in code "
            "before any AI · the reviewer certifies every batch</div>")
    return _wrap(head + tiles + table + charts)


def tool_trace(events) -> list[dict]:
    """The agent's steps from ADK events: each tool call, its arguments, a one-line result and the raw result."""
    steps, pending = [], {}
    for ev in events or []:
        content = getattr(ev, "content", None)
        for part in (getattr(content, "parts", None) or []):
            fc = getattr(part, "function_call", None)
            fr = getattr(part, "function_response", None)
            if fc:
                steps.append({"tool": fc.name, "args": dict(fc.args or {}), "result": "", "raw": {}})
                pending[fc.name] = steps[-1]
            elif fr and fr.name in pending:
                pending[fr.name]["raw"] = dict(fr.response or {})
                pending[fr.name]["result"] = _summary(fr.name, pending[fr.name]["raw"])
    return steps


def _summary(name: str, r: dict) -> str:
    try:
        if r.get("status") == "error":
            return "error: " + str(r.get("message", ""))[:120]
        if name == "review_batch":
            return f"{r.get('status')} · {r.get('flags_total')} flags ({r.get('flags_high')} high) · {r.get('instrument')}"
        if name == "get_flagged_peaks":
            top = (r.get("peaks") or [{}])[0]
            return f"{r.get('total_flags')} flags · first: {top.get('peak', '')} — {top.get('problem', '')}"
        if name == "internal_standard_trend":
            return " · ".join(f"{k}: {v['pattern']} ({v['drift_percent']:+}%)" for k, v in (r.get("internal_standards") or {}).items())
        if name == "inspect_injection":
            fl = sum(len(p["flags"]) for p in r.get("peaks", []))
            return f"injection {r.get('injection')} ({r.get('sample_type')}): {len(r.get('peaks', []))} peaks, {fl} flags"
        if name == "instrument_history":
            a = r.get("all_instruments", {})
            return (f"{r.get('past_batches')} past batches · median review {r.get('review_minutes_median')} min "
                    f"(all {a.get('review_minutes_median')}) · edits in {r.get('share_batches_with_peak_edits_percent')}%")
        if name == "triage_all_batches":
            return " → ".join(x["batch"] for x in r.get("queue", []))
        if name == "list_batches":
            return ", ".join(r.get("batches", {}))
        if name == "review_time_benchmarks":
            return f"median {r.get('review_minutes_median')} min · p90 {r.get('review_minutes_p90')} min"
    except Exception:
        pass
    return json.dumps(r, default=str)[:120]


def _steps_html(steps: list[dict], delay0: float = 0) -> str:
    out = []
    for k, s in enumerate(steps):
        args = ", ".join(f"{a}={json.dumps(v, default=str)}" for a, v in s["args"].items())
        out.append(f"<div class='step' style='animation-delay:{delay0 + .25 * k:.2f}s'><div class='n'>{k + 1}</div>"
                   f"<div><code>{_e(s['tool'])}({_e(args)})</code><div class='muted'>{_e(s['result'])}</div></div></div>")
    return "".join(out)


def briefing_cards(briefs: dict, reviews: dict) -> str:
    cards = []
    order = sorted(briefs, key=lambda b: (RANK[reviews[b]["status"]], -reviews[b]["flags_high"], b))
    for k, b in enumerate(order):
        br, r = briefs[b], reviews[b]
        checks = "".join(f"<div class='check' style='animation-delay:{.3 + .1 * j:.1f}s'>{'✔' if ok else '✘'} {_e(m)}</div>"
                         for j, (ok, m) in enumerate(br["checks"]))
        body = (f"<div class='typed' data-type>{_e(br['text'])}</div>" if br["ok"] else
                "<i>Briefing blocked by the guardian: the reviewer sees the computed table only.</i>")
        edge = ACCENT if r["status"] == "ESCALATE" else (MID if r["status"] == "NEEDS ATTENTION" else LIGHT)
        cards.append(
            f"<div class='card' style='border-left:7px solid {edge};animation-delay:{.15 * k:.2f}s'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center'><b style='font-size:16px'>{k + 1}. {_e(b)}</b>{badge(r['status'])}</div>"
            f"<div class='row' style='margin-top:8px'><div style='flex:1.5;min-width:320px'>{body}</div>"
            f"<div style='flex:1;min-width:260px;border-left:1px solid #DDD;padding-left:12px'>"
            f"<div class='muted' style='font-weight:700;margin-bottom:4px'>HOW THE AGENT INVESTIGATED</div>{_steps_html(br['steps'], .2)}"
            f"<div class='muted' style='font-weight:700;margin:8px 0 2px'>GUARDIAN (code)</div>{checks}</div></div>"
            f"<div class='muted' style='border-top:1px solid #DDD;margin-top:8px;padding-top:6px'><b>Human checkpoint:</b> "
            f"the reviewer opens the flagged peaks and certifies. ☐ Certified by ____________</div></div>")
    return _wrap("<h2>Reviewer queue, written by the agent</h2><div class='sub'>Most urgent first. Every briefing "
                 "was checked by the guardian before it reached this page.</div>" + "".join(cards))


def answer_card(question: str, text: str, steps: list[dict], checks: list | None = None) -> str:
    chk = "" if not checks else "".join(f"<div class='check'>{'✔' if ok else '✘'} {_e(m)}</div>" for ok, m in checks)
    return _wrap(f"<div class='card'><div class='muted' style='font-weight:700'>QUESTION</div><div style='font-size:14px;margin-bottom:8px'>{_e(question)}</div>"
                 f"<div class='row'><div style='flex:1;min-width:260px'>{_steps_html(steps)}</div>"
                 f"<div style='flex:1.4;min-width:320px;border-left:1px solid #DDD;padding-left:12px'><div class='typed' data-type>{_e(text)}</div>{chk}</div></div></div>")


def progress(done: int, total: int, label: str) -> str:
    pct = 100 * done / max(total, 1)
    return (f"{CSS}<div class='brd'><div class='muted'>{_e(label)} · {done}/{total}</div>"
            f"<div class='bar' style='max-width:520px'><i style='width:{pct:.0f}%;background:{INK};animation:none'></i></div></div>")
