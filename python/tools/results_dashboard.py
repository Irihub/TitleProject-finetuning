#!/usr/bin/env python3
"""Static dashboard of the definitive results (added 2026-12-15): tables and charts, one page per task.

It reads what report.py writes (holdout.csv, pairwise.csv, per_network.csv, conclusions.csv) plus the runs'
trace.csv (convergence, step size) and batch_timing.csv / log.txt (failed runs). Same look as
optuna_dashboard.py: HTML + inline SVG, hover tooltips, light/dark mode, sortable tables, no server.

Index:
  * tiles: runs, failed runs, networks, repetitions
  * summary matrix: gain over M0 (% of |M0|) of every method in every task x stage, with the tests passed
  * conclusions per block (Friedman, best method, verdict) and run health (failed runs, step-size divergence
    and collapse)
Per task, per block (full precision, ODIN, SpiNNaker2):
  * forest plot: mean gain over M0 per method with its 95 % CI and one dot per network (filled = differs
    from M0 after Holm)
  * treatment table and pairwise tests (sortable)
  * per-network heatmap: is a gain general or driven by a few networks?
  * convergence: median best-checkpoint validation gain along the budget (band = IQR over runs), and the
    current centre (dashed), which shows why the best-validation checkpoint is kept

Usage (from finetuning/):
  python3 python/report.py --results results                       # writes results/report/
  python3 python/tools/results_dashboard.py --results results      # -> results/dashboard/index.html
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from optuna_dashboard import CSS, JS, TABLE_JS, fmtv  # noqa: E402  (same template)

FT_ROOT = HERE.parent.parent
TASKS = ("car", "disc_mc", "acrobot")
TASK_LABEL = {"car": "Racing Car", "disc_mc": "Mountain Car", "acrobot": "Acrobot"}
BLOCKS = ("A", "odin", "spinnaker2")
BLOCK_LABEL = {"A": "Full precision", "odin": "ODIN (3-bit)", "spinnaker2": "SpiNNaker2 (4-bit)"}
BITS_BLOCK = {"3": "odin", "4": "spinnaker2"}
GRID_POINTS = 101

EXTRA_CSS = """
.viz-root{--series-3:#00b894}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{--series-3:#00a888}}
:root[data-theme="dark"] .viz-root{--series-3:#00a888}
.pill{display:inline-block;font-size:10.5px;line-height:15px;padding:0 5px;border-radius:8px;border:1px solid var(--axis);
 margin-left:4px;color:var(--text-primary);background:var(--surface-1);font-style:normal}
td.cell{text-align:center;min-width:92px;border-left:2px solid var(--surface-1)}
th.grp{text-align:center;border-bottom:none} tr.sec td{font-style:italic;color:var(--text-secondary)}
tr.stage td{font-weight:600;color:var(--text-secondary);text-align:left;background:var(--page)}
.nav a{margin-right:16px} td.cell a{color:var(--text-primary);text-decoration:none} .two{display:grid;grid-template-columns:1fr;gap:0}
"""


def page(title, body, data, js):
    blob = json.dumps(data).replace("</", "<\\/")
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            f"<title>{html.escape(title)}</title><style>{CSS}{EXTRA_CSS}</style></head><body><div class='viz-root'>{body}"
            f"<div id='tip' role='tooltip'></div></div>"
            f"<script type='application/json' id='data'>{blob}</script>"
            f"<script>{JS}{js}{TABLE_JS}</script></body></html>")


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def rows_of(path: Path):
    return list(csv.DictReader(open(path, newline="", encoding="utf-8"))) if path.exists() else []


def canon(label: str) -> str:
    """Row key of the summary matrix: the same method on both chips gets one row."""
    return label.replace(" (every 2nd level)", "")


def is_m0(label: str) -> bool:
    return label.startswith("M0")


# ----------------------------------------------------------------------------- traces
def series_of(rel: list[str]):
    """(task, block, series name) of a run folder under the results root, or None."""
    method, task, _net, run = rel[0], rel[1], rel[2], rel[3]
    if method == "m1":
        return task, "A", "M1 " + run.split("_rep")[0]
    if method == "m2":
        m = re.match(r"(.+)_(\d)b_rep\d+$", run)
        return (task, BITS_BLOCK.get(m.group(2)), "M2 " + m.group(1)) if m else None
    if method == "m4" and run.startswith("catcmahw"):
        m = re.match(r"catcmahw(\d)b_", run)
        return (task, BITS_BLOCK.get(m.group(1)), "M4-HW CatCMA") if m else None
    return None


def read_trace(path: Path):
    """Checkpoints (episodes, val gain % of |M0|) and the step-size health of one run."""
    pts, sig, m0 = [], [], None
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            s = r.get("sigma")
            if s not in (None, ""):
                try:
                    sig.append(float(s))
                except ValueError:
                    pass
            vm = num(r.get("val_m0"))
            if vm is not None:
                m0 = vm
            vc, ep = num(r.get("val_center")), num(r.get("tune_episodes"))
            if vc is not None and ep is not None and m0 not in (None, 0.0):
                pts.append((ep, (vc - m0) / abs(m0) * 100.0))
    health = None
    if sig and sig[0] > 0:
        s0 = sig[0]
        health = {"diverged": (not all(math.isfinite(s) for s in sig)) or max(sig) / s0 > 100,
                  "collapsed": all(math.isfinite(s) for s in sig) and min(sig) / s0 < 1e-6}
    return pts, health


def quantile(v, q):
    v = sorted(v)
    if not v:
        return None
    i = (len(v) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def convergence(root: Path):
    """Per (task, block): series with the median / IQR of the best-so-far validation gain and the
    median gain of the current centre, on a common grid of tuning episodes. Also step-size health."""
    runs = defaultdict(list)
    health = defaultdict(lambda: {"runs": 0, "diverged": 0, "collapsed": 0})
    for t in sorted(root.glob("m[124]/*/net*/*/trace.csv")):
        rel = t.relative_to(root).parts
        key = series_of(list(rel))
        if not key or key[1] is None:
            continue
        pts, h = read_trace(t)
        if pts:
            runs[key].append(pts)
        if h:
            hh = health[key]
            hh["runs"] += 1
            hh["diverged"] += h["diverged"]
            hh["collapsed"] += h["collapsed"]
    out = defaultdict(list)
    for (task, block, name), rs in sorted(runs.items()):
        top = max(p[-1][0] for p in rs)
        grid = [top * i / (GRID_POINTS - 1) for i in range(GRID_POINTS)]
        best_cols, cur_cols = [[] for _ in grid], [[] for _ in grid]
        for pts in rs:
            j, best, cur = 0, -math.inf, None
            for gi, x in enumerate(grid):
                while j < len(pts) and pts[j][0] <= x:
                    cur = pts[j][1]
                    best = max(best, cur)
                    j += 1
                if cur is not None:
                    best_cols[gi].append(best)
                    cur_cols[gi].append(cur)
        r3 = lambda v: None if v is None else round(v, 3)  # noqa: E731
        out[(task, block)].append({"name": name, "n": len(rs), "x": [round(g) for g in grid],
                                   "med": [r3(quantile(c, 0.5)) for c in best_cols],
                                   "q1": [r3(quantile(c, 0.25)) for c in best_cols],
                                   "q3": [r3(quantile(c, 0.75)) for c in best_cols],
                                   "cur": [r3(quantile(c, 0.5)) for c in cur_cols]})
    return out, health


def failed_runs(root: Path):
    last = {}
    for r in rows_of(root / "batch_timing.csv"):
        last[r["run_dir"]] = r
    out = []
    for d, r in sorted(last.items()):
        if r.get("rc") not in ("0", 0):
            reason = ""
            log = root / d / "log.txt"
            if log.exists():
                lines = [x.strip() for x in log.read_text(errors="replace").splitlines() if x.strip()]
                reason = lines[-1] if lines else ""
            out.append({"run": d, "rc": r.get("rc"), "wall": num(r.get("wall_s")), "reason": reason[:160]})
    return out


# ----------------------------------------------------------------------------- data per block
def build(rep: Path):
    hold = rows_of(rep / "holdout.csv")
    pair = rows_of(rep / "pairwise.csv")
    pnet = rows_of(rep / "per_network.csv")
    conc = {(r["task"], r["block"]): r for r in rows_of(rep / "conclusions.csv")}
    vs = {}
    for p in pair:
        vs[(p["task"], p["block"], p["a"], p["b"])] = p
    blocks = {}
    for task in TASKS:
        for block in BLOCKS:
            H = [r for r in hold if r["task"] == task and r["block"] == block]
            if not H:
                continue
            m0row = next((r for r in H if is_m0(r["label"])), None)
            m0 = num(m0row["mean"]) if m0row else None
            m0lab = m0row["label"] if m0row else None
            uni = next((r for r in H if r["label"] == "Best uniform level"), None)
            rows = []
            for r in H:
                lab = r["label"]
                diff = num(r["diff"])
                t0 = vs.get((task, block, lab, m0lab)) if m0lab else None
                tu = vs.get((task, block, lab, "Best uniform level")) if uni and lab != uni["label"] else None
                nets = [(int(x["net"]), num(x["mean"]) - num(x["m0"]),
                         (num(x["mean"]) - num(x["m0"])) / abs(num(x["m0"])) * 100 if num(x["m0"]) else None,
                         int(x["n_reps"]), num(x["sd_reps"]))
                        for x in pnet if x["task"] == task and x["block"] == block and x["label"] == lab
                        and num(x["mean"]) is not None and num(x["m0"]) is not None]
                rows.append({"label": lab, "role": r["role"], "family": r["family"], "isM0": is_m0(lab),
                             "mean": num(r["mean"]), "diff": diff, "lo": num(r["ci_lo"]), "hi": num(r["ci_hi"]),
                             "pct": diff / abs(m0) * 100 if diff is not None and m0 else None,
                             "sd_b": num(r["sd_between"]), "sd_w": num(r["sd_within"]),
                             "reps": r["reps_min"] if r["reps_min"] == r["reps_max"] else f"{r['reps_min']}–{r['reps_max']}",
                             "rank": num(r["mean_rank"]), "cost": num(r["cost"]), "rmin": int(r["reps_min"]), "rmax": int(r["reps_max"]),
                             "pM0": num(t0["p_holm"]) if t0 else None, "sigM0": (t0["sig"] == "True") if t0 else None,
                             "pU": num(tu["p_holm"]) if tu else None, "sigU": (tu["sig"] == "True") if tu else None,
                             "nets": [[n, d, p] for n, d, p, _, _ in sorted(nets)],
                             "netinfo": {str(n): [k, s] for n, _, _, k, s in nets}})
            c = conc.get((task, block), {})
            blocks[(task, block)] = {
                "key": block, "title": BLOCK_LABEL[block], "m0": m0, "rows": rows,
                "uni": num(uni["diff"]) if uni else None,
                "pairs": [p for p in pair if p["task"] == task and p["block"] == block],
                "friedman_p": num(c.get("friedman_p")), "m": c.get("m"), "best": c.get("best"),
                "part1": c.get("part1"), "part2": c.get("part2"), "recommended": c.get("recommended"),
                "verdict": c.get("verdict")}
    return blocks


# ----------------------------------------------------------------------------- pages
TASK_JS = r"""
const S1=()=>css('--series-1'),SER=[()=>css('--series-1'),()=>css('--series-2'),()=>css('--series-3')];
function forest(host,B){
  const R=B.rows.filter(r=>r.role!=='secondary'&&!r.isM0&&r.diff!==null);if(!R.length){host.textContent='No methods.';return;}
  let lo=0,hi=0;R.forEach(r=>{[r.lo,r.hi,r.diff].concat(r.nets.map(n=>n[1])).forEach(v=>{if(v!==null){lo=Math.min(lo,v);hi=Math.max(hi,v);}});});
  const pad=(hi-lo)*0.04||1;lo-=pad;hi+=pad;
  const row=32,W=Math.max(640,host.clientWidth),H=R.length*row+52,f=frame(host,W,H,{l:220,r:24,t:18,b:40});const xs=linScale(lo,hi,f.x0,f.x1);
  niceTicks(lo,hi,7).forEach(t=>{const x=xs(t);el('line',{x1:x,x2:x,y1:f.y1,y2:f.y0,stroke:css('--grid')},f.svg);txt(f.svg,x,f.y0+15,fmt(t),{'text-anchor':'middle',class:'tick'});});
  const x0=xs(0);el('line',{x1:x0,x2:x0,y1:f.y1-6,y2:f.y0,stroke:css('--axis'),'stroke-width':1.2,'stroke-dasharray':'4 3'},f.svg);txt(f.svg,x0+4,f.y1-6,'M0',{});
  if(B.uni!==null){const xu=xs(B.uni);el('line',{x1:xu,x2:xu,y1:f.y1-6,y2:f.y0,stroke:css('--text-secondary'),'stroke-width':1,'stroke-dasharray':'1 3'},f.svg);txt(f.svg,xu+4,f.y1-6,'best uniform',{});}
  txt(f.svg,(f.x0+f.x1)/2,H-4,'hold-out return − M0 (mean over networks; bar = 95 % CI, dots = networks)',{'text-anchor':'middle'});
  R.forEach((r,i)=>{const y=f.y1+8+i*row+row/2,base=r.role==='baseline',c=base?css('--text-secondary'):S1();
    txt(f.svg,f.x0-12,y+4,r.label,{'text-anchor':'end'});const g=el('g',{},f.svg);
    el('rect',{x:f.x0,y:y-row/2,width:f.x1-f.x0,height:row,fill:'transparent'},g);
    r.nets.forEach((n,k)=>{const dot=el('circle',{cx:xs(n[1]),cy:y+((k*7)%13-6)*0.9,r:3,fill:c,'fill-opacity':0.35},f.svg);
      hover(dot,[`network ${n[0]}: ${fmt(n[1])} vs M0`,n[2]!==null?`${fmt(n[2],1)} % of that network's |M0|`:'',r.label]);});
    if(r.lo!==null&&r.hi!==null)el('line',{x1:xs(r.lo),x2:xs(r.hi),y1:y,y2:y,stroke:c,'stroke-width':2.5,'stroke-linecap':'round'},g);
    const sig=r.sigM0===true;el('circle',{cx:xs(r.diff),cy:y,r:5.5,fill:sig?c:css('--surface-1'),stroke:sig?css('--surface-1'):c,'stroke-width':2},g);
    hover(g,[r.label,`${fmt(r.diff)} vs M0 (${fmt(r.pct,1)} % of |M0|)`,`95 % CI [${fmt(r.lo)}, ${fmt(r.hi)}]`,
      `vs M0: Holm p ${r.pM0===null?'–':fmt(r.pM0,4)}${sig?' (differs)':''}`].concat(r.pU!==null?[`vs best uniform: Holm p ${fmt(r.pU,4)}${r.sigU?' (differs)':''}`]:[]).concat([`${r.reps} reps/network`]));});}
function heat(host,B){
  const R=B.rows.filter(r=>r.role!=='secondary'&&!r.isM0&&r.nets.length);if(!R.length){host.textContent='No per-network values.';return;}
  const nets=[...new Set(R.flatMap(r=>r.nets.map(n=>n[0])))].sort((a,b)=>a-b);let m=0;R.forEach(r=>r.nets.forEach(n=>m=Math.max(m,Math.abs(n[1]))));m=m||1;
  const cw=Math.max(30,Math.min(56,(Math.max(640,host.clientWidth)-240)/nets.length)),ch=22,W=220+cw*nets.length+20,H=34+ch*R.length+46;
  const f=frame(host,W,H,{l:220,r:20,t:34,b:46});const pos=css('--div-pos'),neg=css('--div-neg'),mid=css('--div-mid');
  function hx(c){c=c.replace('#','');return [0,2,4].map(i=>parseInt(c.substr(i,2),16));}
  function mix(a,b,t){const A=hx(a),Bc=hx(b);return `rgb(${A.map((v,i)=>Math.round(v+(Bc[i]-v)*t)).join(',')})`;}
  const col=v=>v>=0?mix(mid,pos,Math.min(1,v/m)):mix(mid,neg,Math.min(1,-v/m));
  nets.forEach((n,j)=>txt(f.svg,f.x0+cw*j+cw/2,f.y1-8,String(n),{'text-anchor':'middle',class:'tick'}));txt(f.svg,f.x0,f.y1-22,'network',{});
  R.forEach((r,i)=>{const y=f.y1+i*ch;txt(f.svg,f.x0-10,y+15,r.label,{'text-anchor':'end'});
    r.nets.forEach(n=>{const j=nets.indexOf(n[0]);const rc=el('rect',{x:f.x0+cw*j+1,y:y+1,width:cw-2,height:ch-2,rx:3,fill:col(n[1])},f.svg);
      const info=r.netinfo[String(n[0])]||[];hover(rc,[`${fmt(n[1])} vs M0`,`network ${n[0]} · ${r.label}`,n[2]!==null?`${fmt(n[2],1)} % of the network's |M0|`:'',`${info[0]} reps, SD ${fmt(info[1])}`]);});});
  const ly=f.y1+R.length*ch+14,lw=180;const defs=el('defs',{},f.svg);const id='lg'+Math.random().toString(36).slice(2);const gr=el('linearGradient',{id:id},defs);
  [[0,neg],[0.5,mid],[1,pos]].forEach(s=>el('stop',{offset:s[0],'stop-color':s[1]},gr));el('rect',{x:f.x0,y:ly,width:lw,height:10,rx:2,fill:`url(#${id})`},f.svg);
  txt(f.svg,f.x0,ly+24,fmt(-m),{class:'tick'});txt(f.svg,f.x0+lw/2,ly+24,'0',{'text-anchor':'middle',class:'tick'});txt(f.svg,f.x0+lw,ly+24,'+'+fmt(m),{'text-anchor':'end',class:'tick'});
  txt(f.svg,f.x0+lw+12,ly+9,'mean (method − M0) per network, hold-out return',{});}
function conv(host,S){
  if(!S||!S.length){host.textContent='No trace data for this block (M3, RTN and M4-grid have no generations).';return;}
  let lo=0,hi=0,xmax=0;S.forEach(s=>{s.q1.concat(s.q3,s.cur).forEach(v=>{if(v!==null){lo=Math.min(lo,v);hi=Math.max(hi,v);}});xmax=Math.max(xmax,s.x[s.x.length-1]);});
  const pad=(hi-lo)*0.06||1;lo-=pad;hi+=pad;const W=Math.max(640,host.clientWidth),H=300,f=frame(host,W,H,{l:58,r:150,t:16,b:38});
  const ys=linScale(lo,hi,f.y0,f.y1),xs=linScale(0,xmax,f.x0,f.x1);yAxis(f,ys,niceTicks(lo,hi,5),'validation gain over M0 (% of |M0|)');zeroLine(f,ys,lo,hi);
  niceTicks(0,xmax/1000,6).forEach(t=>txt(f.svg,xs(t*1000),f.y0+16,fmt(t),{'text-anchor':'middle',class:'tick'}));txt(f.svg,(f.x0+f.x1)/2,H-4,'tuning episodes (thousands)',{'text-anchor':'middle'});
  const path=(xsA,ysA)=>{let d='',on=false;xsA.forEach((x,i)=>{const v=ysA[i];if(v===null){on=false;return;}d+=(on?' L':' M')+xs(x).toFixed(1)+' '+ys(v).toFixed(1);on=true;});return d;};
  const ends=[];S.forEach((s,k)=>{const c=SER[k%3]();let d='',first=true;s.x.forEach((x,i)=>{if(s.q3[i]===null)return;d+=(first?'M':' L')+xs(x).toFixed(1)+' '+ys(s.q3[i]).toFixed(1);first=false;});
    for(let i=s.x.length-1;i>=0;i--){if(s.q1[i]===null)continue;d+=' L'+xs(s.x[i]).toFixed(1)+' '+ys(s.q1[i]).toFixed(1);}
    if(d)el('path',{d:d+' Z',fill:c,'fill-opacity':0.07,stroke:'none'},f.svg);
    el('path',{d:path(s.x,s.cur),fill:'none',stroke:c,'stroke-width':1.5,'stroke-dasharray':'5 4','stroke-opacity':0.85},f.svg);
    el('path',{d:path(s.x,s.med),fill:'none',stroke:c,'stroke-width':2,'stroke-linejoin':'round'},f.svg);
    const li=s.med.length-1;if(s.med[li]!==null)ends.push({y:ys(s.med[li]),name:s.name,c:c});});
  ends.sort((a,b)=>a.y-b.y);for(let i=1;i<ends.length;i++)ends[i].y=Math.max(ends[i].y,ends[i-1].y+14);
  ends.forEach(e=>txt(f.svg,f.x1+8,e.y+4,e.name,{}));
  const cross=el('line',{x1:0,x2:0,y1:f.y1,y2:f.y0,stroke:css('--axis'),'stroke-width':1,visibility:'hidden'},f.svg);
  const ov=el('rect',{x:f.x0,y:f.y1,width:f.x1-f.x0,height:f.y0-f.y1,fill:'transparent'},f.svg);
  ov.addEventListener('pointermove',ev=>{const r=f.svg.getBoundingClientRect(),px=(ev.clientX-r.left)*(W/r.width);const xv=(px-f.x0)/(f.x1-f.x0)*xmax;
    const i=Math.max(0,Math.min(S[0].x.length-1,Math.round(xv/xmax*(S[0].x.length-1))));cross.setAttribute('x1',xs(S[0].x[i]));cross.setAttribute('x2',xs(S[0].x[i]));cross.setAttribute('visibility','visible');
    showTip(ev,[`${fmt(S[0].x[i]/1000,1)}k episodes`].concat(S.map(s=>`${s.name}: best ${fmt(s.med[i],2)} % (IQR ${fmt(s.q1[i],2)} – ${fmt(s.q3[i],2)}), current ${fmt(s.cur[i],2)} %`)));});
  ov.addEventListener('pointerleave',()=>{cross.setAttribute('visibility','hidden');hideTip();});}
D.blocks.forEach(B=>{forest(document.getElementById('forest-'+B.key),B);heat(document.getElementById('heat-'+B.key),B);conv(document.getElementById('conv-'+B.key),B.conv);});
"""

INDEX_JS = r"""
(function(){function hx(c){c=c.replace('#','');return [0,2,4].map(i=>parseInt(c.substr(i,2),16));}
  function mix(a,b,t){const A=hx(a),Bc=hx(b);return `rgb(${A.map((v,i)=>Math.round(v+(Bc[i]-v)*t)).join(',')})`;}
  const pos=css('--div-pos'),neg=css('--div-neg'),mid=css('--div-mid');
  document.querySelectorAll('td.cell[data-v]').forEach(td=>{const v=parseFloat(td.dataset.v),m=parseFloat(td.dataset.m)||1;
    td.style.background=v>=0?mix(mid,pos,Math.min(0.55,0.55*v/m)):mix(mid,neg,Math.min(0.55,-0.55*v/m));
    hover(td,JSON.parse(td.dataset.tip));});})();
"""


def treatment_table(B):
    z = lambda v: 0.0 if v is not None and abs(v) < 1e-9 else v  # noqa: E731  (float noise)
    trs = []
    for r in B["rows"]:
        sec = r["role"] == "secondary"
        pm0 = "–" if r["pM0"] is None else f"{r['pM0']:.4f}" + ("<span class='pill'>differs</span>" if r["sigM0"] else "")
        pu = "–" if r["pU"] is None else f"{r['pU']:.4f}" + ("<span class='pill'>differs</span>" if r["sigU"] else "")
        ci = "–" if r["lo"] is None else f"[{fmtv(r['lo'])}, {fmtv(r['hi'])}]"
        cost = "–" if r["cost"] is None else f"{r['cost'] / 1000:.1f}k"
        pct = "–" if r["pct"] is None else f"{r['pct']:+.1f} %"
        trs.append(f"<tr class='{'sec' if sec else ''}'><td class='l'>{html.escape(r['label'])}</td>"
                   f"<td data-v='{r['mean']}'>{fmtv(r['mean'])}</td><td data-v='{r['diff'] if r['diff'] is not None else ''}'>{fmtv(r['diff'])}</td>"
                   f"<td data-v='{r['pct'] if r['pct'] is not None else ''}'>{pct}</td>"
                   f"<td>{ci}</td><td data-v='{r['pM0'] if r['pM0'] is not None else ''}'>{pm0}</td>"
                   f"<td data-v='{r['pU'] if r['pU'] is not None else ''}'>{pu}</td><td>{html.escape(str(r['reps']))}</td>"
                   f"<td>{fmtv(z(r['sd_b']))}</td><td>{fmtv(z(r['sd_w']))}</td><td>{fmtv(r['rank'])}</td>"
                   f"<td data-v='{r['cost'] if r['cost'] is not None else ''}'>{cost}</td></tr>")
    return ("<table class='sortable'><thead><tr><th class='l'>treatment</th><th>mean</th><th>Δ vs M0</th><th>Δ % of |M0|</th>"
            "<th>95 % CI of Δ</th><th>vs M0 (Holm p)</th><th>vs best uniform (Holm p)</th><th>reps/net</th>"
            "<th>SD between nets</th><th>SD within net</th><th>mean rank</th><th>episodes to converge</th></tr></thead>"
            f"<tbody>{''.join(trs)}</tbody></table>")


def pair_table(B):
    trs = []
    for p in B["pairs"]:
        sig = p["sig"] == "True"
        eq = p["equivalent"] == "True"
        verdict = "differs" if sig else ("equivalent" if eq else "inconclusive")
        trs.append(f"<tr><td class='l'>{html.escape(p['a'])}</td><td class='l'>{html.escape(p['b'])}</td>"
                   f"<td data-v='{p['diff']}'>{fmtv(num(p['diff']))}</td><td>[{fmtv(num(p['ci_lo']))}, {fmtv(num(p['ci_hi']))}]</td>"
                   f"<td data-v='{p['p']}'>{fmtv(num(p['p']), 4)}</td><td data-v='{p['p_holm']}'>{fmtv(num(p['p_holm']), 4)}</td>"
                   f"<td data-v='{p['tost_p']}'>{fmtv(num(p['tost_p']), 4)}</td><td class='l'>{verdict}</td></tr>")
    return ("<table class='sortable'><thead><tr><th class='l'>A</th><th class='l'>B</th><th>Δ (A − B)</th><th>95 % CI</th>"
            "<th>Wilcoxon p</th><th>Holm p</th><th>TOST p</th><th class='l'>result</th></tr></thead>"
            f"<tbody>{''.join(trs)}</tbody></table>")


def task_page(task, blocks, conv, nav):
    secs, data = [], []
    for block in BLOCKS:
        B = blocks.get((task, block))
        if not B:
            continue
        S = conv.get((task, block), [])
        fp = B["friedman_p"]
        head = (f"Friedman p = {fmtv(fp, 4)} · {B['m']} pairs (Holm) · best: {html.escape(B['best'] or '–')} · "
                f"recommended: {html.escape(B['recommended'] or '–')}")
        conv_table = ""
        if S:
            idx = [i for i in range(0, GRID_POINTS, 20)]
            hdr = "".join(f"<th>{S[0]['x'][i] / 1000:.0f}k</th>" for i in idx)
            body = "".join(f"<tr><td class='l'>{html.escape(s['name'])} ({s['n']} runs)</td>"
                           + "".join(f"<td>{fmtv(s['med'][i])}</td>" for i in idx) + "</tr>" for s in S)
            conv_table = (f"<details><summary>Table view (median best-checkpoint gain, % of |M0|)</summary>"
                          f"<table><thead><tr><th class='l'>series</th>{hdr}</tr></thead><tbody>{body}</tbody></table></details>")
        legend = "".join(f"<span><i class='line' style='background:var(--series-{k % 3 + 1})'></i>{html.escape(s['name'])} ({s['n']} runs)</span>"
                         for k, s in enumerate(S))
        secs.append(f"""<div class='card'><h2>{html.escape(B['title'])}</h2><div class='sub'>{head}</div>
<div class='sub'><b>Verdict:</b> {html.escape(B['verdict'] or '–')}</div>
<div class='legend'><span><i style='background:var(--series-1)'></i>method, differs from M0 (Holm)</span>
<span><i style='background:var(--surface-1);border:2px solid var(--series-1);box-sizing:border-box'></i>not significant</span>
<span><i style='background:var(--text-secondary)'></i>baseline</span><span><i style='background:var(--series-1);opacity:.35;width:6px;height:6px'></i>one network</span></div>
<div id='forest-{block}'></div>
<h2 style='margin-top:14px'>Treatments</h2><div class='sub'>Italic rows are secondary checkpoints (final instead of best-validation, etc.), not tested. Click a column to sort.</div>
{treatment_table(B)}
<details><summary>Pairwise tests ({len(B['pairs'])} pairs: Wilcoxon on per-network differences, Holm; TOST ±2.5 % of |M0| for equivalence)</summary>{pair_table(B)}</details>
<h2 style='margin-top:14px'>Per network</h2><div class='sub'>Blue = better than M0, red = worse. A general gain colours the whole row.</div>
<div id='heat-{block}' style='overflow-x:auto'></div>
<h2 style='margin-top:14px'>Convergence</h2><div class='sub'>Solid: median over runs of the best validation checkpoint so far (what the run returns); band: interquartile range;
dashed: median of the current centre. Validation episodes, gain as % of each run's |M0|.</div>
<div class='legend'>{legend}</div><div id='conv-{block}'></div>{conv_table}</div>""")
        data.append({**{k: B[k] for k in ("key", "title", "m0", "rows", "uni")}, "conv": S})
    body = (f"<div class='sub nav'>{nav}</div><h1>{TASK_LABEL[task]}</h1>"
            f"<div class='sub'>Hold-out: 500 episodes per run, never used by tuning or Optuna. Units: the task's return.</div>"
            + "".join(secs))
    return page(TASK_LABEL[task], body, {"blocks": data}, TASK_JS)


def index_page(root, blocks, health, fails, nav, n_runs):
    cols = [(t, b) for t in TASKS for b in BLOCKS if (t, b) in blocks]
    order, seen = [], set()
    for stage in ("A", "B"):
        for (t, b) in cols:
            if (b == "A") != (stage == "A"):
                continue
            for r in blocks[(t, b)]["rows"]:
                k = canon(r["label"])
                if r["role"] != "secondary" and not r["isM0"] and (stage, k) not in seen:
                    seen.add((stage, k))
                    order.append((stage, k))
    scale = {t: max([abs(r["pct"]) for (tt, b) in cols if tt == t for r in blocks[(tt, b)]["rows"]
                     if r["pct"] is not None and r["role"] != "secondary"] or [1]) for t in TASKS}
    head1 = "".join(f"<th class='grp' colspan='{sum(1 for c in cols if c[0] == t)}'>{TASK_LABEL[t]}</th>" for t in TASKS
                    if any(c[0] == t for c in cols))
    head2 = "".join(f"<th style='text-align:center'>{BLOCK_LABEL[b]}</th>" for _, b in cols)
    trs, cur = [], None
    for stage, k in order:
        if stage != cur:
            cur = stage
            trs.append(f"<tr class='stage'><td colspan='{len(cols) + 1}'>{'Full precision' if stage == 'A' else 'Hardware (ODIN, SpiNNaker2)'}</td></tr>")
        cells = []
        for t, b in cols:
            r = next((x for x in blocks[(t, b)]["rows"] if canon(x["label"]) == k and x["role"] != "secondary"), None)
            if (b == "A") != (stage == "A") or not r or r["pct"] is None:
                cells.append("<td class='cell'></td>")
                continue
            pills = ("<span class='pill'>&gt;M0</span>" if r["sigM0"] and r["diff"] > 0 else
                     "<span class='pill'>&lt;M0</span>" if r["sigM0"] else "")
            pills += ("<span class='pill'>&gt;U</span>" if r["sigU"] and r["diff"] > (blocks[(t, b)]["uni"] or 0) else "")
            tip = [r["label"], f"{BLOCK_LABEL[b]} · {TASK_LABEL[t]}", f"{fmtv(r['diff'])} vs M0 ({r['pct']:+.1f} % of |M0|)",
                   f"95 % CI [{fmtv(r['lo'])}, {fmtv(r['hi'])}]",
                   f"vs M0: Holm p {fmtv(r['pM0'], 4)}" if r["pM0"] is not None else "vs M0: –"]
            if r["pU"] is not None:
                tip.append(f"vs best uniform: Holm p {fmtv(r['pU'], 4)}")
            cells.append(f"<td class='cell' data-v='{r['pct']}' data-m='{scale[t]}' "
                         f"data-tip='{html.escape(json.dumps(tip))}'><a href='{t}.html'>{r['pct']:+.1f} %</a>{pills}</td>")
        trs.append(f"<tr><td class='l'>{html.escape(k)}</td>{''.join(cells)}</tr>")
    matrix = (f"<table><thead><tr><th></th>{head1}</tr><tr><th class='l'>method</th>{head2}</tr></thead>"
              f"<tbody>{''.join(trs)}</tbody></table>")
    ctr = "".join(
        f"<tr><td class='l'><a href='{t}.html'>{TASK_LABEL[t]}</a></td><td class='l'>{BLOCK_LABEL[b]}</td>"
        f"<td>{fmtv(blocks[(t, b)]['friedman_p'], 4)}</td><td>{blocks[(t, b)]['m']}</td>"
        f"<td class='l'>{html.escape(blocks[(t, b)]['best'] or '–')}</td>"
        f"<td class='l'>{'yes' if blocks[(t, b)]['part1'] == 'True' else 'no'}</td>"
        f"<td class='l'>{'yes' if blocks[(t, b)]['part2'] == 'True' else 'no'}</td>"
        f"<td class='l'>{html.escape(blocks[(t, b)]['recommended'] or '–')}</td>"
        f"<td class='l'>{html.escape(blocks[(t, b)]['verdict'] or '–')}</td></tr>" for t, b in cols)
    htr = "".join(f"<tr><td class='l'>{TASK_LABEL[t]}</td><td class='l'>{BLOCK_LABEL[b]}</td><td class='l'>{html.escape(n)}</td>"
                  f"<td>{h['runs']}</td><td class='{'bad' if h['diverged'] else ''}'>{h['diverged']}</td><td>{h['collapsed']}</td>"
                  f"<td class='{'bad' if nf else ''}'>{nf}</td></tr>"
                  for (t, b, n), h in sorted(health.items(), key=lambda kv: (TASKS.index(kv[0][0]), BLOCKS.index(kv[0][1]), kv[0][2]))
                  for nf in [sum(1 for f in fails if f["run"].split("/")[1] == t and series_of(f["run"].split("/")) == (t, b, n))])
    ftr = "".join(f"<tr><td class='l'>{html.escape(f['run'])}</td><td>{html.escape(str(f['rc']))}</td>"
                  f"<td>{(f['wall'] or 0) / 60:.0f}</td><td class='l'>{html.escape(f['reason'])}</td></tr>" for f in fails)
    nets = max((len(r["nets"]) for B in blocks.values() for r in B["rows"]), default=0)
    planned = max((r["rmax"] for B in blocks.values() for r in B["rows"] if r["role"] == "method"), default=0)
    short = [(t, b, r["label"], r["rmin"]) for (t, b), B in blocks.items() for r in B["rows"]
             if r["role"] == "method" and r["rmin"] < planned]
    tiles = [("runs in the report", str(n_runs)), ("failed runs", str(len(fails))), ("networks per task", str(nets)),
             ("repetitions per network", str(planned)), ("series with missing repetitions", str(len(short)))]
    bad = {"failed runs": bool(fails), "series with missing repetitions": bool(short)}
    tiles_html = "".join(f"<div class='tile'><div class='k'>{k}</div><div class='v{' bad' if bad.get(k) else ''}'>{v}</div></div>"
                         for k, v in tiles)
    if short:
        tiles_html += ("<div class='note'>Missing repetitions (failed runs): " + "; ".join(
            f"{html.escape(TASK_LABEL[t])} {BLOCK_LABEL[b]} · {html.escape(lab)} (as few as {mn} on some networks)"
            for t, b, lab, mn in short) + ". The analysis uses the repetitions available per network.</div>")
    body = f"""<div class='sub nav'>{nav}</div><h1>Fine-tuning results</h1>
<div class='sub'>{html.escape(str(root))} · hold-out of 500 episodes per run · statistics from report.py (network = unit, Wilcoxon + Holm, hierarchical bootstrap CIs)</div>
<div class='tiles' style='margin-top:12px'>{tiles_html}</div>
<div class='card'><h2>Gain over the original network</h2><div class='sub'>Mean hold-out gain over M0 as % of |M0| (11 networks).
Pills: <span class='pill'>&gt;M0</span> better than M0 after Holm; <span class='pill'>&gt;U</span> better than the best uniform level after Holm.
Colour intensity is scaled per task (the tasks' gains differ by an order of magnitude). Click a cell for the task page.</div>{matrix}</div>
<div class='card'><h2>Conclusions per block</h2><div class='sub'>Part 1 = a method beats every baseline; part 2 = methods differ (report.py).</div>
<table class='sortable'><thead><tr><th class='l'>task</th><th class='l'>block</th><th>Friedman p</th><th>pairs</th><th class='l'>best</th>
<th class='l'>part 1</th><th class='l'>part 2</th><th class='l'>recommended</th><th class='l'>verdict</th></tr></thead><tbody>{ctr}</tbody></table></div>
<div class='card'><h2>Run health</h2><div class='sub'>Per series: runs with a trace; step size diverged (σ &gt; 100 σ₀ or not finite); collapsed (σ &lt; 10⁻⁶ σ₀); failed runs.</div>
<table class='sortable'><thead><tr><th class='l'>task</th><th class='l'>block</th><th class='l'>series</th><th>runs</th><th>σ diverged</th><th>σ collapsed</th><th>failed</th></tr></thead><tbody>{htr}</tbody></table>
{f"<details open><summary>Failed runs ({len(fails)})</summary><table><thead><tr><th class='l'>run</th><th>rc</th><th>min</th><th class='l'>last log line</th></tr></thead><tbody>{ftr}</tbody></table></details>" if fails else ""}</div>"""
    return page("Fine-tuning results", body, {}, INDEX_JS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="results root of the definitive runs (relative to finetuning/ or absolute)")
    ap.add_argument("--report", default=None, help="report.py output folder (default <results>/report)")
    ap.add_argument("--out", default=None, help="output folder (default <results>/dashboard)")
    a = ap.parse_args()
    root = Path(a.results)
    root = root if root.is_absolute() else (Path.cwd() / root if (Path.cwd() / root).exists() else FT_ROOT / root)
    rep = Path(a.report) if a.report else root / "report"
    if not (rep / "holdout.csv").exists():
        sys.exit(f"{rep / 'holdout.csv'} not found: run python3 python/report.py --results {a.results} first (or pass --report)")
    out = Path(a.out) if a.out else root / "dashboard"
    out.mkdir(parents=True, exist_ok=True)
    blocks = build(rep)
    conv, health = convergence(root)
    fails = failed_runs(root)
    n_runs = max(0, len(rows_of(rep / "timing.csv")))
    tasks = [t for t in TASKS if any((t, b) in blocks for b in BLOCKS)]
    nav = "<a href='index.html'>Overview</a>" + "".join(f"<a href='{t}.html'>{TASK_LABEL[t]}</a>" for t in tasks)
    for t in tasks:
        (out / f"{t}.html").write_text(task_page(t, blocks, conv, nav), encoding="utf-8")
    (out / "index.html").write_text(index_page(root, blocks, health, fails, nav, n_runs), encoding="utf-8")
    print(f"dashboard: {out / 'index.html'}  ({len(tasks)} task pages, {len(fails)} failed runs listed)")


if __name__ == "__main__":
    sys.exit(main())
