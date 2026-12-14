#!/usr/bin/env python3
"""Static Optuna dashboard: one self-contained HTML page per study plus an index (added 2026-12-08).

It reads what optuna_tune.py writes after every trial (trials.csv, best.json) and, for the hyper-parameter
importance, the study's journal.log (read-only). Safe to run while the driver is running; re-run it to
refresh. No server and no plotting library: the pages are HTML + inline SVG + a little JavaScript, with
hover tooltips, light/dark mode, and a table view of every chart.

Per study (like optuna-dashboard):
  * tiles: completed / planned trials, best value, its SE over networks, failed trials, machine time
  * optimization history: every trial's value (whisker = SE over the 11 networks) and the best so far
  * slice plots: value against each hyper-parameter (log axis where the search space is log)
  * hyper-parameter importance (PED-ANOVA, optuna.importance; skipped if optuna is missing or too few trials)
  * per-network heatmap: each trial's mean (method - M0) per network, so you see whether a gain is general
  * trials table (sortable)
Index: every study grouped by task, with progress and best value (+- SE) per study.

Value = the Optuna objective: mean over networks x reps of (method - M0) on the trial's evaluation
episodes, in the task's return units. Higher is better. The best value of a study is optimistic (it is
the maximum over trials); the definitive comparison uses the separate hold-out seeds.

Usage (from finetuning/):
  python3 python/tools/optuna_dashboard.py --results results_optuna_10k        # -> results_optuna_10k/dashboard/
  then open results_optuna_10k/dashboard/index.html (copy the folder to your PC, or scp -r it)
"""
from __future__ import annotations

import argparse
import ast
import csv
import html
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FT_ROOT = HERE.parent.parent
TASKS = ("disc_mc", "acrobot", "car")
TASK_LABEL = {"car": "Racing Car", "disc_mc": "Mountain Car", "acrobot": "Acrobot"}
TARGETS = ("odin", "spinnaker2")
TARGET_LABEL = {"odin": "ODIN", "spinnaker2": "SpiNNaker2"}
STAGE_A = ("m1", "m4_wann")
TRIALS_PER_HP = 10
N_HP = {("m1", "cmaes"): 3, ("m1", "slres"): 4, ("m1", "slres_paired"): 4, ("m2", "cmawm"): 4,
        ("m3", "cmaes"): None, ("m4", "wann"): 2, ("m4", "hw"): 3, ("m4", "catcma_hw"): 4}
M3_GRID = 5


def parse_name(name: str):
    """m2_cmawm_car_odin -> (m2, cmawm, car, odin)."""
    target = next((t for t in TARGETS if name.endswith("_" + t)), None)
    rest = name[: -len(target) - 1] if target else name
    task = next(t for t in TASKS if rest.endswith("_" + t))
    method, variant = rest[: -len(task) - 1].split("_", 1)
    return method, variant, task, target


def planned_trials(method, variant):
    if method == "m3":
        return M3_GRID
    d = N_HP.get((method, variant))
    return TRIALS_PER_HP * d if d else None


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_trials(sdir: Path):
    rows = list(csv.DictReader(open(sdir / "trials.csv", newline="")))
    pnames = [c[len("params_"):] for c in (rows[0].keys() if rows else []) if c.startswith("params_")]
    trials = []
    for r in rows:
        per_net = {}
        raw = r.get("user_attrs_per_net_mean_diff") or ""
        if raw:
            try:
                per_net = {k: float(v) for k, v in ast.literal_eval(raw).items()}
            except (ValueError, SyntaxError):
                per_net = {}
        params = {}
        for p in pnames:
            v = r.get("params_" + p, "")
            x = num(v)
            params[p] = (int(x) if x.is_integer() else x) if x is not None else (v if v != "" else None)
        trials.append({"number": int(r["number"]), "value": num(r.get("value")), "state": r.get("state", ""),
                       "se": num(r.get("user_attrs_se_over_nets")), "wall_s": num(r.get("user_attrs_wall_s")),
                       "start": r.get("datetime_start", ""), "params": params, "per_net": per_net})
    return pnames, trials


def param_specs(pnames, trials, best):
    """Search space from best.json (recorded since 2026-12-08), else inferred from the values."""
    space = (best or {}).get("space") or {}
    specs = {}
    for p in pnames:
        s = space.get(p)
        if s:
            if s[0] == "categorical":
                specs[p] = {"kind": "cat", "choices": s[1]}
            else:
                specs[p] = {"kind": "num", "log": bool(s[3]) if len(s) > 3 else False, "lo": s[1], "hi": s[2],
                            "int": s[0] == "int"}
            continue
        vals = [t["params"][p] for t in trials if t["params"].get(p) is not None]
        nums = [float(v) for v in vals if isinstance(v, (int, float))]
        if len(nums) == len(vals) and len(set(nums)) > 6:
            lo, hi = min(nums), max(nums)
            specs[p] = {"kind": "num", "log": lo > 0 and hi / lo > 20, "lo": lo, "hi": hi, "int": False}
        else:
            specs[p] = {"kind": "cat", "choices": sorted(set(vals), key=lambda v: (isinstance(v, str), v))}
    return specs


def importances(sdir: Path, n_complete: int):
    """PED-ANOVA importances from the journal (read-only). None when not available."""
    if n_complete < 10:
        return None, "needs at least 10 completed trials"
    try:
        import optuna
        from optuna.importance import PedAnovaImportanceEvaluator
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        try:
            from optuna.storages.journal import JournalFileBackend
            backend = JournalFileBackend(str(sdir / "journal.log"))
        except ImportError:
            backend = optuna.storages.JournalFileStorage(str(sdir / "journal.log"))
        storage = optuna.storages.JournalStorage(backend)
        study = optuna.load_study(study_name=sdir.name, storage=storage)
        imp = optuna.importance.get_param_importances(study, evaluator=PedAnovaImportanceEvaluator())
        return {k: float(v) for k, v in imp.items()}, "PED-ANOVA (optuna.importance)"
    except Exception as e:                                     # noqa: BLE001 - optional panel
        return None, f"not computed ({type(e).__name__})"


# ----------------------------------------------------------------------------- page template
CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666666;
 --grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,0.10);--series-1:#257de0;--series-2:#f47230;
 --div-pos:#257de0;--div-neg:#ec4647;--div-mid:#efefef;--critical:#dc3c3d;}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
 --border:rgba(255,255,255,0.10);--series-1:#338ced;--series-2:#e76624;--div-pos:#338ced;--div-neg:#eb6263;
 --div-mid:#383838;}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;
 --text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,0.10);--series-1:#338ced;
 --series-2:#e76624;--div-pos:#338ced;--div-neg:#eb6263;--div-mid:#383838;}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh;padding:20px 28px;box-sizing:border-box}
h1{font-size:20px;margin:0 0 4px} h2{font-size:15px;margin:0 0 2px} .sub{color:var(--text-secondary);font-size:13px}
a{color:var(--series-1)} .card{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;
 padding:14px 16px;margin:14px 0} .tiles{display:flex;gap:12px;flex-wrap:wrap}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:10px 14px;min-width:150px}
.tile .k{font-size:12px;color:var(--text-secondary)} .tile .v{font-size:22px;margin-top:2px}
.legend{display:flex;gap:16px;font-size:12px;color:var(--text-secondary);margin:6px 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
.legend i.line{width:14px;height:2px;border-radius:1px;vertical-align:3px}
.smalls{display:flex;flex-wrap:wrap;gap:10px} svg text{fill:var(--text-secondary);font-size:11px}
svg .tick{font-variant-numeric:tabular-nums}
table{border-collapse:collapse;font-size:12.5px;width:100%} th,td{padding:4px 8px;text-align:right;
 border-bottom:1px solid var(--grid);font-variant-numeric:tabular-nums} th{color:var(--text-secondary);
 font-weight:600;cursor:pointer;user-select:none} td.l,th.l{text-align:left}
details summary{cursor:pointer;color:var(--text-secondary);font-size:12.5px;margin-top:6px}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);
 border:1px solid var(--border);border-radius:6px;padding:6px 9px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.15);
 display:none;max-width:340px;z-index:9} #tip b{font-size:13px} #tip div{color:var(--text-secondary)}
.note{font-size:12px;color:var(--text-secondary);margin-top:6px} .bad{color:var(--critical)}
"""

JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const css = n => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent){const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);
  if(parent)parent.appendChild(e);return e;}
function txt(parent,x,y,s,attrs){const t=el('text',Object.assign({x:x,y:y},attrs||{}),parent);t.textContent=s;return t;}
const tip=document.getElementById('tip');
function showTip(ev,lines){tip.replaceChildren();lines.forEach((l,i)=>{const d=document.createElement(i?'div':'b');
  d.textContent=l;tip.appendChild(d);});tip.style.display='block';
  const x=Math.min(ev.clientX+14,window.innerWidth-tip.offsetWidth-8),y=Math.min(ev.clientY+14,window.innerHeight-tip.offsetHeight-8);
  tip.style.left=x+'px';tip.style.top=y+'px';}
function hideTip(){tip.style.display='none';}
function hover(node,lines){node.addEventListener('pointermove',ev=>showTip(ev,lines));node.addEventListener('pointerleave',hideTip);
  node.setAttribute('tabindex','0');node.addEventListener('focus',ev=>{const r=node.getBoundingClientRect();
  showTip({clientX:r.right,clientY:r.top},lines);});node.addEventListener('blur',hideTip);}
function fmt(v,d){if(v===null||v===undefined||Number.isNaN(v))return '–';if(d===undefined&&Number.isInteger(v))return String(v);const a=Math.abs(v);
  if(d!==undefined)return v.toFixed(d);return a>=100?v.toFixed(1):a>=1?v.toFixed(2):a>=0.01?v.toFixed(3):v.toPrecision(2);}
function niceTicks(lo,hi,n){if(lo===hi){lo-=1;hi+=1;}const span=hi-lo,step0=span/n,mag=Math.pow(10,Math.floor(Math.log10(step0)));
  const step=[1,2,5,10].map(m=>m*mag).find(s=>span/s<=n)||10*mag;const out=[];for(let v=Math.ceil(lo/step)*step;v<=hi+1e-12;v+=step)out.push(+v.toFixed(12));return out;}
function linScale(d0,d1,r0,r1){return v=>r0+(v-d0)/((d1-d0)||1)*(r1-r0);}
function frame(parent,W,H,M){const svg=el('svg',{width:W,height:H,viewBox:`0 0 ${W} ${H}`,role:'img'},parent);
  return {svg:svg,x0:M.l,x1:W-M.r,y0:H-M.b,y1:M.t};}
function yAxis(f,ys,ticks,label){ticks.forEach(t=>{const y=ys(t);el('line',{x1:f.x0,x2:f.x1,y1:y,y2:y,stroke:css('--grid'),'stroke-width':1},f.svg);
  txt(f.svg,f.x0-6,y+3.5,fmt(t),{'text-anchor':'end',class:'tick'});});if(label)txt(f.svg,f.x0,f.y1-8,label,{});}
function zeroLine(f,ys,lo,hi,noLabel){if(lo<=0&&hi>=0){const y=ys(0);el('line',{x1:f.x0,x2:f.x1,y1:y,y2:y,stroke:css('--axis'),'stroke-width':1.2,'stroke-dasharray':'4 3'},f.svg);
  if(!noLabel)txt(f.svg,f.x1,y-4,'M0',{'text-anchor':'end'});}}
function vRange(vals,se){let lo=Infinity,hi=-Infinity;vals.forEach((v,i)=>{if(v===null)return;const s=se&&se[i]?se[i]:0;lo=Math.min(lo,v-s,0);hi=Math.max(hi,v+s,0);});
  if(!isFinite(lo)){lo=-1;hi=1;}const pad=(hi-lo)*0.06||1;return [lo-pad,hi+pad];}
"""

STUDY_JS = r"""
const T=D.trials.filter(t=>t.state==='COMPLETE'&&t.value!==null);
function paramLines(t){return Object.keys(t.params).map(k=>`${k} = ${typeof t.params[k]==='number'?fmt(t.params[k]):t.params[k]}`);}
function trialLines(t){return [`${fmt(t.value)} (trial ${t.number})`,`SE over networks ${fmt(t.se)}`].concat(paramLines(t));}
// ---- optimization history
(function(){const host=document.getElementById('hist');if(!T.length){host.textContent='No completed trials yet.';return;}
  const W=Math.max(560,host.clientWidth),H=300,f=frame(host,W,H,{l:62,r:90,t:22,b:34});
  const [lo,hi]=vRange(T.map(t=>t.value),T.map(t=>t.se));const ys=linScale(lo,hi,f.y0,f.y1);
  const nmax=Math.max(...D.trials.map(t=>t.number),1);const xs=linScale(-0.5,nmax+0.5,f.x0,f.x1);
  yAxis(f,ys,niceTicks(lo,hi,5),'objective (method − M0)');zeroLine(f,ys,lo,hi);
  niceTicks(0,nmax,8).filter(v=>Number.isInteger(v)).forEach(v=>txt(f.svg,xs(v),f.y0+16,String(v),{'text-anchor':'middle',class:'tick'}));
  txt(f.svg,(f.x0+f.x1)/2,H-4,'trial',{'text-anchor':'middle'});
  T.forEach(t=>{if(t.se)el('line',{x1:xs(t.number),x2:xs(t.number),y1:ys(t.value-t.se),y2:ys(t.value+t.se),stroke:css('--series-1'),'stroke-opacity':0.35,'stroke-width':2,'stroke-linecap':'round'},f.svg);});
  let best=-Infinity,pts=[];[...T].sort((a,b)=>a.number-b.number).forEach(t=>{best=Math.max(best,t.value);pts.push([xs(t.number),ys(best)]);});
  let d='';pts.forEach((p,i)=>{d+=i?` H${p[0]} V${p[1]}`:`M${p[0]} ${p[1]}`;});d+=` H${f.x1}`;
  el('path',{d:d,fill:'none',stroke:css('--series-2'),'stroke-width':2,'stroke-linejoin':'round'},f.svg);
  txt(f.svg,f.x1+6,pts[pts.length-1][1]+4,'best so far',{});
  T.forEach(t=>{const g=el('g',{},f.svg);el('circle',{cx:xs(t.number),cy:ys(t.value),r:4.5,fill:css('--series-1'),stroke:css('--surface-1'),'stroke-width':2},g);
    el('circle',{cx:xs(t.number),cy:ys(t.value),r:11,fill:'transparent'},g);hover(g,trialLines(t));});})();
// ---- slice plots
(function(){const host=document.getElementById('slices');if(!T.length)return;
  const [lo,hi]=vRange(T.map(t=>t.value));const bestT=T.reduce((a,b)=>b.value>a.value?b:a);
  Object.keys(D.specs).forEach(p=>{const sp=D.specs[p];const box=document.createElement('div');host.appendChild(box);
    const W=300,H=220,f=frame(box,W,H,{l:58,r:14,t:22,b:38});const ys=linScale(lo,hi,f.y0,f.y1);
    yAxis(f,ys,niceTicks(lo,hi,4),null);zeroLine(f,ys,lo,hi,true);txt(f.svg,(f.x0+f.x1)/2,H-4,p+(sp.kind==='num'&&sp.log?' (log)':''),{'text-anchor':'middle'});
    let xs,xticks;
    if(sp.kind==='num'){const a=sp.lo,b=sp.hi;if(sp.log){const la=Math.log10(a),lb=Math.log10(b);xs=v=>f.x0+8+(Math.log10(v)-la)/(lb-la)*(f.x1-f.x0-16);
        xticks=[];for(let e=Math.floor(la);e<=Math.ceil(lb);e++)[1,2,5].forEach(m=>{const v=m*Math.pow(10,e);if(v>=a*0.999&&v<=b*1.001)xticks.push(v);});}
      else{xs=linScale(a,b,f.x0+8,f.x1-8);xticks=niceTicks(a,b,4);if(sp.int)xticks=xticks.filter(Number.isInteger);}
      xticks.forEach(v=>txt(f.svg,xs(v),f.y0+15,sp.int?String(v):fmt(v),{'text-anchor':'middle',class:'tick'}));}
    else{const ch=sp.choices.map(String),bw=(f.x1-f.x0)/ch.length;xs=v=>f.x0+bw*(ch.indexOf(String(v))+0.5);
      ch.forEach(c=>txt(f.svg,xs(c),f.y0+15,c,{'text-anchor':'middle',class:'tick'}));}
    T.forEach((t,i)=>{const v=t.params[p];if(v===null||v===undefined)return;let x=xs(v);if(sp.kind!=='num')x+=((i*37)%11-5)*1.6;
      const g=el('g',{},f.svg);const isB=t===bestT;
      el('circle',{cx:x,cy:ys(t.value),r:4,fill:css('--series-1'),stroke:isB?css('--series-2'):css('--surface-1'),'stroke-width':isB?2.5:1.5},g);
      el('circle',{cx:x,cy:ys(t.value),r:10,fill:'transparent'},g);hover(g,trialLines(t));
      if(isB){const right=x>f.x1-40;txt(f.svg,right?x-7:x+7,ys(t.value)-7,'best',{'text-anchor':right?'end':'start'});}});});})();
// ---- importance
(function(){const host=document.getElementById('imp');if(!D.importance){return;}
  const ks=Object.keys(D.importance).sort((a,b)=>D.importance[b]-D.importance[a]);const W=Math.max(420,Math.min(700,host.clientWidth)),row=30,H=ks.length*row+16;
  const f=frame(host,W,H,{l:120,r:60,t:8,b:8});const xs=linScale(0,1,f.x0,f.x1);
  ks.forEach((k,i)=>{const y=f.y1+i*row,v=D.importance[k];txt(f.svg,f.x0-8,y+15,k,{'text-anchor':'end'});
    const w=Math.max(2,xs(v)-f.x0);const g=el('g',{},f.svg);
    el('path',{d:`M${f.x0} ${y+6} H${f.x0+w-4} a4 4 0 0 1 4 4 V${y+18} a4 4 0 0 1 -4 4 H${f.x0} Z`,fill:css('--series-1')},g);
    el('rect',{x:f.x0,y:y+2,width:f.x1-f.x0,height:row-4,fill:'transparent'},g);hover(g,[`${(v*100).toFixed(0)} %`,k]);
    txt(f.svg,f.x0+w+6,y+18,`${(v*100).toFixed(0)} %`,{class:'tick'});});})();
// ---- per-network heatmap
(function(){const host=document.getElementById('heat');const nets=[...new Set(T.flatMap(t=>Object.keys(t.per_net)))].sort();
  if(!nets.length){host.textContent='No per-network values recorded.';return;}
  const rows=[...T].sort((a,b)=>b.value-a.value);let m=0;rows.forEach(t=>nets.forEach(n=>{const v=t.per_net[n];if(v!==undefined)m=Math.max(m,Math.abs(v));}));m=m||1;
  const cw=Math.max(26,Math.min(48,(Math.max(560,host.clientWidth)-140)/nets.length)),ch=16,W=110+cw*nets.length+20,H=40+ch*rows.length+40;
  const f=frame(host,W,H,{l:110,r:20,t:40,b:40});const pos=css('--div-pos'),neg=css('--div-neg'),mid=css('--div-mid');
  function hex(c){c=c.replace('#','');return [0,2,4].map(i=>parseInt(c.substr(i,2),16));}
  function mix(a,b,t){const A=hex(a),B=hex(b);return `rgb(${A.map((v,i)=>Math.round(v+(B[i]-v)*t)).join(',')})`;}
  const col=v=>v>=0?mix(mid,pos,Math.min(1,v/m)):mix(mid,neg,Math.min(1,-v/m));
  nets.forEach((n,j)=>txt(f.svg,f.x0+cw*j+cw/2,f.y1-8,n.replace('net',''),{'text-anchor':'middle',class:'tick'}));
  txt(f.svg,f.x0,f.y1-24,'network',{});
  rows.forEach((t,i)=>{const y=f.y1+i*ch;txt(f.svg,f.x0-8,y+12,`trial ${t.number}`,{'text-anchor':'end',class:'tick'});
    nets.forEach((n,j)=>{const v=t.per_net[n];if(v===undefined)return;const r=el('rect',{x:f.x0+cw*j+1,y:y+1,width:cw-2,height:ch-2,rx:2,fill:col(v)},f.svg);
      hover(r,[`${fmt(v)} vs M0`,`${n}, trial ${t.number}`,`trial mean ${fmt(t.value)}`]);});});
  const ly=f.y1+rows.length*ch+14,lw=180;const defs=el('defs',{},f.svg);const gr=el('linearGradient',{id:'lg'},defs);
  [[0,neg],[0.5,mid],[1,pos]].forEach(s=>el('stop',{offset:s[0],'stop-color':s[1]},gr));
  el('rect',{x:f.x0,y:ly,width:lw,height:10,rx:2,fill:'url(#lg)'},f.svg);
  txt(f.svg,f.x0,ly+24,fmt(-m),{class:'tick'});txt(f.svg,f.x0+lw/2,ly+24,'0',{'text-anchor':'middle',class:'tick'});
  txt(f.svg,f.x0+lw,ly+24,'+'+fmt(m),{'text-anchor':'end',class:'tick'});
  txt(f.svg,f.x0+lw+12,ly+9,'mean (method − M0) per network; rows sorted by trial value',{});})();
"""

TABLE_JS = r"""
document.querySelectorAll('table.sortable').forEach(tb=>{tb.querySelectorAll('th').forEach((th,ci)=>th.addEventListener('click',()=>{
  const body=tb.tBodies[0],rows=[...body.rows],asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
  const key=r=>{const s=r.cells[ci].dataset.v??r.cells[ci].textContent;const n=parseFloat(s);return isNaN(n)?s:n;};
  rows.sort((a,b)=>{const x=key(a),y=key(b);return (x>y?1:x<y?-1:0)*(asc?1:-1);});rows.forEach(r=>body.appendChild(r));}));});
"""

INDEX_JS = r"""
(function(){D.tasks.forEach(task=>{const host=document.getElementById('chart-'+task.task);const S=task.studies.filter(s=>s.best!==null);
  if(!S.length){host.textContent='No completed trials yet.';return;}
  const row=26,W=Math.max(620,host.clientWidth),H=S.length*row+48,f=frame(host,W,H,{l:230,r:30,t:8,b:36});
  const [lo,hi]=vRange(S.map(s=>s.best),S.map(s=>s.se));const xs=linScale(lo,hi,f.x0,f.x1);
  niceTicks(lo,hi,6).forEach(t=>{const x=xs(t);el('line',{x1:x,x2:x,y1:f.y1,y2:f.y0,stroke:css('--grid')},f.svg);txt(f.svg,x,f.y0+15,fmt(t),{'text-anchor':'middle',class:'tick'});});
  if(lo<=0&&hi>=0){const x=xs(0);el('line',{x1:x,x2:x,y1:f.y1,y2:f.y0,stroke:css('--axis'),'stroke-width':1.2,'stroke-dasharray':'4 3'},f.svg);txt(f.svg,x+4,f.y0-4,'M0',{});}
  txt(f.svg,(f.x0+f.x1)/2,H-4,'best trial value (method − M0), whisker = SE over networks',{'text-anchor':'middle'});
  S.forEach((s,i)=>{const y=f.y1+i*row+row/2;txt(f.svg,f.x0-10,y+4,s.label,{'text-anchor':'end'});const g=el('g',{},f.svg);
    if(s.se)el('line',{x1:xs(s.best-s.se),x2:xs(s.best+s.se),y1:y,y2:y,stroke:css('--series-1'),'stroke-opacity':0.4,'stroke-width':2,'stroke-linecap':'round'},g);
    el('circle',{cx:xs(s.best),cy:y,r:5,fill:css('--series-1'),stroke:css('--surface-1'),'stroke-width':2},g);
    el('rect',{x:f.x0,y:y-row/2,width:f.x1-f.x0,height:row,fill:'transparent'},g);
    hover(g,[`${fmt(s.best)} ± ${fmt(s.se)}`,s.label,`${s.done}/${s.planned??'?'} trials`].concat(s.best_params));});});})();
"""


def page(title, body, data, js):
    blob = json.dumps(data).replace("</", "<\\/")   # outside the f-string: backslashes there need Python >= 3.12
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><div class='viz-root'>{body}"
            f"<div id='tip' role='tooltip'></div></div>"
            f"<script type='application/json' id='data'>{blob}</script>"
            f"<script>{JS}{js}{TABLE_JS}</script></body></html>")


def fmtv(v, d=3):
    if v is None:
        return "–"
    if isinstance(v, str):
        return v
    if isinstance(v, int):
        return str(v)
    a = abs(v)
    return f"{v:.1f}" if a >= 100 else f"{v:.2f}" if a >= 1 else f"{v:.{d}f}" if a >= 0.01 else f"{v:.2g}"


def study_page(sdir: Path, info: dict) -> str:
    t = info
    tiles = [("completed trials", f"{t['done']}/{t['planned'] or '?'}"), ("best value", fmtv(t["best"])),
             ("SE over networks (best)", fmtv(t["se"])), ("failed trials", str(t["failed"])),
             ("machine time", f"{t['wall_h']:.1f} h")]
    tiles_html = "".join(f"<div class='tile'><div class='k'>{html.escape(k)}</div><div class='v'>{html.escape(v)}</div></div>"
                         for k, v in tiles)
    pn = t["pnames"]
    head = "".join(f"<th>{html.escape(p)}</th>" for p in pn)
    body = []
    for tr in sorted(t["trials"], key=lambda x: x["number"]):
        cells = "".join(f"<td data-v='{html.escape(str(tr['params'].get(p)))}'>{html.escape(fmtv(tr['params'].get(p)))}</td>"
                        for p in pn)
        st = tr["state"]
        body.append(f"<tr><td>{tr['number']}</td><td data-v='{tr['value'] if tr['value'] is not None else ''}'>"
                    f"{fmtv(tr['value'])}</td><td>{fmtv(tr['se'])}</td>{cells}"
                    f"<td>{(tr['wall_s'] or 0) / 60:.1f}</td><td class='l{' bad' if st not in ('COMPLETE', 'RUNNING') else ''}'>"
                    f"{html.escape(st)}</td></tr>")
    imp_note = ("" if t["importance"] else f"<div class='note'>Importance {html.escape(t['imp_note'])}.</div>")
    fixed = " ".join(t["fixed_args"]) if t["fixed_args"] else "(not recorded)"
    bp = ", ".join(f"{k} = {fmtv(v)}" for k, v in (t["best_params"] or {}).items())
    bodyhtml = f"""
<div class='sub'><a href='index.html'>← all studies</a></div>
<h1>{html.escape(t['label'])}</h1>
<div class='sub'>{html.escape(sdir.name)} · best trial {t['best_trial'] if t['best_trial'] is not None else '–'}: {html.escape(bp or '–')}</div>
<div class='tiles' style='margin-top:12px'>{tiles_html}</div>
<div class='card'><h2>Optimization history</h2><div class='sub'>Each trial's objective: mean (method − M0) over
{t['n_nets']} networks × {t['reps']} repetitions, in return units. Whisker = SE over networks.</div>
<div class='legend'><span><i style='background:var(--series-1)'></i>trial</span><span><i class='line' style='background:var(--series-2)'></i>best so far</span></div>
<div id='hist'></div></div>
<div class='card'><h2>Slice plots</h2><div class='sub'>Objective against each hyper-parameter (same vertical scale; dashed line = M0). The ringed dot is the best trial.</div>
<div class='smalls' id='slices'></div></div>
<div class='card'><h2>Hyper-parameter importance</h2><div class='sub'>Share of the objective's variation explained by each hyper-parameter (PED-ANOVA). Rough with few trials.</div>
<div id='imp'></div>{imp_note}</div>
<div class='card'><h2>Per-network results</h2><div class='sub'>Is a trial's gain general or driven by one network? Blue = better than M0, red = worse.</div>
<div id='heat' style='overflow-x:auto'></div></div>
<div class='card'><h2>Trials</h2><div class='sub'>Click a column to sort. Wall time in minutes.</div>
<table class='sortable'><thead><tr><th>#</th><th>value</th><th>SE</th>{head}<th>wall</th><th class='l'>state</th></tr></thead>
<tbody>{''.join(body)}</tbody></table>
<details><summary>Fixed arguments of every run</summary><div class='note'>{html.escape(fixed)}</div></details></div>"""
    data = {"trials": t["trials"], "specs": t["specs"], "importance": t["importance"]}
    return page(t["label"], bodyhtml, data, STUDY_JS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_optuna", help="Optuna results folder (relative to finetuning/)")
    ap.add_argument("--out", default=None, help="output folder (default: <results>/dashboard)")
    ap.add_argument("--no-importance", action="store_true", help="skip the PED-ANOVA panel (needs optuna)")
    a = ap.parse_args()
    root = Path(a.results)
    root = root if root.is_absolute() else (Path.cwd() / root if (Path.cwd() / root).exists() else FT_ROOT / root)
    out = Path(a.out) if a.out else root / "dashboard"
    out.mkdir(parents=True, exist_ok=True)
    studies = []
    for sdir in sorted(p.parent for p in root.glob("*/trials.csv")):
        try:
            method, variant, task, target = parse_name(sdir.name)
        except (StopIteration, ValueError):
            continue
        best = json.loads((sdir / "best.json").read_text()) if (sdir / "best.json").exists() else {}
        pnames, trials = load_trials(sdir)
        done = [x for x in trials if x["state"] == "COMPLETE" and x["value"] is not None]
        bt = max(done, key=lambda x: x["value"]) if done else None
        imp, note = (None, "skipped (--no-importance)") if a.no_importance else importances(sdir, len(done))
        label = (f"{TASK_LABEL[task]} · {method.upper()} {variant}"
                 + (f" · {TARGET_LABEL[target]}" if target else " · full precision"))
        info = {"label": label, "task": task, "method": method, "variant": variant, "target": target,
                "pnames": pnames, "trials": trials, "specs": param_specs(pnames, trials, best),
                "done": len(done), "planned": planned_trials(method, variant),
                "failed": sum(x["state"] == "FAIL" for x in trials),
                "best": bt["value"] if bt else None, "se": bt["se"] if bt else None,
                "best_trial": bt["number"] if bt else None, "best_params": bt["params"] if bt else None,
                "wall_h": sum(x["wall_s"] or 0 for x in trials) / 3600, "importance": imp, "imp_note": note,
                "fixed_args": best.get("fixed_args"), "n_nets": best.get("n_nets", "?"), "reps": best.get("reps", "?")}
        (out / f"{sdir.name}.html").write_text(study_page(sdir, info), encoding="utf-8")
        studies.append((sdir.name, info))
        print(f"  {sdir.name:34s} {len(done):3d} trials  best {fmtv(info['best'])}", flush=True)

    # ---- index
    tasks, sections = [], []
    for task in TASKS:
        rows = [(n, s) for n, s in studies if s["task"] == task]
        if not rows:
            continue
        def order(ns):
            n, s = ns
            return (s["target"] or "", ["m1", "m4", "m2", "m3"].index(s["method"]) if s["method"] in ("m1", "m2", "m3", "m4") else 9, n)
        rows.sort(key=order)
        tdata = {"task": task, "studies": [{"label": (s["label"].split(" · ", 1)[1]), "best": s["best"], "se": s["se"],
                                            "done": s["done"], "planned": s["planned"],
                                            "best_params": [f"{k} = {fmtv(v)}" for k, v in (s["best_params"] or {}).items()]}
                                           for _, s in rows]}
        tasks.append(tdata)
        trs = "".join(
            f"<tr><td class='l'><a href='{html.escape(n)}.html'>{html.escape(s['label'].split(' · ', 1)[1])}</a></td>"
            f"<td>{s['done']}/{s['planned'] or '?'}</td><td>{fmtv(s['best'])}</td><td>{fmtv(s['se'])}</td>"
            f"<td class='l'>{html.escape(', '.join(f'{k} = {fmtv(v)}' for k, v in (s['best_params'] or {}).items()) or '–')}</td>"
            f"<td{' class=bad' if s['failed'] else ''}>{s['failed']}</td><td>{s['wall_h']:.1f}</td></tr>"
            for n, s in rows)
        sections.append(f"""<div class='card'><h2>{TASK_LABEL[task]}</h2>
<div class='sub'>Best trial per study. Within a stage (full precision, or one chip) the values are comparable: same objective, same evaluation episodes.</div>
<div id='chart-{task}'></div>
<table class='sortable'><thead><tr><th class='l'>study</th><th>trials</th><th>best</th><th>SE</th><th class='l'>best parameters</th><th>failed</th><th>hours</th></tr></thead><tbody>{trs}</tbody></table></div>""")
    tot = sum(s["wall_h"] for _, s in studies)
    body = (f"<h1>Optuna studies</h1><div class='sub'>{html.escape(str(root))} · {len(studies)} studies · "
            f"{sum(s['done'] for _, s in studies)} completed trials · {tot:.0f} h of trial wall time. "
            f"The best value of a study is the maximum over its trials, so it is optimistic; the definitive "
            f"comparison uses separate hold-out seeds.</div>" + "".join(sections))
    (out / "index.html").write_text(page("Optuna studies", body, {"tasks": tasks}, INDEX_JS), encoding="utf-8")
    print(f"dashboard: {out / 'index.html'}")


if __name__ == "__main__":
    sys.exit(main())
