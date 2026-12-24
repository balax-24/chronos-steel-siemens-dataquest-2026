"""Builds results/command_center.html: one offline page that replays Nov-Dec 2018 with a live alert budget."""

import json
from pathlib import Path

import numpy as np

from peak_warning import TRAIN_END, VALIDATION_END
from physics_engine import load_full_telemetry
from prequential_v6 import budget_cutoff, calibrate, events_of, load_folds
from v6_fold_scores import EXPERTS

BUDGETS = [round(0.25 * k, 2) for k in range(2, 17)]
NAMES = {"rapidminer": "RapidMiner suite", "physics": "Physics features + trees", "hmm_gbdt": "HMM features + boosting",
         "tcn": "TCN (deep)", "patch": "Patch transformer (deep)", "ssm": "State-space net (deep)",
         "online_mixture": "Online Bayesian mixture", "equal_average": "Equal average of all six",
         "sudden_rise": "Sudden-rise rule (baseline)"}
SCENARIOS = (("no_alarm", "Control, no warning"), ("sudden_rise", "With sudden-rise rule"),
             ("rapidminer", "With RapidMiner warnings"), ("perfect_notice", "With perfect notice"))
load = lambda n: json.loads(Path(f"results/{n}.json").read_text(encoding="utf-8"))


def payload():
    times, usage, _ = load_full_telemetry()
    a, b = times.index(TRAIN_END), times.index(VALIDATION_END)
    th = float(np.quantile(usage[:a], 0.95, method="inverted_cdf"))
    folds = load_folds()
    calibrate(folds)
    cal, score = folds["holdout"]["cal"], folds["holdout"]["score"]
    k = EXPERTS.index("rapidminer")
    risk = np.full(len(times) - b, -1.0)
    risk[score["idx"] - b] = score["p"][:, k]
    r, g = load("prequential_v6"), load("peak_shaving_v6")
    order = sorted(r["models"], key=lambda m: (-r["models"][m]["caught"], r["models"][m]["alerts"]))
    return {
        "start": VALIDATION_END.isoformat(), "days": (len(times) - b) // 96, "threshold": round(4 * th, 1),
        "kw": [round(4 * float(v), 1) for v in usage[b:]], "risk": [round(float(v), 4) for v in risk],
        "peaks": [e - b for e in events_of(score)], "budgets": BUDGETS,
        "cutoffs": [round(budget_cutoff(cal, cal["p"][:, k], q), 5) for q in BUDGETS],
        "models": [{"name": NAMES[m], **{f: r["models"][m][f] for f in ("caught", "caught_may_oct", "caught_nov_dec", "alerts", "lead_30min_plus")}}
                   for m in order],
        "control": [{"name": "No control", "kw": g["mean_uncontrolled_kw"]}]
        + [{"name": n, "kw": g["summary"][k]["mean_monthly_peak_kw"]} for k, n in SCENARIOS]
        + [{"name": "Physical limit (perfect foresight)", "kw": g["mean_perfect_foresight_kw"]}],
    }


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CHRONOS-STEEL v6: peak warning replay</title>
<style>
:root{--bg:#fff;--card:#f6f7f8;--ink:#191919;--mute:#5f5f5f;--line:#dcdfe2;--blue:#257de0;--orange:#f47230}
@media(prefers-color-scheme:dark){:root{--bg:#16181a;--card:#202326;--ink:#f0f0f0;--mute:#b0b4b8;--line:#3a3f44;--blue:#5aa2f0;--orange:#f58a50}}
:root{color-scheme:light dark}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,Arial,sans-serif}
main{max-width:1120px;margin:auto;padding:32px 20px 64px}h1{font-size:28px;line-height:1.2;margin:0 0 8px}h2{font-size:20px;margin:40px 0 8px}
p{max-width:72ch;margin:0 0 12px}.mute{color:var(--mute)}.bar{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:end;margin:20px 0 12px}
label{display:block;font-size:14px;line-height:24px;color:var(--mute)}button,input[type=date]{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 14px;min-height:44px}
button{cursor:pointer}button:hover{border-color:var(--blue)}:focus-visible{outline:2px solid var(--blue);outline-offset:2px}input[type=range]{display:block;width:240px;height:44px;accent-color:var(--blue)}
.stats{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}.stat{background:var(--card);border-radius:10px;padding:12px 18px;min-width:150px}.stat b{display:block;font-size:26px;line-height:1.2}
.key{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:14px;color:var(--mute);margin:8px 0}.key i{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:6px;vertical-align:-1px}
.plot{position:relative;overflow-x:auto}svg{display:block;width:100%;min-width:680px;height:auto}svg text{fill:var(--mute);font-size:13px}#tip{position:absolute;pointer-events:none;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:14px;white-space:nowrap;display:none}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:9px 12px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}th{font-size:14px;color:var(--mute);font-weight:600}
</style></head><body><main>
<h1>Steel plant peak warning: Nov–Dec 2018 replay</h1>
<p>The native RapidMiner suite watches 15-minute meter data and warns up to an hour before demand stays above <span id="th"></span> kW for 45 minutes. Move the alert budget to see what more or fewer alerts buy.</p>
<div class="bar">
 <div><label for="bud">Alert budget: <b id="bv"></b> per day</label><input id="bud" type="range" min="0" step="1"></div>
 <div><label for="date">Day</label><input id="date" type="date"></div>
 <button id="prev">Previous peak</button><button id="next">Next peak</button>
</div>
<div class="stats" aria-live="polite"><div class="stat"><b id="s1"></b>peaks warned in advance</div><div class="stat"><b id="s2"></b>alerts in 61 days</div><div class="stat"><b id="s3"></b>alerts followed by a peak</div><div class="stat"><b id="s4"></b>median notice</div></div>
<div class="key"><span><i style="background:var(--orange)"></i>Alert</span><span><i style="background:var(--blue)"></i>Sustained peak starts</span><span>Dashed line: peak threshold, and alert cutoff in the lower chart</span></div>
<div class="plot" id="plot"><svg id="svg" viewBox="0 0 1080 460" role="img" aria-label="Demand and predicted risk for the selected day"></svg><div id="tip"></div></div>
<p class="mute" id="note"></p>
<h2>Every method at the same alert budget</h2>
<p class="mute">May–Dec 2018, 245 days, 40 sustained peaks, cutoffs fixed in advance at 1.46 alerts a day.</p>
<div class="scroll"><table id="t1"><thead><tr><th>Method</th><th>Peaks caught</th><th>May–Oct</th><th>Nov–Dec</th><th>Alerts</th><th>30+ min notice</th></tr></thead><tbody></tbody></table></div>
<h2>What the forecast is worth to the controller</h2>
<p class="mute">Average monthly peak demand, May–Dec 2018. Simulated 50 kW battery and 80 kW of deferrable load that needs 15 minutes of notice; asset sizes are assumptions.</p>
<div class="scroll"><table id="t2"><thead><tr><th>Case</th><th>Average monthly peak (kW)</th><th>Cut (kW)</th></tr></thead><tbody></tbody></table></div>
<p class="mute" style="margin-top:32px">Nov–Dec was looked at while earlier versions were developed, so treat it as a development holdout. A live pilot is the real test. Data: UCI Steel Industry Energy Consumption, CC BY 4.0.</p>
</main><script>
const D=/*DATA*/,$=i=>document.getElementById(i),N=96,t0=new Date(D.start+"Z");
const stamp=i=>new Date(t0.getTime()+i*9e5),hm=i=>stamp(i).toISOString().slice(11,16);
const iso=d=>stamp(d*N).toISOString().slice(0,10);
let day=0,A=[],cut=0;
function replay(){cut=D.cutoffs[$("bud").value];A=[];let ok=-1;const lead={};
 D.risk.forEach((r,i)=>{if(r>=cut&&i>=ok){A.push(i);ok=i+4;const p=D.peaks.find(e=>e>i&&e<=i+4);if(p!==undefined&&!(p in lead))lead[p]=15*(p-i)}});
 const L=Object.values(lead).sort((a,b)=>a-b),b=D.budgets[$("bud").value];
 $("bv").textContent=b.toFixed(2);$("s1").textContent=L.length+" of "+D.peaks.length;$("s2").textContent=A.length;
 $("s3").textContent=A.length?Math.round(100*L.length/A.length)+"%":"–";$("s4").textContent=L.length?L[Math.floor(L.length/2)]+" min":"–";
 replay.lead=lead;draw()}
function draw(){const s=day*N,X=i=>50+(i-s)*1010/(N-1),mx=Math.max(D.threshold*1.15,...D.kw.slice(s,s+N))*1.08,Y=v=>280-v*260/mx;
 const rs=D.risk.slice(s,s+N),R=v=>430-25*Math.min(4,Math.max(0,Math.log10(Math.max(v,1e-4))+4));let h="";
 for(const [v,l] of [[.001,"0.1%"],[.01,"1%"],[.1,"10%"],[1,"100%"]])h+=`<line x1="50" x2="1060" y1="${R(v)}" y2="${R(v)}" stroke="var(--line)"/><text x="44" y="${R(v)+4}" text-anchor="end">${l}</text>`;
 const step=mx>450?200:100;for(let v=0;v<mx;v+=step)h+=`<line x1="50" x2="1060" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="44" y="${Y(v)+4}" text-anchor="end">${v}</text>`;
 for(let k=0;k<=N;k+=12)if(k<N)h+=`<text x="${X(s+k)}" y="450" text-anchor="middle">${hm(s+k)}</text>`;
 h+=`<text x="50" y="12">Demand (kW)</text><text x="50" y="318">Predicted risk of a peak within the hour (log scale; blank while load is already above the threshold)</text><line x1="50" x2="1060" y1="430" y2="430" stroke="var(--line)"/>`;
 h+=`<line x1="50" x2="1060" y1="${Y(D.threshold)}" y2="${Y(D.threshold)}" stroke="var(--mute)" stroke-dasharray="6 5"/><line x1="50" x2="1060" y1="${R(cut)}" y2="${R(cut)}" stroke="var(--mute)" stroke-dasharray="6 5"/>`;
 const line=(a,f)=>{let d="",up=true;a.forEach((v,k)=>{if(v<0){up=true;return}d+=(up?"M":"L")+X(s+k).toFixed(1)+" "+f(v).toFixed(1);up=false});return d};
 h+=`<path d="${line(D.kw.slice(s,s+N),Y)}" fill="none" stroke="var(--blue)" stroke-width="2"/><path d="${line(rs,R)}" fill="none" stroke="var(--orange)" stroke-width="2"/>`;
 const dot=(i,y,c)=>`<circle cx="${X(i)}" cy="${y}" r="7" fill="${c}" stroke="var(--bg)" stroke-width="2"/>`;
 const P=D.peaks.filter(e=>e>=s&&e<s+N),a=A.filter(e=>e>=s&&e<s+N);P.forEach(e=>h+=dot(e,Y(D.kw[e]),"var(--blue)"));a.forEach(e=>h+=dot(e,Y(D.kw[e]),"var(--orange)"));
 h+=`<line id="cur" y1="20" y2="430" stroke="var(--mute)" visibility="hidden"/>`;$("svg").innerHTML=h;$("date").value=iso(day);
 $("note").textContent=P.length?P.map(e=>e in replay.lead?`Peak at ${hm(e)}: ${replay.lead[e]} minutes of notice.`:`Peak at ${hm(e)}: missed.`).join(" "):`No sustained peak on this day. ${a.length} alert${a.length===1?"":"s"}.`}
$("plot").onpointermove=e=>{const b=$("svg").getBoundingClientRect(),k=Math.round(((e.clientX-b.left)*1080/b.width-50)*(N-1)/1010);if(k<0||k>=N)return;const i=day*N+k,c=$("cur"),x=50+k*1010/(N-1);
 c.setAttribute("x1",x);c.setAttribute("x2",x);c.setAttribute("visibility","visible");const t=$("tip");t.style.display="block";
 t.textContent=`${hm(i)}  ${Math.round(D.kw[i])} kW`+(D.risk[i]<0?"":`, risk ${(100*D.risk[i]).toFixed(1)}%`);t.style.left=Math.min(b.width-190,Math.max(0,x*b.width/1080+12))+"px";t.style.top="24px"};
$("plot").onpointerleave=()=>{$("tip").style.display="none";$("cur").setAttribute("visibility","hidden")};
const days=[...new Set(D.peaks.map(e=>Math.floor(e/N)))];
$("next").onclick=()=>{day=days.find(d=>d>day)??days[0];draw()};$("prev").onclick=()=>{day=[...days].reverse().find(d=>d<day)??days[days.length-1];draw()};
$("date").min=iso(0);$("date").max=iso(D.days-1);$("date").onchange=e=>{const d=Math.round((new Date(e.target.value+"T00:00Z")-t0)/864e5);if(d>=0&&d<D.days){day=d;draw()}};
$("bud").max=D.budgets.length-1;$("bud").value=D.budgets.indexOf(1.5);$("bud").oninput=replay;$("th").textContent=Math.round(D.threshold);
const cell=(tr,v)=>{const c=document.createElement("td");c.textContent=v;tr.append(c)},fill=(id,rows)=>rows.forEach(r=>{const tr=document.createElement("tr");r.forEach(v=>cell(tr,v));$(id).tBodies[0].append(tr)});
fill("t1",D.models.map(m=>[m.name,m.caught+" of 40",m.caught_may_oct,m.caught_nov_dec,m.alerts,m.lead_30min_plus]));fill("t2",D.control.map(c=>[c.name,c.kw.toFixed(0),(D.control[0].kw-c.kw).toFixed(0)]));
day=days[0];
const h=new URLSearchParams(location.hash.slice(1));  // e.g. #day=2018-11-22&budget=1.5
if(D.budgets.includes(+h.get("budget")))$("bud").value=D.budgets.indexOf(+h.get("budget"));
if(h.get("day")){const d=Math.round((new Date(h.get("day")+"T00:00Z")-t0)/864e5);if(d>=0&&d<D.days)day=d}
replay();
</script></body></html>
"""


def main():
    out = Path("results/command_center.html")
    out.write_text(PAGE.replace("/*DATA*/", json.dumps(payload(), separators=(",", ":"))), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
