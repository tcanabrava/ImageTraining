"""Generate an offline inspection of elbow alternatives, joint positions and visible IoU."""

import argparse
import json
from pathlib import Path
from solve_skeleton import digest
import numpy as np
from report_elbow import ROOT, STUDIES, inputs, audit, read, tracks, trial, target_bend
from report_skeleton import Surface, project_joints
from review_skeleton import silhouette


def build(study):
    audit(study)
    folder = ROOT / study
    data = trial.dataset(study)
    cfg = read(data[0] / "frames.json")["config"]
    shoulder = read(Path("docs/benchmarks/blender-elbow-shoulder.json"))[study]
    path = ROOT / f"{study}-shoulder.json"
    combined = ROOT / f"{study}-shoulder/all.json"
    if digest(path) != shoulder["policy"]["tracks"] or digest(combined) != shoulder["frames"]:
        raise ValueError("Shoulder results changed")
    extra = read(path)["clips"]
    rows = {r["folder"]: r for r in read(combined)}
    records = read(folder / "predictions.json")["records"]
    base, clips = tracks(study)
    surface = Surface()
    cases = {}
    methods = (*trial.METHODS[1:], "shoulder")
    for name, c in clips.items():
        clip = base[name]
        estimates = clip["estimates"] | c["estimates"] | {"shoulder": extra[name]}
        truth = target_bend(cfg, name.split("/")[-1])
        joints = {
            m: project_joints(surface, dict(clip, estimates=estimates), m)[:, 1:4].round(3) for m in methods
        }
        cases[name] = [
            dict(
                mask=silhouette(inputs(study)[1] / f"{name}-{i}/base.png"),
                designs={},
                bends=dict(
                    truth=float(angle),
                    **{m: float(np.rad2deg(estimates[m]["angles"][i][2])) for m in methods},
                ),
                candidates=np.rad2deg(np.array(c["candidates"][i])[:, 2]).round(3).tolist(),
                joints={m: joints[m][i].tolist() for m in methods},
            )
            for i, angle in enumerate(truth)
        ]
    for row, ref in data[-1]:
        k = row["folder"]
        name, i = k.rsplit("/", 1)[0].rsplit("-", 1)
        frame = cases[name][int(i)]
        frame["joints"]["truth"] = row["landmarks"][:3]
        p = row["parts"][0]
        poses = records[k]["poses"]
        marks = ref["parts"][0]
        poses["shoulder"] = trial.pose(
            extra[name]["guides"][int(i)], base[name]["neutral"], marks["origin"][:2], marks["axes"][0][:2]
        )
        frame["designs"][row["category"]] = dict(
            poses=dict(truth=p["origin"][:2] + p["axes"][0][:2], **{m: poses[m][:4] for m in methods}),
            scores={m: [rows[k][m][s] for s in ("visible", "grip_px", "degrees")] for m in methods},
        )
    out = folder / "review.html"
    out.write_text(PAGE.replace("PAYLOAD", json.dumps(cases, separators=(",", ":"))))
    print(out, len(cases), "clips")


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Elbow search · Motion review</title>
<style>
*{box-sizing:border-box}body{max-width:1160px;margin:32px auto;padding:0 24px;font:16px/1.5 system-ui;background:#10171e;color:#eef6fa}
h1{font-size:clamp(24px,4vw,36px);margin:.1em 0;letter-spacing:-.03em}h2{font-size:18px;margin:0 0 8px}
p{color:#b4c6cf;margin:.6em 0}button,select{background:#1b2b35;color:inherit;font:inherit;border:1px solid #536571;border-radius:6px;padding:.4em .65em;cursor:pointer}
nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:15px 0}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(445px,100%),1fr));gap:22px}
canvas{display:block;width:100%;border-radius:8px;background:#070e14}
input{flex:1;accent-color:#69e0d1}small{color:#9baebb;letter-spacing:.1em}
output,td{font-variant-numeric:tabular-nums}table{width:100%;text-align:right;font-size:clamp(12px,1.4vw,16px);border-collapse:collapse}
th,td{padding:7px 3px;border-bottom:1px solid #37444d}th:first-child,td:first-child{text-align:left}
#plot{cursor:crosshair}#count{min-width:100px}#summary{font-size:14px}
</style>
<small>MAKEHUMAN &nbsp; / &nbsp; POSE RECOVERY</small><h1>Which elbow bend fits the motion?</h1>
<p>Orange shows the previous fit. Teal shows the selected method. Dashed white marks the original Blender pose, revealed after fitting.</p>
<nav><select id="clip" aria-label="Clip"></select>
<select id="art" aria-label="Weapon"><option value="sword">Sword</option><option value="axe">Axe</option></select>
<select id="method" aria-label="Method"><option value="shoulder">Shoulder retry (exploratory)</option><option value="path">Sequence search</option><option value="local">Local search</option><option value="polish">Refinement only</option></select>
<button id="best">Largest gain</button><button id="worst">Largest loss</button></nav>
<main><article><canvas id="arm" width="640" height="640"></canvas>
<nav><button id="play">Play</button><input id="frame" aria-label="Frame" type="range" min="0" max="14" value="0"><output id="count"></output></nav>
</article><article><h2>Elbow bend across the clip</h2><canvas id="plot" width="860" height="360"></canvas>
<p id="summary">Grey dots show the initial elbow candidates. The shoulder retry was added after inspecting errors. Click the chart to move between frames.</p>
<table><thead><tr><th>Fit</th><th>Bend</th><th>Grip</th><th>Direction</th><th>IoU</th></tr></thead><tbody id="metrics"></tbody></table>
<p>The long line starts at the grip and follows the projected weapon axis. Grip and direction columns show errors. IoU measures visible equipment.</p>
</article></main>
<script>
const data=PAYLOAD, $=id=>document.getElementById(id),select=$('clip'),frame=$('frame'),art=$('art'),method=$('method');
const gold='#ffad52',mint='#5cebd0',white='#f6fbff',grey='#536b7d';
const labels={truth:'Target',regularized:'Previous',polish:'Refine',local:'Local',path:'Sequence',shoulder:'Shoulder'};
for(const k of Object.keys(data))select.add(new Option(k,k));
let timer,token=0;
function line(c,path,color,w,dashed=false){
 c.lineWidth=w;c.lineCap='round';c.lineJoin='round';c.strokeStyle=color;c.setLineDash(dashed?[7,7]:[]);
 c.beginPath();for(const p of path)c.lineTo(...p);c.stroke();c.setLineDash([]);
}
function dot(c,p,color,r){c.fillStyle=color;c.beginPath();c.arc(...p,r,0,Math.PI*2);c.fill()}
function draw(){
 const t=++token,i=+frame.value,m=method.value,series=data[select.value],f=series[i],item=f.designs[art.value];
 const layers=[['regularized',gold,4],[m,mint,3],['truth',white,2]];
 $('count').value='Frame '+(i+1)+' / '+series.length;
 const img=new Image();
 img.onload=()=>{if(token!==t)return;
 const c=$('arm').getContext('2d'),[x,y,u,v]=item.poses.truth;
 c.resetTransform();c.fillStyle='#070e14';c.fillRect(0,0,640,640);
 const z=1.8;c.setTransform(z,0,0,z,320-z*(x+u*.25),320-z*(y+v*.25));c.globalAlpha=.38;c.drawImage(img,0,0);c.globalAlpha=1;
 for(const [k,col,w] of layers){
 const arm=f.joints[k], [a,b,h,l]=item.poses[k];
 line(c,arm,col,w/z,k==='truth');for(const p of arm)dot(c,p,col,w*.9);
 line(c,[[a,b],[a+h,b+l]],col,w*1.35/z,k==='truth');dot(c,[a,b],col,w*1.6)
 }};
 img.src='data:image/png;base64,'+f.mask;
 const c=$('plot').getContext('2d'),X=j=>70+750*j/(series.length-1);
 const max=10*Math.ceil(Math.max(20,...series.flatMap(a=>[...Object.values(a.bends),...a.candidates]))/10),Y=v=>310-274*v/max;
 c.clearRect(0,0,860,360);c.font='21px system-ui';c.fillStyle='#b4c6cf';
 for(let j=0;j<=4;j++){const v=max*j/4;line(c,[[70,Y(v)],[820,Y(v)]],'#263845',1);c.fillText(Math.round(v)+'°',10,Y(v)+6)}
 line(c,[[X(i),20],[X(i),320]],grey,3);
 series.forEach((a,j)=>{c.fillStyle='#b4c6cf';c.fillText(j+1,X(j)-7,345);for(const v of a.candidates)dot(c,[X(j),Y(v)],grey,5)});
 for(const [k,col,w] of layers){line(c,series.map((a,j)=>[X(j),Y(a.bends[k])]),col,w,k==='truth');dot(c,[X(i),Y(f.bends[k])],col,6)}
 $('metrics').innerHTML=['truth','regularized','polish','local','path','shoulder'].map(k=>{
 const col=k===m?mint:k==='regularized'?gold:k==='truth'?white:'#aec2cd',s=item.scores[k];
 const cells=s?[s[1].toFixed(2)+' px',s[2].toFixed(2)+'°',(100*s[0]).toFixed(2)+'%']:['—','—','—'];
 return '<tr style="color:'+col+'"><td>'+labels[k]+'</td><td>'+f.bends[k].toFixed(2)+'°</td><td>'+cells.join('</td><td>')+'</td></tr>'}).join('')
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play'}
function jump(sign){stop();let best=-Infinity;for(const [name,series] of Object.entries(data))series.forEach((f,i)=>{
 const s=f.designs[art.value].scores,delta=sign*(s[method.value][0]-s.regularized[0]);
 if(delta>best){best=delta;select.value=name;frame.value=i}});draw()}
$('plot').onclick=e=>{stop();frame.value=Math.round((e.offsetX/$('plot').clientWidth*860-70)*14/750);draw()};
$('play').onclick=()=>{if(timer)return stop();$('play').textContent='Pause';timer=setInterval(()=>{frame.value=(+frame.value+1)%15;draw()},215)};
$('best').onclick=()=>jump(1);$('worst').onclick=()=>jump(-1);
for(const el of [frame,method,select,art])el.oninput=draw;
jump(1);
</script>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    build(parser.parse_args().study)
