"""Write a self-contained frame player for the fitted arm and attachment direction."""

from base64 import b64encode
from io import BytesIO
import json
from PIL import Image
from report_skeleton import FITS, ROOT, Surface, project_joints, source, read, trial, digest


def silhouette(path):
    buf = BytesIO()
    with Image.open(path) as im:
        im.getchannel("A").save(buf, format="PNG")
    return b64encode(buf.getvalue()).decode()


def build():
    dest = ROOT / "fresh-test"
    report = read(dest / "comparison.json")
    saved = read(dest / "predictions.json")
    if (
        digest(dest / "predictions.json") != report["prediction_sha256"]
        or digest(dest / "frames.json") != report["frames_sha256"]
        or digest(ROOT / "tracks.json") != saved["policy"]["tracks"]
    ):
        raise ValueError("Inconsistent frozen review inputs")
    rows = {r["folder"]: r for r in read(dest / "frames.json")}
    records = saved["records"]
    data = {}
    surface = Surface()
    for name, clip in read(ROOT / "tracks.json")["clips"].items():
        joints = {m: project_joints(surface, clip, m).round(3).tolist() for m in FITS}
        data[name] = [
            dict(
                mask=silhouette(source(False) / f"{name}-{i}/base.png"),
                joints={m: v[i] for m, v in joints.items()},
                designs={},
            )
            for i in range(len(joints["skeleton"]))
        ]
    manifest = trial.palm_radial.OUTPUT / "fresh/frames.json"
    if digest(manifest) != saved["policy"]["test_manifest"]:
        raise ValueError("Changed targets")
    for row in read(manifest)["frames"]:
        if row["reference"]:
            continue
        key = row["folder"]
        name, i = key.rsplit("/", 1)[0].rsplit("-", 1)
        frame = data[name][int(i)]
        frame["arm"] = row["landmarks"][:3]
        part = row["parts"][0]
        frame["designs"][row["category"]] = dict(
            target=part["origin"][:2] + part["axes"][0][:2],
            poses=records[key]["poses"],
            scores={m: rows[key][m] for m in ("geometry", *FITS)},
        )
    (ROOT / "review.html").write_text(PAGE.replace("PAYLOAD", json.dumps(data, separators=(",", ":"))))


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Arm reconstruction · Hook and sweep</title>
<style>
*{box-sizing:border-box}body{margin:2em auto;padding:0 20px;max-width:1060px;background:#10171d;color:#eef6fa;font:16px/1.5 system-ui}
h1{font-size:clamp(23px,4vw,36px);letter-spacing:-.03em;margin:.2em 0}p{color:#b0c1cc;margin:.6em 0}
button,select{background:#1b2b35;color:inherit;font:inherit;border:1px solid #536571;border-radius:6px;padding:.35em .6em;cursor:pointer}
nav,section{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:15px 0}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr))}
canvas{width:100%;display:block;border-radius:10px;background:#060c11}
input{flex:1;accent-color:#69e0d1}small{color:#9baebb;letter-spacing:.1em}output,b{font-variant-numeric:tabular-nums}
a{color:#74e4d3}#metrics{font-size:15px}article{min-width:0}output{min-width:98px}
</style>
<small>MAKEHUMAN &nbsp; / &nbsp; 48 CLIPS</small>
<h1>Where did the hand go?</h1>
<p>Inspect the arm over the input silhouette and compare each grip and projected axis at the hand.
The white dashed line shows the known Blender target for evaluation.</p>
<nav><select id="clip" aria-label="Clip"></select>
<select id="method" aria-label="Fit"><option value="regularized">Wrist constraint</option>
<option value="skeleton">Joint sequence</option><option value="independent">Single frame</option></select>
<select id="art" aria-label="Design"><option value="sword">Sword</option><option value="axe">Axe</option></select>
<button id="failure">Show a miss</button><button id="win">Show a recovery</button></nav>
<section><article><canvas width="576" height="576" id="full"></canvas></article>
<article><canvas width="576" height="576" id="closeup"></canvas></article></section>
<nav><button id="play">Play</button><input id="frame" aria-label="Frame" type="range" min="0" max="14" value="4"><output id="count"></output></nav>
<div id="metrics"></div>
<p>Dots mark the grip. Lines show the attachment axis. IoU measures visible equipment pixels.
<a href="equipment-regularized.html">Inspect the actual equipment masks for the wrist constraint</a>.</p>
<script>
const data=PAYLOAD, $=id=>document.getElementById(id), select=$('clip'), frame=$('frame');
const gold='#ffad52', mint='#5cebd0', white='#f6fbff';
for (const name of Object.keys(data)) select.add(new Option(name,name));
let token=0, timer;
function line(c,points,color,w,dashed=false){
 c.strokeStyle=c.fillStyle=color;c.lineWidth=w;c.lineCap='round';c.setLineDash(dashed?[w*2,w*2]:[]);
 c.beginPath();for(const p of points)c.lineTo(...p);c.stroke();c.setLineDash([]);
 for (const p of points){c.beginPath();c.arc(...p,w*1.35,0,Math.PI*2);c.fill()}
}
function draw(){
 const t=++token,i=+frame.value,m=$('method').value,f=data[select.value][i],d=f.designs[$('art').value];
 $('count').value='Frame '+(i+1)+' / 15';
 $('metrics').innerHTML=[['geometry',gold,'Geometry'],[m,mint,$('method').selectedOptions[0].text]].map(([k,color,label])=>{
 const s=d.scores[k];return '<div style="color:'+color+'"><b>'+label+'</b> &nbsp; '+(100*s.visible).toFixed(2)+'% IoU &nbsp; · &nbsp; '+s.grip_px.toFixed(2)+' px grip error &nbsp; · &nbsp; '+s.degrees.toFixed(2)+'° direction error</div>'}).join('');
 const img=new Image();
 img.onload=()=>{if(token!==t)return;
 for(const [id,z] of [['full',1],['closeup',3]]){
  const c=$(id).getContext('2d'),[x,y]=d.target;
  c.setTransform(z,0,0,z,z===1?0:288-z*x,z===1?0:288-z*y);
  c.fillStyle='#080e14';c.fillRect(-576,-576,1728,1728);
  c.globalAlpha=.35;c.drawImage(img,0,0);c.globalAlpha=1;
  const j=f.joints[m];
  for(const path of [[3,2,1,0,4,5],[0,6,7],[0,8,9]])line(c,path.map(k=>j[k]),'#72aabf',2/z);
  line(c,j.slice(1,4),mint,2.4/z);
  line(c,f.arm,white,1.3/z,true);
  for(const [[a,b,u,v],color,w] of [[d.poses.geometry,gold,4],[d.poses[m],mint,3],[d.target,white,1.6]])
    line(c,[[a,b],[a+u,b+v]],color,w/z,color===white);
 }};
 img.src='data:image/png;base64,'+f.mask;
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play'}
$('play').onclick=()=>{if(timer)return stop();$('play').textContent='Pause';
 timer=setInterval(()=>{frame.value=(+frame.value+1)%15;draw()},180)};
function jump(name,i){stop();select.value=name;frame.value=i;$('method').value='regularized';$('art').value='sword';draw()}
$('failure').onclick=()=>jump('fresh-2/diagonal/hookreverse',3);
$('win').onclick=()=>jump('fresh-3/front/hookcontinue',4);
for(const el of [select,frame,$('art'),$('method')])el.oninput=draw;
$('win').click();
</script>"""

if __name__ == "__main__":
    build()
