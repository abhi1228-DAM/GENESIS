"""Create an offline interactive report from your own benchmark JSON."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent.parent/"learning/runs"
data=json.loads((ROOT/"continual-results.json").read_text())
payload=json.dumps(data,allow_nan=False).replace("<","\\u003c")
html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>GENESIS · Continual learning</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0d1420;color:#e4edf8;font:15px system-ui;line-height:1.6}main{max-width:980px;margin:auto;padding:36px 22px}h1{font-size:clamp(26px,5vw,43px);line-height:1.1;margin:12px 0}p{color:#a9b7ca}header{border-bottom:1px solid #314052;padding-bottom:20px}label{font-weight:600;display:block}select{color:inherit;background:#1c293b;padding:10px;border:1px solid #526177;border-radius:8px;width:100%;margin-top:4px}.controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;margin:24px 0}.group{margin:22px 0}h3{margin:0;font-size:16px}.barrow{display:grid;grid-template-columns:95px 1fr 80px;gap:12px;align-items:center;margin:5px 0}.track{background:#233246;border-radius:4px;height:14px;overflow:hidden}.fill{height:100%;border-radius:4px}.v{font-variant-numeric:tabular-nums;text-align:right}footer{border-top:1px solid #314052;margin-top:30px;padding-top:15px;font-size:13px;color:#a9b7ca}
</style><main><header><small>GENESIS / Research results</small><h1>Continual learning</h1><p id="meta"></p></header><div class="controls"><label>Learning stage<select id="stage"></select></label><label>Metric<select id="metric"><option value="solved">All-endpoints task success (%)</option><option value="mean_error_mm">Mean endpoint error (mm)</option></select></label></div><div id="bars" aria-live="polite"></div><footer>Simulation only. Replay uses a bounded memory of past measurements. The ninth-harmonic condition is held out. This exploratory test is not a safety validation.</footer></main>
<script id="data" type="application/json">'''+payload+'''</script><script>
const data=JSON.parse(document.querySelector('#data').textContent),stage=document.querySelector('#stage'),metric=document.querySelector('#metric'),bars=document.querySelector('#bars');
const names={frozen:'Frozen',sequential:'Sequential',replay:'Replay'},colors={frozen:'#7890a8',sequential:'#ed9b55',replay:'#50cbbb'};
document.querySelector('#meta').textContent=data.backend+' · '+data.eval_episodes_per_condition+' evaluation tasks per condition · '+data.steps_per_stage+' updates per stage';
data.records.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.stage;stage.append(o)});stage.value=data.records.length-1;
function render(){const r=data.records[Number(stage.value)],m=metric.value;bars.replaceChildren();const keys=Object.keys(names);const val=q=>m==='solved'?100*q.solved/q.tasks:q[m];const max=m==='solved'?100:Math.max(1,...keys.flatMap(k=>r[k].map(val)));
r.frozen.forEach((condition,i)=>{const g=document.createElement('section');g.className='group';const h=document.createElement('h3');h.textContent=condition.condition;g.append(h);
keys.forEach(k=>{const v=val(r[k][i]),row=document.createElement('div');row.className='barrow';const label=document.createElement('span');label.textContent=names[k];const track=document.createElement('div');track.className='track';const fill=document.createElement('div');fill.className='fill';fill.style.width=(100*v/max)+'%';fill.style.background=colors[k];track.append(fill);const n=document.createElement('span');n.className='v';n.textContent=v.toFixed(1)+(m==='solved'?'%':' mm');row.append(label,track,n);g.append(row)});bars.append(g)})}
stage.onchange=metric.onchange=render;render();
</script></html>'''
out=ROOT/"continual-report.html"
out.write_text(html,encoding="utf-8")
print(out)
