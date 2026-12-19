'use strict';
// Simulation only: models receive observations, never hidden plant coefficients.
const G=require('../engine');
const fs=require('fs');
const ORDERS=[[2,0,1],[1,2,0],[0,1,2]];
const CONDITIONS=['standard','fifth','third','seventh'];
const VERIFY=[[115,145],[345,225]];
const EXTRA=[[100,125],[350,125],[125,265],[300,265],[220,110],[250,230]];
const RECHECK=[[155,155],[330,205]];
const LIMIT=5; // predeclared maximum measured verification error (simulated mm)
function scene(seed,condition,order){
  const s=G.scene(seed,order,condition==='fifth'?true:condition==='third'?2:false);
  if(condition==='seventh'){
    const original=s.plant;
    s.plant=q=>original(q).map((v,i)=>v+.075*(i?Math.cos(7*q[1]):Math.sin(7*q[0])));
  }
  return s;
}
function predictor(m){
  const n=26, dims=[96,64,2];
  const keys=['mu','scale','ym','ys','p0','p1','p2','p3','p4','p5'];
  if(keys.some(k=>!Array.isArray(m[k]))||m.mu.length!==n||m.scale.length!==n||m.ym.length!==2||m.ys.length!==2)throw Error('Invalid checkpoint');
  for(let i=0;i<3;i++){
    const inSize=i?dims[i-1]:n;
    if(m['p'+(2*i)].length!==inSize||m['p'+(2*i)].some(row=>row.length!==dims[i])||m['p'+(2*i+1)].length!==dims[i])throw Error('Wrong network dimensions');
  }
  return (context,goal)=>{
    let x=[...context,...goal].map((v,i)=>(v-m.mu[i])/m.scale[i]);
    for(let i=0;i<3;i++){
      const w=m['p'+(2*i)],b=m['p'+(2*i+1)];
      x=b.map((bias,j)=>x.reduce((a,v,k)=>a+v*w[k][j],bias)).map(v=>i<2?Math.tanh(v):v);
    }
    const q=goal.map((v,i)=>v+x[i]*m.ys[i]+m.ym[i]);
    if(!q.every(Number.isFinite))throw Error('Non-finite prediction');
    return q;
  };
}
function rng(seed){let s=seed>>>0;return ()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)+.5)/4294967296}
function features([a,b]){return [1,Math.sin(a),Math.cos(b),Math.sin(3*a),Math.cos(3*b),Math.sin(5*a),Math.cos(5*b)]}
function dot(a,b){return a.reduce((sum,v,i)=>sum+v*b[i],0)}
function solve(A,b){
  const a=A.map((row,i)=>[...row,b[i]]),n=b.length;
  for(let i=0;i<n;i++){
    let k=i;
    for(let j=i+1;j<n;j++)if(Math.abs(a[j][i])>Math.abs(a[k][i]))k=j;
    [a[i],a[k]]=[a[k],a[i]];
    const d=a[i][i];if(Math.abs(d)<1e-12)throw Error('Singular fit');
    a[i]=a[i].map(v=>v/d);
    for(let j=0;j<n;j++)if(j!==i){const f=a[j][i];a[j]=a[j].map((v,l)=>v-f*a[i][l]);}
  }
  return a.map(row=>row[n]);
}
function recalibrate(observations){
  const p=7,A=Array.from({length:p},(_,i)=>Array.from({length:p},(_,j)=>i===j?.015:0)),rhs=[Array(p).fill(0),Array(p).fill(0)];
  for(const {command,observed} of observations){
    const x=features(command),q=G.ik(observed,G.student);
    for(let i=0;i<p;i++){
      for(let j=0;j<p;j++)A[i][j]+=x[i]*x[j];
      for(let k=0;k<2;k++)rhs[k][i]+=x[i]*(q[k]-command[k]);
    }
  }
  const w=rhs.map(y=>solve(A,y));
  return goal=>{let q=[...goal];for(let i=0;i<24;i++)q=goal.map((v,k)=>v-dot(w[k],features(q)));return q};
}
function run(seed,condition,predict,order){
  const s=scene(seed,condition,order),fixed=G.run(s,'fixed');
  const context=fixed.cal.flatMap(({command,observed})=>[...command,...G.ik(observed,G.student).map((v,i)=>v-command[i])]);
  const noise=rng(seed^0x9e3779b9);
  const actual=q=>G.fk(s.plant(q),G.student)[1];
  const measure=q=>actual(q).map(v=>v+3*(noise()-.5));
  const neural=goal=>predict(context,goal);
  const observe=(points,model)=>points.map(pt=>{const command=model(G.ik(pt,G.student));return {command,observed:measure(command)}});
  const goals=s.targets.flat();
  const taskErrors=model=>goals.map(pt=>G.dist(pt,actual(model(G.ik(pt,G.student)))));
  const verify=(points,model)=>observe(points,model).map((r,i)=>G.dist(r.observed,points[i]));
  const first=verify(VERIFY,neural);
  let route='neural',verification=first,selected=neural,probes=8;
  if(first.some(e=>e>LIMIT)){
    route='recalibrated';
    const extra=observe(EXTRA,q=>q);
    selected=recalibrate([...fixed.cal,...extra]);
    verification=verify(RECHECK,selected);
    probes=16;
    if(verification.some(e=>e>LIMIT))route='abstain';
  }
  // Score simulator truth only after the decision; no task-error feedback into the gate.
  const unguarded=taskErrors(neural);
  const executed=route!=='abstain';
  const final=executed?taskErrors(selected):null;
  return {route,probes,first,verification,unguarded,final,executed};
}
function benchmark(predict,n=200,start=70000){
  return CONDITIONS.map(condition=>{
    const result={condition,tasks:n,baseline_solved:0,baseline_failed:0,executed:0,solved:0,failed:0,abstained:0,recalibrated:0,initial_rejected:0,initial_false_rejection:0,initial_missed_failure:0,unnecessary_abstention:0,mean_probes:0,executed_mean_error_mm:0};
    for(let i=0;i<n;i++){
      const r=run(start+i,condition,predict,ORDERS[i%3]),good=r.unguarded.every(e=>e<=10);
      result.baseline_solved+=Number(good);result.baseline_failed+=Number(!good);
      const rejected=r.first.some(e=>e>LIMIT);
      result.initial_rejected+=Number(rejected);
      result.initial_false_rejection+=Number(rejected&&good);
      result.initial_missed_failure+=Number(!rejected&&!good);
      result.mean_probes+=r.probes/n;
      if(r.route==='recalibrated')result.recalibrated++;
      if(!r.executed){result.abstained++;result.unnecessary_abstention+=Number(good);continue;}
      result.executed++;
      const success=r.final.every(e=>e<=10);
      result.solved+=Number(success);result.failed+=Number(!success);
      result.executed_mean_error_mm+=r.final.reduce((a,b)=>a+b,0)/6;
    }
    result.executed_mean_error_mm=result.executed?result.executed_mean_error_mm/result.executed:null;
    return result;
  });
}
if(require.main===module){
  const m=JSON.parse(fs.readFileSync(0,'utf8'));
  const n=Number(process.argv[2]||200),start=Number(process.argv[3]||70000);
  if(!Number.isInteger(n)||n<1||n>10000||!Number.isSafeInteger(start)||start<0)throw Error('Invalid benchmark parameters');
  console.log(JSON.stringify({threshold_mm:LIMIT,seed_start:start,seed_end:start+n-1,results:benchmark(predictor(m),n,start)},null,2));
}
module.exports={predictor,run,benchmark};
