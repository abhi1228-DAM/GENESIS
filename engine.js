'use strict';
const G=(()=>{
const {cos,sin,atan2,acos,hypot}=Math,base=[225,354],teacher=[182,164],student=[158,156];
function rand(seed){let s=seed;return ()=>((s=(Math.imul(1664525,s)+1013904223)>>>0)+.5)/2**32}
function fk(q,L){let [a,b]=q,e=[base[0]+L[0]*cos(a),base[1]+L[0]*sin(a)];return [e,[e[0]+L[1]*cos(a+b),e[1]+L[1]*sin(a+b)]]}
function ik([X,Y],[l,r]){let x=X-base[0],y=Y-base[1],v=(x*x+y*y-l*l-r*r)/(2*l*r);if(Math.abs(v)>1)throw Error('unreachable');let b=acos(v);return [atan2(y,x)-atan2(r*sin(b),l+r*cos(b)),b]}
const dist=(a,b)=>hypot(...a.map((v,i)=>v-b[i]));
function scene(seed,order=[2,0,1],stress=false){
 let u=rand(seed),j=()=>16*(u()-.5),src=[106,176,246].map(y=>[98+j(),y+j()]),dst=[106,176,246].map(y=>[352+j(),y+j()]);
 let swap=[0,1,2];for(let i=2;i>0;i--){let k=Math.floor(u()*(i+1));[swap[i],swap[k]]=[swap[k],swap[i]]}
 let targets=order.map((id,i)=>[src[swap.indexOf(id)],dst[i]]);let scale=.1+.95*u();let coeff=[.085+.04*u(),-.09+.04*u(),.10+.03*u(),-.12+.04*u(),.05*u(),.08+.04*u()].map(x=>x*scale);
 function plant([a,b]){let z=stress ? .02+.10*scale : 0;return [a+coeff[0]+coeff[1]*sin(a)+coeff[2]*cos(b)+z*sin((stress===2?3:5)*a),b+coeff[3]+coeff[4]*sin(a)+coeff[5]*cos(b)+z*cos((stress===2?3:5)*b)]}
 return {seed,order,src,dst,swap,targets,plant,stress}
}
// Recursive least squares on measured joint residuals, shared feature covariance.
function model(){
 let W=[[0,0,0],[0,0,0]],P=[[1000,0,0],[0,1000,0],[0,0,1000]];
 let phi=([a,b])=>[1,sin(a),cos(b)],dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
 function learn(q,obs){let x=phi(q),v=P.map(row=>dot(row,x)),g=v.map(t=>t/(1+dot(x,v)));
 W=W.map((row,i)=>row.map((w,j)=>w+g[j]*(obs[i]-q[i]-dot(row,x))));
 P=P.map((row,i)=>row.map((p,j)=>p-g[i]*v[j]))}
 function inverse(t){let q=t;for(let k=0;k<6;k++)q=W.map((w,i)=>t[i]-dot(w,phi(q)));return q}
 return {learn,inverse,weights:()=>W}
}
const probes=[[148,119],[327,244],[69,202],[307,95],[190,230],[368,175]]
function run(s,mode,n=6){
 let bias=[0,0],m=['active','fixed'].includes(mode)?(typeof require==='function'?require('./adaptive'):adaptiveModel)():model(),u=rand(s.seed+785),cal=[];
 const goals=s.targets.flat().map(pt=>ik(pt,student));
 const pool=[];
 for(let x=90;x<=360;x+=45)for(let y=105;y<=255;y+=30)pool.push(ik([x,y],student));
 if(!['copy','geo'].includes(mode))for(let i=0;i<Math.min(n,6);i++){
 let q=mode==='active'?m.select(pool,goals):ik(probes[i],student),pos=fk(s.plant(q),student)[1].map(x=>x+3*(u()-.5));let measured=ik(pos,student);m.learn(q,measured);bias=bias.map((x,i)=>x+(measured[i]-q[i])/n);cal.push({command:q,observed:pos})}
 let movements=s.targets.map((pair,i)=>pair.map(pt=>{
 let tq=ik(pt,teacher),goal=ik(fk(tq,teacher)[1],student),cmd=mode==='copy'?tq:mode==='geo'?goal:mode==='bias'?goal.map((x,i)=>x-bias[i]):m.inverse(goal),q=s.plant(cmd),pos=fk(q,student)[1];return {pt,tq,cmd,q,pos,error:dist(pt,pos)}
 }));
 let errors=movements.flat().map(x=>x.error),success=movements.map(pair=>pair.every(v=>v.error<=10));
 return {mode,cal,bias,weights:m.weights(),movements,success,score:success.filter(Boolean).length,mean:errors.reduce((x,y)=>x+y)/6}
}
function benchmark(n=200,start=10000){let out=[];for(let stress of [false,true,2])for(let mode of ['copy','geo','bias','learn','fixed','active']){
 let solved=0,blocks=0,error=0;for(let i=0;i<n;i++){let r=run(scene(start+i,[[2,0,1],[1,2,0],[0,1,2]][i%3],stress),mode);solved+=Number(r.score===3);blocks+=r.score;error+=r.mean}
 out.push({stress,mode,trials:n,solved,blocks,meanError:+(error/n).toFixed(3)})}return out}
return {scene,run,benchmark,teacher,student,fk,ik,base,dist,probes}
})();
if(typeof module!=='undefined')module.exports=G;
