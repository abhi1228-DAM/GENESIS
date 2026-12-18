global.G=require("./engine");
const fs=require('fs'),G=require('./engine'),arm=require('./render'),assert=require('assert');
const html=fs.readFileSync('template.html','utf8').replace('/*ENGINE*/',()=>fs.readFileSync('adaptive.js','utf8')+'\n'+fs.readFileSync('engine.js','utf8')).replace('/*RENDER*/',()=>fs.readFileSync('render.js','utf8'));
fs.writeFileSync('GENESIS.html',html);let s=G.scene(42),r=G.run(s,'active');
console.log(r.mean,r.score,G.run(s,'copy').mean,G.run(s,'learn',0).score);
for(let pt of [...s.src,...s.dst,...G.probes])for(let l of [G.student,G.teacher])assert(G.dist(G.fk(G.ik(pt,l),l)[1],pt)<1e-6);
assert.throws(()=>G.ik([0,999],G.student));assert.deepStrictEqual(G.run(s,'learn',0).movements,G.run(s,'geo').movements);
for(let seed=1;seed<=500;seed++)for(let stress of [false,true]){let scene=G.scene(seed,undefined,stress);for(let n of [0,1,3,6]){let z=G.run(scene,'learn',n);assert(Number.isFinite(z.mean)&&z.cal.length===n);assert(!arm(scene,z,3.3,false,'a').includes('NaN'))}}
fs.writeFileSync('benchmark.json',JSON.stringify(G.benchmark(200,50000),null,2));
function preview(t){return '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="840" viewBox="0 0 960 560"><rect width="960" height="560" fill="#08111e"/><g font-family="DejaVu Sans" fill="white"><text x="25" y="38" font-size="22" font-weight="bold">GENESIS   /   Robot transfer lab</text><text x="935" y="38" text-anchor="end" fill="#99b6ce" font-size="15">SIMULATION     01</text><text x="25" y="77" font-size="17">Teacher   ·   182 + 164 mm</text><text x="490" y="77" font-size="17" fill="#70dfca">Student   ·   158 + 156 mm</text><g transform="translate(20 90)">'+arm(s,r,t,true,'a')+'</g><g transform="translate(490 90)">'+arm(s,r,t,false,'b')+'</g><text x="25" y="539" font-size="16">Task    C → A → B</text><text x="935" y="539" font-size="16" fill="#70dfca" text-anchor="end">Six calibration poses    /    '+r.mean.toFixed(2)+' mm mean endpoint error</text></g></svg>'}
fs.writeFileSync('preview.svg',preview(3.42));console.log('Checks passed')
if(process.argv.includes('--frames'))for(let i=0;i<=72;i++)fs.writeFileSync('/tmp/frames/'+i+'.svg',preview(i/12))
