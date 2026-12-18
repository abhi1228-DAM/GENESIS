// Task-weighted experimental design. The planner only sees desired poses,
// its previous observations and the current inverse model.
function adaptiveModel() {
  const features = ([a,b]) => [1, Math.sin(a), Math.cos(b), Math.sin(5*a), Math.cos(5*b)];
  const dot = (a,b) => a.reduce((s,x,i) => s+x*b[i],0);
  const zeros = () => Array(5).fill(0);
  let weights = [zeros(),zeros()];
  let covariance = zeros().map((_,i) => zeros().map((_,j) => i===j ? 400 : 0));
  const project = x => covariance.map(row => dot(row,x));
  function inverse(goal) {
    let q = goal;
    for(let i=0; i<16; i++) {
      const x = features(q);
      q = weights.map((row,j) => goal[j]-dot(row,x));
    }
    return q;
  }
  function learn(q, measured) {
    const x = features(q), v = project(x);
    const gain = v.map(z => z/(1+dot(v,x)));
    weights = weights.map((row,i) => {
      const error = measured[i]-q[i]-dot(row,x);
      return row.map((w,j) => w+gain[j]*error);
    });
    covariance = covariance.map((row,i) => row.map((z,j) => z-gain[i]*v[j]));
  }
  function select(candidates, goals) {
    const task = goals.map(g => features(inverse(g)));
    let best = -Infinity, index = -1;
    candidates.forEach((q,i) => {
      const x = features(q), v = project(x);
      const reduction = task.reduce((s,t) => s+dot(t,v)**2,0)/(1+dot(x,v));
      if(reduction > best) { best = reduction; index = i; }
    });
    return candidates.splice(index,1)[0];
  }
  return {learn,inverse,select,weights:()=>weights};
}
if(typeof module!=='undefined') module.exports=adaptiveModel;
