"""Frozen base, independent specialist candidates, validation-gated promotion."""
import argparse,hashlib,json,os,sys,subprocess
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"continual"))
from run import adapt_numpy,adapt_torch,batches,forward,js as stream_data

def js(mode,n,start,nc,payload=None):
    return json.loads(subprocess.run(["node",str(ROOT/"evaluate.js"),mode,str(n),str(start),str(nc)],
        input=payload,text=True,capture_output=True,check=True).stdout)

def contexts(x):
    return x[...,:24].reshape(*x.shape[:-1],6,4)[...,2:].reshape(*x.shape[:-1],12)

def fit_router(raw_stages):
    # Each set of six experience rows shares one calibration context.
    x=np.concatenate([contexts(np.asarray([r[0] for r in s["rows"]],np.float32)[::6]) for s in raw_stages])
    y=np.concatenate([np.full(len(s["rows"])//6,k) for k,s in enumerate(raw_stages)])
    scale=x.std(0).clip(.005)
    z=x/scale
    dist=((z[:,None,:]-z[None,:,:])**2).sum(-1)
    np.fill_diagonal(dist,np.inf)
    nearest_same=np.min(np.where(y[:,None]==y[None,:],dist,np.inf),axis=1)
    threshold=np.quantile(nearest_same[np.isfinite(nearest_same)],.95)
    return z,y,scale,float(threshold)

def route(raw,router):
    z,y,scale,threshold=router
    q=contexts(raw[:,0,:])/scale
    dist=((q[:,None,:]-z[None,:,:])**2).sum(-1)
    k=min(5,len(z))
    nearest=np.argsort(dist,axis=1)[:,:k]
    labels=y[nearest]
    choice=np.array([np.bincount(row,minlength=4).argmax() for row in labels])
    confidence=(labels==choice[:,None]).sum(-1)>=4
    close=np.min(dist,axis=1)<=threshold
    return np.where(confidence&close& (choice>=2),choice,0)

def accepted(old,new):
    # No condition loses completed tasks on the validation set, and at least one gains.
    return (all(b["solved"]>=a["solved"] and b["verified_solved"]>=a["verified_solved"] and b["failed"]<=a["failed"]
                for a,b in zip(old,new)) and sum(b["solved"] for b in new)>sum(a["solved"] for a in old))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,default=ROOT.parent/"learning/runs/model.npz")
    p.add_argument("--backend",choices=["numpy","torch"],default="numpy")
    p.add_argument("--device",choices=["cpu","mps"],default="mps")
    p.add_argument("--episodes",type=int,default=200)
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--seeds",type=int,nargs="+",default=[73,74,75])
    args=p.parse_args()
    if not 2<=args.episodes<=1000 or args.steps<1:p.error("invalid episode or step count")
    with np.load(args.model,allow_pickle=False) as c:
        mu,scale,ym,ys=(c[k] for k in ["mu","scale","ym","ys"])
        base=[c[f"p{i}"].copy() for i in range(6)]
    source=hashlib.sha256(args.model.read_bytes()).hexdigest()
    stages=stream_data("train",args.episodes)
    router=fit_router(stages)
    # 100 fresh validation scenes per known condition, 120 test scenes per condition
    # including ninth (never used for promotion or training).
    cases=[(100,90000,4),(120,92000,5)]
    # Fetch validation inputs now; holdout inputs after candidate selection.
    val=np.asarray(js("inputs",*cases[0]),np.float32)
    def assess(raw,case,models,active):
        n,start,nc=case
        X=(raw-mu)/scale
        shape=X.shape
        predictions=forward(X.reshape(-1,26),base)[0].reshape(shape[0],8,2)
        routes=route(raw,router)
        chosen=np.zeros(len(routes),int)
        for k in active:
            ids=np.flatnonzero(routes==k)
            if len(ids):
                predictions[ids]=forward(X[ids].reshape(-1,26),models[k])[0].reshape(len(ids),8,2)
                chosen[ids]=k
        result=js("score",*case,payload=json.dumps((predictions*ys+ym).tolist(),allow_nan=False))
        for i,r in enumerate(result):
            r["specialist_routes"]=int(np.count_nonzero(chosen[i*n:(i+1)*n]))
        return result
    records=[]
    out=ROOT.parent/"learning/runs"
    out.mkdir(exist_ok=True)
    for seed in args.seeds:
        base_val=assess(val,cases[0],{},[])
        current=base_val;models={};active=[];decisions=[]
        for k in [2,3]:
            stage=stages[k]
            x=(np.asarray([r[0] for r in stage["rows"]],np.float32)-mu)/scale
            y=(np.asarray([r[1] for r in stage["rows"]],np.float32)-ym)/ys
            batches_=batches(x,y,[],args.steps,seed+k,False)
            models[k]=adapt_numpy(base,batches_) if args.backend=="numpy" else adapt_torch(base,batches_,args.device)
            candidate=assess(val,cases[0],models,[*active,k])
            ok=accepted(current,candidate)
            decisions.append({"specialist":stage["condition"],"accepted":ok,"incumbent":current,"candidate":candidate})
            if ok:active.append(k);current=candidate
            print(f"Seed {seed}, {stage['condition']}: {'promoted' if ok else 'rejected'}",flush=True)
        test=np.asarray(js("inputs",*cases[1]),np.float32)
        baseline=assess(test,cases[1],{},[])
        final=assess(test,cases[1],models,active)
        # Persist only accepted specialist modules and the routing configuration.
        z,y,s,t=router
        pack=dict(mu=mu,scale=scale,ym=ym,ys=ys,router_x=z,router_y=y,router_scale=s,router_threshold=t,accepted=np.array(active,dtype=int),
            **{f"p{i}":v for i,v in enumerate(base)})
        for k in active:pack.update({f"specialist{k}_p{i}":v for i,v in enumerate(models[k])})
        checkpoint=out/f"retention-{seed}.npz"
        np.savez(checkpoint,**pack)
        records.append({"seed":seed,"accepted_specialists":[stages[k]["condition"] for k in active],"decisions":decisions,
            "frozen_test":baseline,"retention_test":final,"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
    result={"backend":args.backend+("-"+args.device if args.backend=="torch" else "-cpu"),
        "source_model_sha256":source,"validation_seeds":[90000,90099],"test_seeds":[92000,92119],"steps_per_specialist":args.steps,
        "train_episodes_per_stage":args.episodes,"records":records}
    assert hashlib.sha256(args.model.read_bytes()).hexdigest()==source
    (out/"retention-results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
