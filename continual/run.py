"""Compare sequential neural adaptation against bounded experience replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"learning"))
from train import forward

def js(mode,n,start=83000,payload=None):
    return json.loads(subprocess.run(["node",str(ROOT/"data.js"),mode,str(n),str(start)],
        input=payload,capture_output=True,text=True,check=True).stdout)

def batches(x,y,memory,steps,seed,replay):
    rng=np.random.default_rng(seed)
    for _ in range(steps):
        if replay and memory:
            ids=rng.integers(len(x),size=32)
            # Balanced replay across previously seen stages, with replacement.
            old=[memory[int(rng.integers(len(memory)))] for _ in range(32)]
            past=[(a[int(j)],b[int(j)]) for a,b in old for j in [rng.integers(len(a))]]
            a=np.concatenate((x[ids],np.stack([z[0] for z in past])))
            b=np.concatenate((y[ids],np.stack([z[1] for z in past])))
        else:
            ids=rng.integers(len(x),size=64);a,b=x[ids],y[ids]
        yield a,b

def adapt_numpy(params,stream):
    p=[v.copy() for v in params]
    m=[np.zeros_like(v) for v in p]; v=[np.zeros_like(z) for z in p]
    for t,(x,y) in enumerate(stream,1):
        pred,h1,h2=forward(x,p);d=2*(pred-y)/pred.size
        d2=(d@p[4].T)*(1-h2*h2);d1=(d2@p[2].T)*(1-h1*h1)
        for j,g in enumerate([x.T@d1,d1.sum(0),h1.T@d2,d2.sum(0),h2.T@d,d.sum(0)]):
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            p[j]-=.0005*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return p

def adapt_torch(params,stream,device):
    import torch
    layers=torch.nn.Sequential(torch.nn.Linear(26,96),torch.nn.Tanh(),torch.nn.Linear(96,64),torch.nn.Tanh(),torch.nn.Linear(64,2)).to(device)
    with torch.no_grad():
        for i,layer in enumerate([layers[0],layers[2],layers[4]]):
            layer.weight.copy_(torch.from_numpy(params[2*i].T.copy()).to(device));layer.bias.copy_(torch.from_numpy(params[2*i+1]).to(device))
    opt=torch.optim.Adam(layers.parameters(),lr=.0005)
    for x,y in stream:
        pred=layers(torch.from_numpy(x).to(device))
        loss=torch.nn.functional.mse_loss(pred,torch.from_numpy(y).to(device))
        opt.zero_grad();loss.backward();opt.step()
    out=[]
    for layer in [layers[0],layers[2],layers[4]]:
        out.extend([layer.weight.detach().cpu().numpy().T.copy(),layer.bias.detach().cpu().numpy().copy()])
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,default=ROOT.parent/"learning/runs/model.npz")
    p.add_argument("--backend",choices=["numpy","torch"],default="numpy")
    p.add_argument("--device",choices=["cpu","mps"],default="mps")
    p.add_argument("--episodes",type=int,default=200)
    p.add_argument("--eval-episodes",type=int,default=120)
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--seed",type=int,default=73)
    args=p.parse_args()
    if min(args.episodes,args.eval_episodes,args.steps)<1: p.error("positive counts required")
    if not args.model.is_file():p.error("Train learning/train.py first")
    with np.load(args.model,allow_pickle=False) as c:
        mu,scale,ym,ys=(c[k] for k in ["mu","scale","ym","ys"])
        initial=[c[f"p{i}"].copy() for i in range(6)]
    test=(np.asarray(js("inputs",args.eval_episodes),np.float32)-mu)/scale
    def evaluate(model):
        pred=forward(test,model)[0]*ys+ym
        return js("score",args.eval_episodes,payload=json.dumps(pred.tolist(),allow_nan=False))
    def update(params,stream):
        return adapt_numpy(params,stream) if args.backend=="numpy" else adapt_torch(params,stream,args.device)
    records=[{"stage":"initial","frozen":evaluate(initial),"sequential":evaluate(initial),"replay":evaluate(initial)}]
    seq=[z.copy() for z in initial];replay=[z.copy() for z in initial];memory=[]
    for k,stage in enumerate(js("train",args.episodes)):
        x=(np.asarray([r[0] for r in stage["rows"]],np.float32)-mu)/scale
        y=(np.asarray([r[1] for r in stage["rows"]],np.float32)-ym)/ys
        seq=update(seq,batches(x,y,[],args.steps,args.seed+k,False))
        replay=update(replay,batches(x,y,memory,args.steps,args.seed+k,True))
        ids=np.random.default_rng(args.seed+100+k).choice(len(x),min(256,len(x)),replace=False)
        memory.append((x[ids].copy(),y[ids].copy()))
        record={"stage":stage["condition"],"memory_examples":sum(len(a) for a,b in memory),
            "frozen":records[0]["frozen"],"sequential":evaluate(seq),"replay":evaluate(replay)}
        records.append(record)
        print(f"Stage {stage['condition']}: sequential {sum(r['solved'] for r in record['sequential'])}, replay {sum(r['solved'] for r in record['replay'])}",flush=True)
    out=ROOT.parent/"learning/runs"
    out.mkdir(exist_ok=True)
    for name,params in [("continual-sequential",seq),("continual-replay",replay)]:
        np.savez(out/(name+".npz"),mu=mu,scale=scale,ym=ym,ys=ys,**{f"p{i}":a for i,a in enumerate(params)})
    result={"backend":args.backend+("-"+args.device if args.backend=="torch" else "-cpu"),
        "source_model_sha256":hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "seed":args.seed,"train_episodes_per_stage":args.episodes,"eval_episodes_per_condition":args.eval_episodes,
        "eval_seeds":[83000,83000+args.eval_episodes-1],"steps_per_stage":args.steps,"batch_size":64,
        "replay_examples_per_stage_max":256,"records":records}
    (out/"continual-results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
