"""Train a contextual neural inverse model on simulated calibration episodes."""
import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs"

def js(command, *args, payload=None):
    return json.loads(subprocess.run(
        ["node", str(ROOT / "dataset.js"), command, *map(str,args)],
        input=payload, capture_output=True, text=True, check=True
    ).stdout)

def forward(x, params):
    w1,b1,w2,b2,w3,b3=params
    h1=np.tanh(x@w1+b1)
    h2=np.tanh(h1@w2+b2)
    return h2@w3+b3,h1,h2

def train_numpy(x,y,epochs,seed):
    rng=np.random.default_rng(seed)
    sizes=[x.shape[1],96,64,2]
    p=[]
    for a,b in zip(sizes,sizes[1:]):
        p.extend([rng.normal(0,np.sqrt(2/(a+b)),(a,b)).astype(np.float32),np.zeros(b,np.float32)])
    m=[np.zeros_like(v) for v in p]; v=[np.zeros_like(v) for v in p]
    t=0
    for epoch in range(epochs):
        for ids in np.array_split(rng.permutation(len(x)), max(1,(len(x)+127)//128)):
            a,b=x[ids],y[ids]
            pred,h1,h2=forward(a,p)
            d=(pred-b)*(2/pred.size)
            d2=(d@p[4].T)*(1-h2*h2)
            d1=(d2@p[2].T)*(1-h1*h1)
            grads=[a.T@d1,d1.sum(0),h1.T@d2,d2.sum(0),h2.T@d,d.sum(0)]
            t+=1
            for j,g in enumerate(grads):
                m[j]=.9*m[j]+.1*g; v[j]=.999*v[j]+.001*g*g
                p[j]-=.001*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        if epoch==0 or (epoch+1)%20==0 or epoch+1==epochs:
            print(f"epoch {epoch+1}: normalized training MSE {np.mean((forward(x,p)[0]-y)**2):.6f}",flush=True)
    return p,"numpy-cpu"

def train_torch(x,y,epochs,seed,device):
    import torch
    torch.manual_seed(seed)
    if device=="auto":
        device="mps" if torch.backends.mps.is_available() else "cpu"
    model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],96),torch.nn.Tanh(),
        torch.nn.Linear(96,64),torch.nn.Tanh(),torch.nn.Linear(64,2)).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    xx=torch.from_numpy(x).to(device); yy=torch.from_numpy(y).to(device)
    rng=np.random.default_rng(seed)
    for epoch in range(epochs):
        for ids in np.array_split(rng.permutation(len(x)),max(1,(len(x)+127)//128)):
            idx=torch.as_tensor(ids,device=device)
            loss=torch.nn.functional.mse_loss(model(xx[idx]),yy[idx])
            opt.zero_grad();loss.backward();opt.step()
        if epoch==0 or (epoch+1)%20==0 or epoch+1==epochs:
            with torch.no_grad(): mse=torch.nn.functional.mse_loss(model(xx),yy).item()
            print(f"epoch {epoch+1}: normalized training MSE {mse:.6f}",flush=True)
    p=[]
    for layer in [model[0],model[2],model[4]]:
        p.extend([layer.weight.detach().cpu().numpy().T.copy(),layer.bias.detach().cpu().numpy().copy()])
    return p,f"torch-{device}"

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--episodes",type=int,default=1200)
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--backend",choices=["numpy","torch"],default="torch")
    parser.add_argument("--device",choices=["auto","cpu","mps"],default="auto")
    args=parser.parse_args()
    if args.epochs<1: parser.error("epochs must be positive")
    raw=js("data",args.episodes)
    x=np.array([r[0] for r in raw["train"]],np.float32)
    y=np.array([r[1] for r in raw["train"]],np.float32)
    test=np.array(raw["test"],np.float32)
    mu=x.mean(0); scale=x.std(0).clip(1e-6)
    ym=y.mean(0); ys=y.std(0).clip(1e-6)
    x=(x-mu)/scale; y=(y-ym)/ys
    if args.backend=="torch":
        p,backend=train_torch(x,y,args.epochs,args.seed,args.device)
    else:
        p,backend=train_numpy(x,y,args.epochs,args.seed)
    OUT.mkdir(exist_ok=True)
    np.savez(OUT/"model.npz",mu=mu,scale=scale,ym=ym,ys=ys,**{f"p{i}":a for i,a in enumerate(p)})
    with np.load(OUT/"model.npz",allow_pickle=False) as checkpoint:
        pred=forward((test-checkpoint["mu"])/checkpoint["scale"],[checkpoint[f"p{i}"] for i in range(6)])[0]*checkpoint["ys"]+checkpoint["ym"]
    results=js("evaluate",payload=json.dumps(pred.tolist()))
    report={"backend":backend,"training_episodes":args.episodes,"epochs":args.epochs,"seed":args.seed,
        "train_seeds":[100000,100000+args.episodes-1],"test_seeds":[50000,50199],"results":results}
    (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
