"""Evaluate the trained v0.3 checkpoint with a bounded verification/recalibration gate."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--model",type=Path,default=ROOT.parent/"learning/runs/model.npz")
parser.add_argument("--episodes",type=int,default=200)
parser.add_argument("--start",type=int,default=70000)
args=parser.parse_args()
if not args.model.is_file():
    parser.error("Missing checkpoint. Train learning/train.py first.")
with np.load(args.model,allow_pickle=False) as c:
    model={key:c[key].tolist() for key in ("mu","scale","ym","ys",*(f"p{i}" for i in range(6)))}
result=json.loads(subprocess.run(["node",str(ROOT/"benchmark.js"),str(args.episodes),str(args.start)],input=json.dumps(model,allow_nan=False),text=True,capture_output=True,check=True).stdout)
result["model_sha256"]=hashlib.sha256(args.model.read_bytes()).hexdigest()
out=ROOT.parent/"learning/runs/verification-results.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
