import sys,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,'./code')
from common import *
from gnn import load_graph, prep_features, sign_features
import torch
tx=pd.read_parquet(f"{D}/tx.parquet",columns=["t_min","s","d"])
Atr=load_graph("train",tr,tx); Ate=load_graph("test",te,tx)
a,b=prep_features(tr,te,FEATS); Str=sign_features(a,*Atr).numpy(); Ste=sign_features(b,*Ate).numpy()
deg0=(tr.deg.values==0); print("train accts with no non-self edge:",deg0.mean().round(3),"pos among them",ytr[deg0].sum())
excl0=tr.acct_idx.values[ytr==1]; pos0=np.flatnonzero(ytr==1); neg0=np.flatnonzero(ytr==0)
for name,(A,B) in {"1hop":(Xtr,Xte),"SIGN2hop":(Str,Ste)}.items():
  rng=np.random.default_rng(0); sc=np.zeros(len(B))
  for k in range(5):
    ib=np.concatenate([pos0,rng.choice(neg0,20*len(pos0),replace=False)]); sc+=fit_predict(A[ib],ytr[ib],B,k,balanced=False)/5
  print(name,"OracleBag",{k:round(v,4) for k,v in evaluate(sc,excl0)["all"].items()},flush=True)
  for d,c in [(1,0.1),(0,0.01)]:
    s,lab,rng,_=scenario(d,c,0); U=np.flatnonzero(s==0); sc=np.zeros(len(B))
    for k in range(5):
      ib=np.concatenate([lab,rng.choice(U,max(20*len(lab),20000),replace=False)]); sc+=fit_predict(A[ib],s[ib],B,k,balanced=False)/5
    print(name,f"BaggingPU d={d} c={c}",{k:round(v,4) for k,v in evaluate(sc,tr.acct_idx.values[lab])["all"].items()},flush=True)
