import numpy as np, pandas as pd, scipy.sparse as sp
D="./data"
tx=pd.read_parquet(f"{D}/tx.parquet",columns=["t_min","s","d","label"]); acc=pd.read_parquet(f"{D}/accounts.parquet")
w=tx[(tx.t_min<5*1440)&(tx.s!=tx.d)]; n=len(acc)
A=sp.coo_matrix((np.ones(len(w)),(w.s,w.d)),shape=(n,n)).tocsr(); A=((A+A.T)>0).astype(np.float32)
pos=np.zeros(n); L=w[w.label==1]; pos[L.s]=1; pos[L.d]=1
deg=np.asarray(A.sum(1)).ravel(); nbpos=A@pos
P=pos==1; N=(pos==0)&(deg>0)
print("pos accts",P.sum(),"mean frac of pos neighbours: pos",(nbpos[P]/deg[P]).mean().round(4),"neg",(nbpos[N]/deg[N]).mean().round(5))
print("share of pos with >=1 pos neighbour",(nbpos[P]>0).mean().round(3),"| neg",(nbpos[N]>0).mean().round(4))
# 2-hop
A2p=A@(A@pos)
print("share with pos within 2 hops: pos",((A2p[P]-deg[P]*0)>0).mean().round(3),"neg",(A2p[N]>0).mean().round(4))
