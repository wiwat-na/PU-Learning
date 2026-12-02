import sys, warnings, time; warnings.filterwarnings("ignore"); sys.path.insert(0,'./code')
from common import *
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.decomposition import PCA
import umap
Xq=QuantileTransformer(n_quantiles=200,subsample=200000,random_state=0).fit_transform(np.nan_to_num(Xtr,nan=-1))
rng=np.random.default_rng(0)
idx=np.concatenate([np.flatnonzero(ytr==1), rng.choice(np.flatnonzero(ytr==0),150000,replace=False)])
y=ytr[idx]
def conc(Z,name):
  for B in (50,100,200):
    G=np.floor((Z-Z.min(0))/(Z.max(0)-Z.min(0)+1e-12)*B).astype(int).clip(0,B-1)
    k=G[:,0]*B+G[:,1]
    df=pd.DataFrame({"k":k,"y":y}).groupby("k").y.agg(["sum","size"])
    # reweight negatives: sample has 150k of ~509k negatives
    w=(ytr==0).sum()/150000
    df["rate"]=df["sum"]/(df["sum"]+(df["size"]-df["sum"])*w)
    tot=df["sum"].sum()
    out=[f"{(df['sum'][df.rate>=t].sum()/tot):.2f}" for t in (0.05,0.1,0.25,0.5)]
    print(name,B,"share of positives in bins with pos-rate >= 5/10/25/50%:",out,flush=True)
pca=PCA(2).fit_transform(Xq[idx]); conc(pca,"PCA")
t=time.time(); um=umap.UMAP(n_components=2,n_neighbors=30,min_dist=0.0,random_state=0,low_memory=True).fit_transform(Xq[idx]); print("umap",time.time()-t)
conc(um,"UMAP")
np.save("um_idx.npy",idx); np.save("um.npy",um)
