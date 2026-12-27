"""Consensus clusters: co-association over 20 noisy Louvain runs -> average-linkage, cut at 0.5. Also pairwise agreement stats."""
import pickle, numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
def coassoc(runs,t):
    idx=runs[0][t].dropna().index
    L=np.array([r[t].reindex(idx).values for r in runs])
    C=np.mean([(l[:,None]==l[None,:]) for l in L],axis=0); return idx,C
def consensus(runs):
    out={}
    for t in runs[0]:
        idx,C=coassoc(runs,t); D=1-C; np.fill_diagonal(D,0)
        Z=linkage(squareform(D,checks=False),method='average'); out[t]=pd.Series(fcluster(Z,t=0.5,criterion='distance'),index=idx)
    return out
def rand(a,b):
    a,b=a.align(b,join='inner'); A=a.values[:,None]==a.values[None,:]; B=b.values[:,None]==b.values[None,:]
    iu=np.triu_indices(len(a),1); return float((A[iu]==B[iu]).mean()), float(((A[iu]&B[iu]).sum())/max(1,(A[iu]|B[iu]).sum()))
A=pickle.load(open('cons/labels_A.pkl','rb')); B=pickle.load(open('cons/labels_B.pkl','rb'))
ra=[A[k] for k in sorted(A)]; rb=[B[k] for k in sorted(B)]
cA=consensus(ra); cB=consensus(rb)
pickle.dump(cA,open('cons/cons_A.pkl','wb')); pickle.dump(cB,open('cons/cons_B.pkl','wb'))
ts=sorted(cA)
single=[rand(ra[0][t].dropna(),ra[1][t].dropna()) for t in ts]
cons=[rand(cA[t],cB[t]) for t in ts]
print('months',len(ts))
print('single run vs single run : rand %.3f  jaccard(same-cluster pairs) %.3f  identical months %d'%(np.mean([x[0] for x in single]),np.mean([x[1] for x in single]),sum(x[0]==1 for x in single)))
print('consensus A vs consensus B: rand %.3f  jaccard %.3f  identical months %d'%(np.mean([x[0] for x in cons]),np.mean([x[1] for x in cons]),sum(x[0]==1 for x in cons)))
print('avg clusters: single',np.mean([ra[0][t].nunique() for t in ts]).round(1),' consensus',np.mean([cA[t].nunique() for t in ts]).round(1))
