# preregistration: results/03_PREREGISTRATION.md (post hoc, exploratory) ; output: results/03_need.json
import numpy as np, json
from sklearn.metrics import roc_auc_score as A
D=[np.load(f'results/mtx_s{i}.npz') for i in (1,2,3)]; S,sc,y=(np.concatenate([d[k] for d in D]) for k in ('S','sc','y')); M=[str(m) for m in D[0]['meas']]; i=M.index
rng=np.random.default_rng(0); out={}
for s in ('location','permeability','glioma'):
    w=sc==s; T=np.exp(-70/rng.uniform(60,110,w.sum())); out[s]={}
    for p in ('tm30','tm80','long'):
        c=[S[w][:,i(f'{a}|{b}')]*T for a in (p,'none') for b in ('b2500','b0')]; r={}
        for mult in (1,4,16,64,256):
            sd=1/(30*20**.5)/np.sqrt(10*mult); v=[]
            for _ in range(5): n=[q+rng.normal(size=q.shape)*sd for q in c]; k=n[0]/n[1]-n[2]/n[3]; a=A(y[w],k); v.append(max(a,1-a))
            r[mult]=round(float(np.mean(v)),3)
        out[s][p]=r
json.dump(out,open('results/03_need.json','w'),indent=1); print(json.dumps(out))
