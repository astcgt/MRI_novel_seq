# preregistration: results/03_PREREGISTRATION.md (post hoc explanation, exploratory) ; output: results/03_why.json
import numpy as np, json
from sklearn.metrics import roc_auc_score as A
D=[np.load(f'results/mtx_s{i}.npz') for i in (1,2,3)]; S,sc,y=(np.concatenate([d[k] for d in D]) for k in ('S','sc','y')); M=[str(m) for m in D[0]['meas']]; i=M.index
rng=np.random.default_rng(0); sd=1/(30*20**.5)/np.sqrt(40/4); out={}
for s in ('location','permeability','rectal','glioma','stromal_bph','pancreas'):
    w=sc==s; T=np.exp(-70/rng.uniform(60,110,w.sum())); r={}
    for p in ('tm5','tm30','tm80','tm200'):
        c=[S[w][:,i(f'{a}|{b}')]*T for a in (p,'none') for b in ('b2500','b0')]
        for tag,q in (('noiseless',0),('noisy',sd)):
            n=[v+rng.normal(size=v.shape)*q for v in c]; loc=n[0]/n[1]-n[2]/n[3]; tot=n[2+1]-n[1]; tot=tot/n[3]
            f=lambda v: round(float(max(A(y[w],v),1-A(y[w],v))),3); r[f'{p}_{tag}']={'location_index':f(loc),'total_label_b0':f(tot)}
    out[s]=r
json.dump(out,open('results/03_why.json','w'),indent=1)
for s,r in out.items(): print(s,{k:tuple(v.values()) for k,v in r.items()})
