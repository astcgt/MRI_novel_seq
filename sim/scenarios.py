"""Assumed tissue distributions shared by the surrogate and direct tests."""
import numpy as np
HI, LOk = (.07, .015), (.028, .010)   # um/ms
SC = {'null': ((8.5, 1.4, HI), (8.5, 1.4, HI)), 'size_only': ((8.5, 1.4, (.05, .02)), (13, 1.7, (.05, .02))), 'exchange_only': ((8.5, 1.4, HI), (8.5, 1.4, LOk)),
      'both': ((8.5, 1.4, HI), (13, 1.7, LOk)), 'opposed': ((8.5, 1.4, LOk), (13, 1.7, HI)), 'small_size_gap': ((8.5, 1.4, (.05, .02)), (10, 1.5, (.05, .02)))}
def micro(sc, n, rng):
    return np.concatenate([np.c_[np.clip(rng.normal(mR, sR, n), 5, 17), rng.uniform(.2, .5, n), np.clip(rng.normal(mk, sk, n), 0, .13), rng.uniform(.8, 1.2, n), rng.uniform(1.2, 2.5, n)] for mR, sR, (mk, sk) in SC[sc]])
def macro(n, rng): return dict(fw=rng.uniform(0, .2, n), T2=rng.uniform(60, 110, n), dr=rng.uniform(0, 8, n), T1=rng.uniform(1200, 1800, n))
def compose(s, q, TE, TM, b):
    fw, T2, T1 = q['fw'][:, None], q['T2'][:, None], q['T1'][:, None]
    return np.where(TM > 0, .5, 1.)*((1-fw)*s*np.exp(-TE/T2-TM/T1) + fw*np.exp(-3e-3*b-TE/1000-TM/4000))
