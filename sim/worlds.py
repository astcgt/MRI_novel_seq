"""Families of tissue hypotheses ("worlds"). Every range is an assumption unless results/04_PREREGISTRATION.md marks it as sourced."""
import numpy as np
KEYS = ('R', 'f', 'kap', 'Di', 'De', 'Fi', 'Fe', 'kba', 'T1')
LO = np.array([4.5, .10, .002, .75, 1.15, .02, .02, 18, 1150]); HI = np.array([15., .55, .14, 1.25, 2.6, .20, .36, 42, 1850])
BASE = dict(R=(6.5, 9), f=(.25, .45), kap=(.02, .07), Fi=(.05, .09), Fe=(.04, .16))
# class 1 relative to class 0: multiplicative ratios, except f (additive)
REL = {'glioma': dict(R=(1., 1.5), f=(-.12, 0.), kap=(.4, 1.8), Fi=(.8, 1.2), Fe=(1., 2.)),      # 0 tumour, 1 treatment effect
       'rectal': dict(R=(.7, 1.), f=(-.2, -.02), kap=(.5, 1.5), Fi=(.8, 1.2), Fe=(1.1, 1.8)),    # 0 tumour, 1 fibrosis
       'stromal_bph': dict(R=(.7, 1.), f=(-.1, .05), kap=(.5, 1.5), Fi=(1., 1.7), Fe=(1., 2.2)), # 0 cancer, 1 stromal BPH
       'null': dict(R=(1., 1.), f=(0., 0.), kap=(1., 1.), Fi=(1., 1.), Fe=(1., 1.))}
def draw(disease, nw, n, rng, widen=0.):
    """returns X (nw,2,n,9) and nuisance dict (nw,2,n)"""
    def u(r): m, h = (r[0]+r[1])/2, (r[1]-r[0])/2*(1+widen); return rng.uniform(m-h, m+h, nw) if h else np.full(nw, m)
    b = {k: u(v) for k, v in BASE.items()}; r = {k: u(v) for k, v in REL[disease].items()}
    X = np.zeros((nw, 2, n, 9))
    for c in (0, 1):
        mu = {k: b[k] if c == 0 else (b[k]+r[k] if k == 'f' else b[k]*r[k]) for k in BASE}
        g = lambda k, cv: mu[k][:, None]*(1+cv*rng.normal(size=(nw, n)))
        X[:, c] = np.stack([g('R', .14), mu['f'][:, None]+rng.uniform(-.1, .1, (nw, n)), g('kap', .25), rng.uniform(.8, 1.2, (nw, n)), rng.uniform(1.2, 2.5, (nw, n)),
                            g('Fi', .15), g('Fe', .15), rng.uniform(20, 40, (nw, n)), rng.uniform(1200, 1800, (nw, n))], -1)
    q = dict(fw=rng.uniform(0, .2, (nw, 2, n)), T2=rng.uniform(60, 110, (nw, 2, n)))
    return np.clip(X, LO, HI), q
