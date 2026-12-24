"""preregistration: results/03_PREREGISTRATION.md ; output: results/03_result.json"""
import json, sys, warnings, numpy as np; warnings.filterwarnings('ignore')
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
def main():
    D = [np.load(p) for p in sys.argv[2:]]; S, sc, y = (np.concatenate([d[k] for d in D]) for k in ('S', 'sc', 'y')); M = [str(m) for m in D[0]['meas']]
    TE = np.array([100. if 'TE100' in m else 70. for m in M]); idx = {m: i for i, m in enumerate(M)}; ref = idx['none|b0']; SHOTS, SD1 = 40, 1/(30*np.sqrt(20))
    rng = np.random.default_rng(3); fold = np.zeros(len(y), int)
    for s in np.unique(sc):
        for c in (0, 1): w = np.where((sc == s) & (y == c))[0]; fold[rng.permutation(w)[:len(w)//2]] = 1
    T2 = rng.uniform(60, 110, len(y)); F = S*np.exp(-TE/T2[:, None])
    def noisy(w, sel, r, rep):
        s = [ref]+list(sel); sd = SD1/np.sqrt(SHOTS/len(s)); f = np.repeat(F[w][:, s], rep, 0); L = np.log(np.maximum(f+r.normal(size=f.shape)*sd, sd/2)); return L[:, 1:]-L[:, :1], np.repeat(y[w], rep)
    def auc(tr, te, sel, seed, fast=False, boot=False):
        r = np.random.default_rng(seed); a, ya = noisy(tr, sel, r, 4); b, yb = noisy(te, sel, r, 1 if boot else 4)
        m = make_pipeline(StandardScaler(), PolynomialFeatures(2), StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage=1e-3) if fast else LogisticRegression(max_iter=300, C=.3)).fit(a, ya)
        p = m.decision_function(b); return (p, yb) if boot else roc_auc_score(yb, p)
    none = [i for m, i in idx.items() if m.startswith('none|') and i != ref]; long = [i for m, i in idx.items() if m.startswith('long|')]; tm5 = [i for m, i in idx.items() if m.startswith('tm5|')]
    delay = [i for m, i in idx.items() if m.split('|')[0] in ('tm30', 'tm80', 'tm200')]
    pools = {'diffusion_only': none, 'DWI+MTR_separate': none+[idx['long|b0']], 'prior_dual_encoding': none+long+tm5, 'new_with_delay': none+long+tm5+delay}
    res = dict(n_per_class_test={}, auc={}, chosen={}, diff_ci={})
    for s in [str(v) for v in np.unique(sc)]:
        tr, te = np.where((sc == s) & (fold == 0))[0], np.where((sc == s) & (fold == 1))[0]; h = rng.permutation(tr); h1, h2 = h[::2], h[1::2]; res['auc'][s], res['chosen'][s], P = {}, {}, {}
        for name, pool in pools.items():
            sel, last = [], 0
            for _ in range(6):
                v, i = max((np.mean([auc(h1, h2, sel+[i], 5, True), auc(h2, h1, sel+[i], 6, True)]), i) for i in pool if i not in sel)
                if sel and v < last+.002: break
                sel.append(i); last = v
            res['auc'][s][name] = float(np.mean([auc(tr, te, sel, q) for q in (11, 12, 13)])); res['chosen'][s][name] = [M[i] for i in sel]; P[name] = auc(tr, te, sel, 21, boot=True)
        a, b, yy = P['new_with_delay'][0], P['prior_dual_encoding'][0], P['new_with_delay'][1]; d = []
        for _ in range(300):
            j = rng.integers(0, len(yy), len(yy)); d.append(roc_auc_score(yy[j], a[j])-roc_auc_score(yy[j], b[j]))
        res['diff_ci'][s] = [float(v) for v in np.percentile(d, [2.5, 97.5])]; res['n_per_class_test'][s] = int((y[te] == 0).sum())
        print(s, {k: round(v, 3) for k, v in res['auc'][s].items()}, 'new-prior CI', np.round(res['diff_ci'][s], 3), res['chosen'][s]['new_with_delay'], flush=True)
    mt = lambda s, c, p, r: float(np.mean(1-S[(sc == s) & (y == c)][:, idx[f'{p}|{r}']]/S[(sc == s) & (y == c)][:, idx[f'none|{r}']]))
    res['mean_MTR'] = {s: {f'{p}|{r}': [round(mt(s, c, p, r), 4) for c in (0, 1)] for p in ('long', 'tm5', 'tm30', 'tm80', 'tm200') for r in ('b0', 'b2500')} for s in ('location', 'permeability', 'rectal', 'glioma')}
    json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res['mean_MTR']))
if __name__ == '__main__': main()
