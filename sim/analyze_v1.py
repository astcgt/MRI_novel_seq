# preregistration: results/01_PREREGISTRATION.md ; output: results/01_result.json
"""Fit a smooth surrogate to the Monte Carlo library, search a protocol, test on held-out samples."""
import json, sys, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as auc
def main():
    DR = np.array([0., 3, 6, 10]); SHOTS, SNR1, NROI = 40, 30., 20
    D = [np.load(p) for p in sys.argv[2:]]; M = json.loads(str(D[0]['meas'])); X = np.concatenate([d['X'] for d in D]); S = np.concatenate([d['S'] for d in D])
    def feat(X, dr): X = np.atleast_2d(X); return np.c_[(X[:, 0]-11)/6, (X[:, 1]-.325)/.175, (np.sqrt(X[:, 2])-.18)/.18, (X[:, 3]-1)/.3, np.broadcast_to(dr, len(X))/5-1]
    A = np.concatenate([feat(X, r) for r in DR]); Y = np.concatenate([S[:, :, i] for i in range(4)]); tid = np.tile(np.arange(len(X)), 4)
    sur = lambda: make_pipeline(PolynomialFeatures(4), Ridge(1e-4))
    ho = tid % 5 == 0; g = sur().fit(A[~ho], Y[~ho]); rmse = np.sqrt(((g.predict(A[ho])-Y[ho])**2).mean(0)); g = sur().fit(A, Y)
    res = dict(surrogate_rmse_max=float(rmse.max()), surrogate_rmse_mean=float(rmse.mean()))
    TE, TM, b = (np.array([m[k] for m in M], float) for k in ('TE', 'TM', 'b')); name = [f"{m['kind']}{m['n'] or ''}_TE{m['TE']}_TM{m['TM']}_b{m['b']}" for m in M]
    T = lambda m, s: (m, s)
    HI, LOk = (.07, .015), (.028, .010)   # um/ms, from 43 vs 100 ms residence with and without AQP4
    SC = {'null': ((8.5, 1.4, HI), (8.5, 1.4, HI)), 'size_only': ((8.5, 1.4, (.05, .02)), (13, 1.7, (.05, .02))), 'exchange_only': ((8.5, 1.4, HI), (8.5, 1.4, LOk)),
          'both': ((8.5, 1.4, HI), (13, 1.7, LOk)), 'opposed': ((8.5, 1.4, LOk), (13, 1.7, HI)), 'small_size_gap': ((8.5, 1.4, (.05, .02)), (10, 1.5, (.05, .02)))}
    def draw(sc, n, rng):
        F = []
        for mR, sR, (mk, sk) in SC[sc]:
            R = np.clip(rng.normal(mR, sR, n), 5, 17); k = np.clip(rng.normal(mk, sk, n), 0, .13); f = rng.uniform(.2, .5, n); Di = rng.uniform(.8, 1.2, n)
            fw, T2, dr, T1 = rng.uniform(0, .2, n), rng.uniform(60, 110, n), rng.uniform(0, 8, n), rng.uniform(1200, 1800, n)
            s = np.clip(g.predict(feat(np.c_[R, f, k, Di], dr)), 0, 1.2)
            st = np.where(TM > 0, .5, 1.)
            F.append(st*((1-fw)[:, None]*s*np.exp(-TE/T2[:, None]-TM/T1[:, None]) + fw[:, None]*np.exp(-3e-3*b-TE/1000-TM/4000)))
        return np.concatenate(F), np.repeat([0, 1], n)
    def b0s(sel): return sorted({int(np.where((b == 0) & (TE == TE[i]))[0][0]) for i in sel})
    def noisy(F, sel, rng):
        sel = list(sel)+b0s(sel); sd = 1/(SNR1*np.sqrt(NROI)*np.sqrt(SHOTS/len(sel)))
        Z = np.maximum(F[:, sel]+rng.normal(size=(len(F), len(sel)))*sd, sd/2); L = np.log(Z); return L[:, :-1]-L[:, -1:]
    def score(tr, te, sel, seed, kind='quad'):
        r = np.random.default_rng(seed); a, c = noisy(tr[0], sel, r), noisy(te[0], sel, r)
        if kind == 'fast': m = make_pipeline(StandardScaler(), PolynomialFeatures(2), LinearDiscriminantAnalysis())
        elif kind == 'quad': m = make_pipeline(StandardScaler(), PolynomialFeatures(2), StandardScaler(), LogisticRegression(max_iter=300))
        else: m = HistGradientBoostingClassifier(max_iter=150, learning_rate=.08)
        return float(auc(te[1], m.fit(a, tr[1]).predict_proba(c)[:, 1]))
    pick = lambda **q: [i for i, m in enumerate(M) if all(m[k] in v for k, v in q.items())]
    P = {'DWI_b1000': pick(kind=['pgse_long'], TE=[70], b=[1000]), 'multi_b': pick(kind=['pgse_long'], TE=[70], b=[500, 1000, 2000]),
         'OGSE+PGSE': pick(kind=['ogse'], b=[500, 1000]) + pick(kind=['pgse_long'], TE=[140], b=[500, 1000, 2000]),
         'exchange_pair': pick(kind=['dde', 'pgse_long'], TE=[140], b=[1000, 2000, 3500]),
         'initial_proposal': pick(kind=['dde', 'pgse_long'], TE=[140], b=[1000, 3500]) + pick(kind=['ogse'], TE=[140], n=[1], b=[1000]) + pick(kind=['pgse_long'], TE=[70], b=[1000])}
    rs = np.random.default_rng(1); trS = {s: (draw(s, 3000, rs), draw(s, 3000, rs)) for s in ('size_only', 'exchange_only')}
    sel, hist = [], []
    for step in range(6):
        best = max((np.mean([score(*trS[s], sel+[i], 5, 'fast') for s in trS]), i) for i in range(len(M)) if b[i] > 0 and i not in sel)
        if hist and best[0] < hist[-1][0]+.002: break
        sel.append(best[1]); hist.append((float(best[0]), name[best[1]]))
    P['searched'] = sel; P['all_38'] = [i for i in range(len(M)) if b[i] > 0]
    rt = np.random.default_rng(2); res.update(search=hist, protocols={k: [name[i] for i in v] for k, v in P.items()}, auc={})
    for s in SC:
        tr, te = draw(s, 6000, rt), draw(s, 6000, rt); res['auc'][s] = {p: dict(quad=score(tr, te, v, 7), hgb=score(tr, te, v, 7, 'hgb')) for p, v in P.items()}
    # physical effect size of each candidate at nominal cells (same f)
    nom = lambda R, k: g.predict(feat(np.array([[R, .35, k, 1.]]), 3.))[0]
    res['delta_signal'] = {name[i]: [round(float(x), 4) for x in (nom(8.5, .05)[i], nom(13, .05)[i]-nom(8.5, .05)[i], nom(8.5, .028)[i]-nom(8.5, .07)[i])] for i in range(len(M)) if b[i] > 0}
    json.dump(res, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False)
    print('rmse', res['surrogate_rmse_max'], res['surrogate_rmse_mean']); print(*hist, sep='\n')
    for s in SC: print(s, {p: (round(v['quad'], 3), round(v['hgb'], 3)) for p, v in res['auc'][s].items()})

if __name__ == '__main__': main()
