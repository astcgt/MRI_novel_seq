# preregistration: results/02_PREREGISTRATION.md ; output: results/02_result.json
"""Fit a smooth surrogate to the Monte Carlo library, search a protocol, test on held-out samples."""
import json, sys, os, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as auc
def main():
    DR = np.array([0., 3, 6, 10]); SHOTS, SNR1, NROI = 40, 30., 20
    D = [np.load(p) for p in sys.argv[2:4]]; M = json.loads(str(D[0]['meas'])); X = np.concatenate([d['X'] for d in D]); S = np.concatenate([d['S'] for d in D])
    def feat(X, dr): X = np.atleast_2d(X); return np.c_[(X[:, 0]-11)/6, (X[:, 1]-.325)/.175, (np.sqrt(X[:, 2])-.18)/.18, (X[:, 3]-1)/.3, (X[:, 4]-1.85)/.75, np.broadcast_to(dr, len(X))/5-1]
    A = np.concatenate([feat(X, r) for r in DR]); Y = np.concatenate([S[:, :, i] for i in range(4)]); tid = np.tile(np.arange(len(X)), 4)
    sur = lambda: make_pipeline(PolynomialFeatures(5), Ridge(1e-4))
    ho = tid % 5 == 0; g = sur().fit(A[~ho], Y[~ho]); rmse = np.sqrt(((g.predict(A[ho])-Y[ho])**2).mean(0)); g = sur().fit(A, Y)
    res = dict(surrogate_rmse_max=float(rmse.max()), surrogate_rmse_mean=float(rmse.mean()))
    TE, TM, b = (np.array([m[k] for m in M], float) for k in ('TE', 'TM', 'b')); name = [f"{m['kind']}{m['n'] or ''}_TE{m['TE']}_TM{m['TM']}_b{m['b']}" for m in M]
    T = lambda m, s: (m, s)
    from scenarios import SC, micro, macro, compose
    def draw(sc, n, rng):
        q = macro(2*n, rng); s = np.clip(g.predict(feat(micro(sc, n, rng), q['dr'])), 0, 1.2)
        return compose(s, q, TE, TM, b), np.repeat([0, 1], n)
    def b0s(sel): return sorted({int(np.where((b == 0) & (TE == TE[i]))[0][0]) for i in sel})
    def noisy(F, sel, rng, NROI=NROI):
        sel = list(sel)+b0s(sel); sd = 1/(SNR1*np.sqrt(NROI)*np.sqrt(SHOTS/len(sel)))
        Z = np.maximum(F[:, sel]+rng.normal(size=(len(F), len(sel)))*sd, sd/2); L = np.log(Z); return L[:, :-1]-L[:, -1:]
    def score(tr, te, sel, seed, kind='quad', nroi=NROI):
        r = np.random.default_rng(seed); a, c = noisy(tr[0], sel, r, nroi), noisy(te[0], sel, r, nroi)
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
    def search(allowed):
        sel, hist = [], []
        for step in range(6):
            best = max((np.mean([score(*trS[s], sel+[i], 5, 'fast') for s in trS]), i) for i in allowed if i not in sel)
            if hist and best[0] < hist[-1][0]+.002: break
            sel.append(best[1]); hist.append((float(best[0]), name[best[1]]))
        return sel, hist
    sel, hist = search([i for i in range(len(M)) if b[i] > 0]); P['searched_noSTEAM'], h2 = search([i for i in range(len(M)) if b[i] > 0 and TM[i] == 0]); res['search_noSTEAM'] = h2
    P['searched'] = sel; P['all_38'] = [i for i in range(len(M)) if b[i] > 0]
    rt = np.random.default_rng(2); res.update(search=hist, protocols={k: [name[i] for i in v] for k, v in P.items()}, auc={})
    for s in SC:
        tr, te = draw(s, 6000, rt), draw(s, 6000, rt); res['auc'][s] = {p: dict(quad=score(tr, te, v, 7), hgb=score(tr, te, v, 7, 'hgb')) for p, v in P.items()}
        if s in ('size_only', 'exchange_only'): res['auc'][s+'_ROI4'] = {p: dict(quad=score(tr, te, v, 7, nroi=4)) for p, v in P.items()}
    from scipy.interpolate import interp1d
    Dd = [np.load(p) for p in sys.argv[4:]]
    for h, s in enumerate(('size_only', 'exchange_only')):
        Fs, ys = [], []
        for d in Dd:
            n = len(d['X'])//4; w = slice(2*n*h, 2*n*(h+1)); q = macro(2*n, rt)
            sd = np.stack([interp1d(DR, d['S'][w][i], axis=1)(q['dr'][i]) for i in range(2*n)]); Fs.append(compose(sd, q, TE, TM, b)); ys.append(np.repeat([0, 1], n))
        te = (np.concatenate(Fs), np.concatenate(ys)); tr = draw(s, 6000, rt); res['auc'][s+'_directMC'] = {p: dict(quad=score(tr, te, v, 7)) for p, v in P.items()}
    # physical effect size of each candidate at nominal cells (same f)
    nom = lambda R, k: g.predict(feat(np.array([[R, .35, k, 1., 1.85]]), 3.))[0]
    res['delta_signal'] = {name[i]: [round(float(x), 4) for x in (nom(8.5, .05)[i], nom(13, .05)[i]-nom(8.5, .05)[i], nom(8.5, .028)[i]-nom(8.5, .07)[i])] for i in range(len(M)) if b[i] > 0}
    json.dump(res, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False)
    print('rmse', res['surrogate_rmse_max'], res['surrogate_rmse_mean']); print(*hist, sep='\n')
    print(h2)
    for s in res['auc']: print(s, {p: round(v['quad'], 3) for p, v in res['auc'][s].items()})

if __name__ == '__main__': main()
