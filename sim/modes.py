"""Descriptive: what the few independent quantities of step 10 mean, and which images capture them. CPU only, uses the exported world model.
output: results/10_modes.json"""
import json, os, sys, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, 'sim'), os.path.join(R, 'release')]
import storage as S; from predict import WorldModel, KEYS, LO, HI
SD1, TBUD = 1/(30*np.sqrt(20)), 120000.
def logs(m, target, ix, nw=40, n=250):
    t, b, q = S._tissues(target, nw, n, 71, 72, .25); f = lambda X, T2: np.concatenate([m.signal(np.clip(x, LO, HI), T2=T2.reshape(-1)[i:i+5000, None], free_water=0.)[:, ix] for i, x in ((i, X.reshape(-1, 9)[i:i+5000]) for i in range(0, X.size//9, 5000))])
    x, fw = q['x'].reshape(-1, 1), q['fw'].reshape(-1, 1); free = (m.fac*m.fww*np.exp(-3e-3*m.b-m.TE/1000-m.TM/4000))[ix]; L = (1-fw)*((1-x)*f(b, q['Tb'])+x*f(t, q['Tt']))+fw*free
    par = {k: np.log(b[..., j]) for j, k in enumerate(KEYS)}; par.update(T2=np.log(q['Tb']), free_water=q['fw'], tumour_fraction=q['x']); return np.log(L).reshape(nw, 2, n, -1), {k: v for k, v in par.items()}, L.reshape(nw, 2, n, -1)
def main():
    m = WorldModel(); ix = np.array([i for i, v in enumerate(m.images) if v['known']]); lab = [m.images[i]['label'] for i in ix]; out = {}
    for d in ('rectal', 'glioma', 'stromal_bph'):
        g, par, L = logs(m, d, ix); c = lambda v: (v-v.mean(2, keepdims=True)).reshape(v.shape[0], v.shape[1]*v.shape[2], *v.shape[3:]); Z = c(g); C = np.einsum('wni,wnj->ij', Z, Z)/(Z.shape[0]*Z.shape[1]); nv = (1/L**2).mean((0, 1, 2))*SD1**2*m.shot_ms[ix]/TBUD
        w = 1/np.sqrt(nv*len(ix)); ev, U = np.linalg.eigh(C*w*w[:, None]); o = np.argsort(-ev); r = dict(eigenvalues=[round(float(v), 2) for v in ev[o[:8]]], modes=[]); P = {k: c(v).ravel() for k, v in par.items()}
        for k in o[:4]: s = (Z@(w*U[:, k])).ravel(); q = {a: float(np.corrcoef(s, v)[0, 1]) if v.std() > 0 else 0. for a, v in P.items()}; r['modes'].append({a: round(v, 2) for a, v in sorted(q.items(), key=lambda t: -abs(t[1]))[:4]})
        # few images that carry the most information about patient-to-patient differences, two minutes shared equally
        for n in (3, 4):
            pick = []
            for _ in range(n):
                best = max((i for i in range(len(ix)) if i not in pick), key=lambda i: np.linalg.slogdet(np.eye(len(pick)+1)+C[np.ix_(pick+[i], pick+[i])]/np.sqrt(np.outer(nv[pick+[i]], nv[pick+[i]]))/n)[1]); pick.append(best)
            K = C[np.ix_(pick, pick)]+np.diag(nv[pick]*n); X = C[pick]; left = np.diag(C)-(X*np.linalg.solve(K, X)).sum(0); r[f'best{n}'] = [lab[i] for i in pick]; r[f'explained{n}'] = round(float(np.median(1-left/np.diag(C))), 3)
        out[d] = r; print(d, json.dumps(r))
    json.dump(out, open(os.path.join(R, 'results/10_modes.json'), 'w'), indent=1)
if __name__ == '__main__': main()
