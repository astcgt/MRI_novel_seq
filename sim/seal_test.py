"""Sealed test: run once. preregistration: results/04_PREREGISTRATION.md ; output: results/04_seal_<disease>.json
Test tissues are simulated directly (no polynomial surrogate) from fresh, 25% wider world ranges."""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, worlds as Wd, autoseq as A
G0_NULL, G1_BIAS, G1_RMS, G2_EASY, MIN_GAIN, ALPHA = (.45, .55), .003, .010, .80, .05, .05/3
SEED, NW, NT, NREP, NTR = 90001, 24, 60, 8, 1000
Wd.REL['easy'] = dict(R=(.8, .8), f=(-.05, -.05), kap=(1., 1.), Fi=(1.4, 1.4), Fe=(2., 2.))
def crosscheck(dev):
    """same tissues and waveforms through the older independent signal code (sim/mtx.py)"""
    import mtx; X = B.sobol(128, 5)[:96]; specs = [('pgse_long', 72, 1000), ('pgse_long', 100, 3500), ('dde', 140, 2000), ('ogse', 140, 1000)]; g = torch.stack([B.classic(k, TE, 0, 1, b, dev) for k, TE, b in specs]+[torch.zeros(B.NN, device=dev)])
    fine = (g.cpu().numpy() @ B._B.T); lut = {f'w{i}': fine[i][:int(t/B.DT)] for i, t in enumerate((72, 100, 140, 140, 72))}
    mtx.READ = [(k, k, 0, 0 if i == 4 else specs[i][2]) for i, k in enumerate(lut)]; mtx.make = lambda k, TE: (lut[k]/B.GMAX, None); ref = mtx.run(X, 20000, dev, 77).reshape(96, 6, 5)
    Q, W = B.make_bank(X, 20000, dev, 78, chunk=48); mine = np.stack([B.signal(Q, W, g, [p]*5, chunk=8).cpu().numpy() for p in range(6)], 1)
    e = mine-ref; return dict(bias=float(np.abs(e.mean(0)).max()), rms=float(np.sqrt((e**2).mean(0)).max()))
def load(path, dev):
    r = json.load(open(path)); out = {}
    for k, a in r['arms'].items(): f = lambda q: torch.tensor(a[q], dtype=torch.float32, device=dev); out[k] = A.Proto(f('g'), f('TE'), f('TM'), [B.PREP.index(p) for p in a['prep']], f('share')/sum(a['share']))
    return out
def compose(S, b, TE, TM, fw, T2, T1): return torch.where(TM > 0, .5, 1.)*((1-fw)*S.clamp(min=1e-3)*torch.exp(-TE/T2-TM/T1)+fw*torch.exp(-3e-3*b-TE/1000-TM/4000))
def quad(L): L = L-L.mean(-1, keepdim=True); L = L[..., :-1]; k = L.shape[-1]; i, j = torch.triu_indices(k, k); return torch.cat([L, L[..., i]*L[..., j]], -1)
def fit_auc(tr, te, sd, gen):
    """tr (2,n,M) surrogate samples, te (2,m,M) direct samples; returns test decision values (2,m,NREP)"""
    nz = lambda F: quad(torch.log(torch.maximum(F+torch.randn(F.shape, device=F.device, generator=gen)*sd, sd/2)))
    a = nz(tr.repeat_interleave(2, 1)); mu, s = a.flatten(0, 1).mean(0), a.flatten(0, 1).std(0); f = lambda v: (v-mu)/s; a = f(a); m = a.mean(1); z = (a-m[:, None]).flatten(0, 1); C = z.T@z/len(z)
    w = torch.linalg.solve(C+1e-3*torch.eye(len(C), device=C.device), m[1]-m[0]); return torch.stack([f(nz(te))@w for _ in range(NREP)], -1)
def auc(p):   # (2,m,R) -> mean over noise repeats
    return float(((p[1][:, None] > p[0][None]).float()+.5*(p[1][:, None] == p[0][None]).float()).mean())
def evaluate(disease, arms, dev, seed, widen, nw=NW):
    rng = np.random.default_rng(seed); st = rng.bit_generator.state; Xw, q = Wd.draw(disease, nw, NT, rng, widen); Xf = Xw.reshape(-1, 9); names = list(arms); S = {k: [] for k in names}
    for c in range(0, len(Xf), 240):
        Q, W = B.make_bank(Xf[c:c+240], 10000, dev, seed+c, chunk=120)
        for k in names: S[k].append(B.signal(Q, W, arms[k].g, arms[k].prep, chunk=24))
        del Q, W
    env = A.Env([], 2048, 4000, 1, 1, seed+7, dev); out = {k: [] for k in names}; hyp = np.random.default_rng(seed); hyp.bit_generator.state = st; Xtr, qt = Wd.draw(disease, nw, NT, hyp, widen)
    # training tissues: same world centres (same first random draws), new individual tissues
    hyp.bit_generator.state = st; Xt, qt = draw_like(disease, nw, NTR, hyp, widen, seed+1); T = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)[..., None]; gen = torch.Generator(device=dev).manual_seed(seed)
    for k in names:
        p = arms[k]; b = B.bvalue(p.g); te = compose(torch.cat(S[k]).view(nw, 2, NT, -1), b, p.TE, p.TM, T(q['fw']), T(q['T2']), T(Xw[..., 8])); tr = compose(torch.tensor(A.poly(Xt), device=dev)@env.coef(p.g, p.prep), b, p.TE, p.TM, T(qt['fw']), T(qt['T2']), T(Xt[..., 8]))
        sd = A.SD1/torch.sqrt(p.share*A.TBUD/A.shot_time(p.TE, p.TM, p.prep, dev)); out[k] = [fit_auc(tr[w], te[w], sd, gen) for w in range(nw)]
    return out
def draw_like(disease, nw, n, rng, widen, seed2):
    """same world hyper-parameters as Wd.draw(rng) but fresh tissues"""
    class R2:
        def __init__(s): s.r2 = np.random.default_rng(seed2); s.k = 0
        def uniform(s, a, b, size): return rng.uniform(a, b, size) if np.isscalar(size) else s.r2.uniform(a, b, size)
        def normal(s, size): return s.r2.normal(size=size)
    return Wd.draw(disease, nw, n, R2(), widen)
def summary(P, nboot, rng, pairs):
    names = list(P); nw = len(P[names[0]]); per = {k: np.array([auc(p) for p in P[k]]) for k in names}; cv = lambda a: float(np.sort(a)[:max(1, round(len(a)*.25))].mean()); boot = {k: [] for k in names}
    for _ in range(nboot):
        ws = rng.integers(0, nw, nw); i0, i1 = (rng.integers(0, NT, (nw, NT)) for _ in range(2))
        for k in names: boot[k].append(cv(np.array([auc(torch.stack([P[k][w][0][i0[w]], P[k][w][1][i1[w]]])) for w in ws])))
    q = [100*ALPHA/2, 100*(1-ALPHA/2)]; return dict(worst={k: cv(v) for k, v in per.items()}, mean={k: float(v.mean()) for k, v in per.items()}, per_world={k: v.round(4).tolist() for k, v in per.items()},
        diff={f'{a}-{b}': dict(gain=cv(per[a])-cv(per[b]), ci=[float(v) for v in np.percentile(np.array(boot[a])-np.array(boot[b]), q)]) for a, b in pairs})
PAIRS = [('new_worst', 'prior_worst'), ('new_worst', 'new_mean'), ('free_worst', 'prior_worst'), ('delay_worst', 'prior_worst'), ('prior_worst', 'standard')]
def main():
    p = argparse.ArgumentParser(); p.add_argument('--disease', required=True); p.add_argument('--protocols', required=True); p.add_argument('--out', required=True); p.add_argument('--device', default='cuda'); a = p.parse_args(); t0 = time.time(); dev = a.device
    assert not os.path.exists(a.out), 'sealed test already used'
    arms = load(a.protocols, dev); res = dict(disease=a.disease, crosscheck=crosscheck(dev)); print(res, time.time()-t0, flush=True); rng = np.random.default_rng(1)
    nul = evaluate('null', arms, dev, SEED+1000, 0., 8); res['null'] = {k: float(np.mean([auc(x) for x in v])) for k, v in nul.items()}
    easy = evaluate('easy', dict(prior_worst=arms['prior_worst'], standard=arms['standard']), dev, SEED+2000, 0., 6); res['easy'] = {k: float(np.mean([auc(x) for x in v])) for k, v in easy.items()}; print(res, time.time()-t0, flush=True)
    res['gates'] = dict(G0=all(G0_NULL[0] <= v <= G0_NULL[1] for v in res['null'].values()), G1=res['crosscheck']['bias'] <= G1_BIAS and res['crosscheck']['rms'] <= G1_RMS, G2=res['easy']['standard'] >= G2_EASY)
    if not all(res['gates'].values()): res['verdict'] = 'VOID'
    else:
        P = evaluate(a.disease, arms, dev, SEED+{'glioma': 1, 'rectal': 2, 'stromal_bph': 3}[a.disease]*10, .25); res.update(summary(P, 300, rng, PAIRS)); ok = lambda k: res['diff'][k]['gain'] >= MIN_GAIN and res['diff'][k]['ci'][0] > 0
        res['pass'] = dict(sequence=ok('new_worst-prior_worst'), criterion=ok('new_worst-new_mean')); res['verdict'] = 'PASS' if res['pass']['sequence'] else 'FAIL'
    res['seconds'] = time.time()-t0; json.dump(res, open(a.out, 'w'), indent=1); print({k: v for k, v in res.items() if k != 'per_world'})
if __name__ == '__main__': main()
