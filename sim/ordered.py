"""Diffusion-gated ihMT: dual- versus single-offset saturation (macromolecular order) read out with diffusion encoding.
preregistration: results/05_PREREGISTRATION.md ; output: results/05_<disease>.json
Bound pool under RF: rate W (dual offsets) or W/(1+W*r*T1D) (single offset; dipolar order in quasi steady state)."""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, worlds as Wd, autoseq as A, seal_test as T
W_RF, R_OFF, RHOS, RHO_DESIGN = .030, 1.48, (1., 1.5, 2., 3., 5., 10.), 3.   # per ms; (offset 5 kHz / local field)^2; T1D ratio class1/class0 outside cells
G_CAL, G_DIRECT, MIN_GAIN, ALPHA, NW_TEST = (.007, .025), .015, .05, .05/3, 400
RHO = [RHO_DESIGN]; IH = ('ihS', 'ihD')
Wd.LO = np.r_[Wd.LO, np.log([.1, .1])]; Wd.HI = np.r_[Wd.HI, np.log([6., 8.])]; Wd.KEYS = Wd.KEYS+('lTi', 'lTe')   # log T1D in ms, inside / outside cells
B.PREP = B.PREP+IH; B.TEND = {**B.TEND, 'ihS': 300., 'ihD': 300.}
def sobol(n, seed):
    from scipy.stats import qmc
    return Wd.LO+(Wd.HI-Wd.LO)*qmc.Sobol(len(Wd.LO), seed=seed).random(n)
B.sobol = sobol; _draw = Wd.draw
def draw(d, nw, n, rng, widen=0.):
    hi, he = rng.uniform(np.log(.2), np.log(.6), nw), rng.uniform(np.log(.3), np.log(1.), nw); lo, up = Wd.LO, Wd.HI; Wd.LO, Wd.HI = lo[:9], up[:9]
    X, q = _draw(d, nw, n, rng, widen); Wd.LO, Wd.HI = lo, up; Y = np.zeros((nw, 2, n, 2)); rho = 1. if d == 'null' else RHO[0]
    for c in (0, 1): Y[:, c, :, 0] = hi[:, None]+.3*rng.normal(size=(nw, n)); Y[:, c, :, 1] = he[:, None]+c*np.log(rho)+.3*rng.normal(size=(nw, n))
    return np.clip(np.concatenate([X, Y], -1), Wd.LO, Wd.HI), q
Wd.draw = draw
class Walker(B.Walker):
    def __init__(s, X, N, dev, seed): super().__init__(X[:, :9], N, dev, seed); s.T1D = torch.tensor(np.exp(X[:, 9:11]), dtype=torch.float32, device=dev)
    def prepare(s):
        """conventional and dipolar-order preparations share the same spins (common random numbers)"""
        P = len(B.PREP); m = torch.ones(P, s.K, s.N, device=s.dev); mb = torch.ones(P, s.K, 2, device=s.dev); n5 = int((B.TPRE-5)/B.DT); T1 = s.T1; rate = {P-2: W_RF/(1+W_RF*R_OFF*s.T1D.flip(1)), P-1: torch.full((s.K, 2), W_RF, device=s.dev)}   # column 0 outside, 1 inside
        for n in range(int(B.TPRE/B.DT)):
            s.step(); w = s.ins.float(); ni = w.sum(1).clamp(min=1); no = (1-w).sum(1).clamp(min=1); k = torch.where(s.ins, s.kba*s.Fi, s.kba*s.Fe)
            for p in [1, P-2, P-1]+([2] if n >= n5 else []):
                if (p == 1 and n == 0) or (p == 2 and n == n5): mb[p] = 1-B.SAT
                mi = (m[p]*w).sum(1)/ni; mo = (m[p]*(1-w)).sum(1)/no; tgt = torch.where(s.ins, mb[p][:, 1:], mb[p][:, :1]); m[p] += B.DT*(-k*(m[p]-tgt)+(1-m[p])/T1)
                if p > 1: mb[p] += B.DT*(s.kba*(torch.stack([mo, mi], 1)-mb[p])+(1-mb[p])/T1-(rate[p]*mb[p] if p in rate else 0))
        return m
B.Walker = Walker
def score(arms, d, env, seed, nw, rho, dev, nte=200, ntr=600, direct=False):
    """per-world AUC of every arm on the same tissues; optionally also with directly simulated test signals"""
    RHO[0] = rho; rng = np.random.default_rng(seed); st = rng.bit_generator.state; X, q = Wd.draw(d, nw, nte, rng, .25); h = np.random.default_rng(0); h.bit_generator.state = st; Xt, qt = T.draw_like(d, nw, ntr, h, .25, seed+1); t = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)[..., None]; out = {}
    if direct:
        S = {k: [] for k in arms}; Xf = X.reshape(-1, X.shape[-1])
        for c in range(0, len(Xf), 240):
            Q, W = B.make_bank(Xf[c:c+240], 6000, dev, seed+c, chunk=120)
            for k, P in arms.items(): S[k].append(B.signal(Q, W, P.g, P.prep, chunk=24))
            del Q, W
    PA, PT = torch.tensor(A.poly(X), device=dev), torch.tensor(A.poly(Xt), device=dev)
    for k, P in arms.items():
        b = B.bvalue(P.g); C = env.coef(P.g, P.prep); f = lambda s, q, x: T.compose(s, b, P.TE, P.TM, t(q['fw']), t(q['T2']), t(x[..., 8])); tr = f(PT@C, qt, Xt); sd = A.SD1/torch.sqrt(P.share*A.TBUD/A.shot_time(P.TE, P.TM, P.prep, dev))
        for nm, s in [('', PA@C)]+([('|direct', torch.cat(S[k]).view(nw, 2, nte, -1))] if direct else []): te = f(s, q, X); g = torch.Generator(device=dev).manual_seed(seed); out[k+nm] = np.array([T.auc(T.fit_auc(tr[w], te[w], sd, g)) for w in range(nw)])
    return out
cv = lambda a: float(np.sort(a)[:max(1, round(len(a)*.25))].mean())
def main():
    p = argparse.ArgumentParser(); p.add_argument('--disease', required=True); p.add_argument('--out', required=True); p.add_argument('--seed', type=int, default=71); p.add_argument('--test_seed', type=int, default=95001); p.add_argument('--nw', type=int, default=NW_TEST); p.add_argument('--nt', type=int, default=3072); p.add_argument('--worlds', type=int, default=96); a = p.parse_args()
    assert not os.path.exists(a.out), 'sealed test already used'
    dev, d, t0 = 'cuda', a.disease, time.time(); T.NREP = 4; res = dict(disease=d, args=vars(a)); say = lambda *x: print(round(time.time()-t0), *x, flush=True)
    ref = np.array([[8., .35, .03, 1., 1.85, .08, .08, 30., 1500., 0., 0.]]*24); Q, W = B.make_bank(ref, 4000, dev, 3); S0 = B.signal(Q, W, torch.zeros(3, B.NN, device=dev), [0, B.PREP.index('ihS'), B.PREP.index('ihD')]).mean(0); res['muscle_like_ihMTR'] = float(2*(S0[1]-S0[2])/S0[0]); del Q, W; say('ihMTR at T1D 1 ms', res['muscle_like_ihMTR'])
    env = A.Env([d], a.nt, 4000, a.worlds, 150, a.seed, dev, .25); val = A.Env([d], a.nt, 4000, a.worlds, 150, a.seed+500, dev, .25); say('banks'); prior = ('none', 'long', 'tm5', 'ihD'); M, G = A.dictionary(prior+('ihS',), [0., 50., 100.], dev); byrho = {}   # ihD alone is ordinary partial MT, so the conventional arm may use it
    pools = {'prior': lambda m: m['prep'] in prior, 'ih_separate': lambda m: m['prep'] in prior or (m['kind'] == 'b0' and m['TM'] == 0), 'ih_gated': lambda m: True}
    for rho in RHOS:
        RHO[0] = rho; arms = byrho[rho] = {}
        for e, sd in ((env, a.seed), (val, a.seed+500)): x, q = Wd.draw(d, a.worlds, 150, np.random.default_rng(sd*100), .25); e.world[d] = (torch.tensor(A.poly(x), device=dev), *(torch.tensor(v, dtype=torch.float32, device=dev)[..., None] for v in (q['fw'], q['T2'], x[..., 8])))
        for name, ok in pools.items():
            ix = [i for i, m in enumerate(M) if ok(m)]; P = arms[name] = A.pick_classic(env, val, d, [M[i] for i in ix], G[ix], 'worst', dev); say(rho, name, round(P.score(env, d, 'worst'), 3), round(P.score(val, d, 'worst'), 3), [(B.PREP[p], int(x), int(y), round(z), round(s, 2)) for p, x, y, z, s in zip(P.prep, P.TE.tolist(), P.TM.tolist(), B.bvalue(P.g).tolist(), P.share.tolist())])
    arms = byrho[RHO_DESIGN]
    res['protocols'] = {str(r): {k: P.dump() for k, P in v.items()} for r, v in byrho.items()}; del env, val; torch.cuda.empty_cache()
    te = A.Env([], a.nt, 4000, 1, 1, a.test_seed+7, dev); nul = score(arms, 'null', te, a.test_seed+100, 40, 1., dev); res['null'] = {k: float(v.mean()) for k, v in nul.items()}; dr = score(arms, d, te, a.test_seed+200, 32, RHO_DESIGN, dev, nte=50, direct=True)
    gd = float((dr['ih_gated|direct']-dr['prior|direct']).mean()); gs = float((dr['ih_gated']-dr['prior']).mean()); res['direct_check'] = dict(gain_direct=gd, gain_surrogate=gs, worst={k: cv(v) for k, v in dr.items()}); say(res['null'], res['direct_check'])
    res['gates'] = dict(G0=all(.45 <= v <= .55 for v in res['null'].values()), G1=G_CAL[0] <= res['muscle_like_ihMTR'] <= G_CAL[1], G2=abs(gd-gs) <= G_DIRECT)
    if not all(res['gates'].values()): res['verdict'] = 'VOID'; json.dump(res, open(a.out, 'w'), indent=1); print('VOID', res['gates']); return
    res['rho'] = {}; rb = np.random.default_rng(1); q = [100*ALPHA/2, 100*(1-ALPHA/2)]
    for rho in RHOS:
        s = score(byrho[rho], d, te, a.test_seed+1000, a.nw, rho, dev); r = dict(worst={k: cv(v) for k, v in s.items()}, mean={k: float(v.mean()) for k, v in s.items()}, diff={}); ii = [rb.integers(0, a.nw, a.nw) for _ in range(1000)]
        for x, y in (('ih_gated', 'prior'), ('ih_separate', 'prior'), ('ih_gated', 'ih_separate')): bt = [cv(s[x][i])-cv(s[y][i]) for i in ii]; r['diff'][f'{x}-{y}'] = dict(gain=cv(s[x])-cv(s[y]), ci=[float(v) for v in np.percentile(bt, q)])
        res['rho'][str(rho)] = r; say('rho', rho, {k: round(v, 3) for k, v in r['worst'].items()}, {k: (round(v['gain'], 3), [round(z, 3) for z in v['ci']]) for k, v in r['diff'].items()})
    ok = lambda k, r: res['rho'][str(r)]['diff'][k]['gain'] >= MIN_GAIN and res['rho'][str(r)]['diff'][k]['ci'][0] > 0
    res['pass'] = {k: next((r for r in RHOS if ok(k, r)), None) for k in ('ih_gated-prior', 'ih_separate-prior', 'ih_gated-ih_separate')}; v = res['pass']['ih_gated-prior']; res['verdict'] = 'PASS' if v is not None and 1 < v <= 3 else 'FAIL'; res['seconds'] = time.time()-t0; json.dump(res, open(a.out, 'w'), indent=1); say('DONE', res['verdict'], res['pass'])
if __name__ == '__main__': main()
