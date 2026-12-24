"""Do the voxels of one lesion, read together, reveal tumour mixed into benign tissue when their average cannot?
preregistration: results/11_PREREGISTRATION.md ; output: results/11_dev_<target>.json, results/11_seal_<target>.json
Every lesion is a patchy mixture. With tumour: benign A + second benign C + tumour T. Without: benign A + C + a decoy benign tissue D mixed in
with the same patchiness as T, so being uneven is not a sign of tumour; only the direction in which the images change together can be."""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, worlds as Wd, autoseq as A, storage as S, freeseq as F, confirm as K
MIN_GAIN, ALPHA, G_DIRECT, G_POS, G0 = .05, .05/6, .015, .05, (.45, .55)
XBAR, REG, V0, DECOY = (.15, .40), .3, 100, (.3, 1.)
ARMS = ('mean', 'var', 'hist', 'habitat', 'cov'); RIDGE = (1e-3, 1e-2, 1e-1, 1.); PATCH = ((1., 10.), (50., 100.)); VOX = 1/30   # one-shot noise of one voxel
def lesions(target, nw, n, seed, seed2, widen, hd, kind, dev):
    """three tissue components per patient; class 1 carries tumour as third component"""
    keep = S.TARGET[target]; S.TARGET[target] = {**keep, 'x': XBAR}
    try: (t, b, q), (_, b2, q2), (_, b3, q3), (_, b4, q4) = [S._tissues(target, nw, n, seed, seed2+k, widen) for k in (0, 500000, 900000, 1300000)]
    finally: S.TARGET[target] = keep
    reg = REG if kind != 'planted' else 0.; dv = lambda v: v-v.mean(2, keepdims=True); near = lambda h, v: np.clip(b+h*dv(v), Wd.LO, Wd.HI); C, TC = near(reg, b2), q['Tb']+reg*dv(q2['Tb']); E, TE_ = near(hd, b3), q['Tb']+hd*dv(q3['Tb']); xb = np.stack([q2['x'][:, 1], q['x'][:, 1]], 1)
    if kind in ('matched', 'noeffect', 'uniform'): E, TE_ = b3.copy(), q3['Tb'].copy()   # independent benign tissue: as far from the host as a tumour drawn independently
    if kind == 'noeffect': E[:, 1], TE_[:, 1] = b4[:, 1], q4['Tb'][:, 1]
    elif kind != 'null': E = np.stack([E[:, 0], t[:, 1]], 1); TE_ = np.stack([TE_[:, 0], q['Tt'][:, 1]], 1)
    r = np.random.default_rng(seed2+7); u = lambda lo, hi: r.uniform(lo, hi, (nw, 2, n)); p = lambda v: torch.tensor(A.poly(v), device=dev); f = lambda v: torch.tensor(np.clip(v, 20, None), dtype=torch.float32, device=dev)[..., None]
    g = lambda v: torch.tensor(v, dtype=torch.float32, device=dev); return dict(raw=(b, C, E), poly=(p(b), p(C), p(E)), T2=(f(q['Tb']), f(TC), f(TE_)), xb=g(np.clip(xb, .02, .9)), yb=g(u(.2, .8)), kx=g(np.exp(u(*np.log(PATCH[kind == 'uniform'])))), ky=g(np.exp(u(*np.log(PATCH[kind == 'uniform'])))), fw=g(q['fw']), dfw=0. if kind == 'planted' else .5)
def voxels(L, w, P, C, V, gen, direct=None, noise=1.):
    """magnitude images (2,n,V,M) of world w"""
    fac = torch.where(P.TM > 0, .5, 1.); b = B.bvalue(P.g); e = [(d if direct is not None else p[w]@C).clamp(min=1e-3)*torch.exp(-P.TE/T2[w]) for p, T2, d in zip(L['poly'], L['T2'], [v[w] for v in direct] if direct is not None else (0,)*3)]
    be = lambda m, k: (lambda a, c: a/(a+c))(*(torch._standard_gamma((k*v)[..., None].expand(-1, -1, V).contiguous().clamp(min=.01), generator=gen)+1e-6 for v in (m, 1-m)))[..., None]; x, y = be(L['xb'][w], L['kx'][w]), be(L['yb'][w], L['ky'][w])
    fw = (L['fw'][w][..., None, None]*(1+L['dfw']*torch.randn(x.shape, device=x.device, generator=gen))).clamp(0, .5); m = [v[:, :, None] for v in e]; s = fac*((1-fw)*((1-x)*((1-y)*m[0]+y*m[1])+x*m[2])+fw*torch.exp(-3e-3*b-P.TE/1000-P.TM/4000))
    sd = VOX*noise/torch.sqrt(P.share*A.TBUD/A.shot_time(P.TE, P.TM, P.prep, s.device)); z = lambda: torch.randn(s.shape, device=s.device, generator=gen)*sd; return torch.sqrt((s+z())**2+z()**2), sd
def quadf(F_): i, j = torch.triu_indices(F_.shape[-1], F_.shape[-1]); return torch.cat([F_, F_[..., i]*F_[..., j]], -1)
def solve(a, ridge): m = a.mean(1); z = (a-m[:, None]).flatten(0, 1); C = z.T@z/len(z); return [torch.linalg.solve(C+r*torch.eye(len(C), device=C.device).double(), m[1]-m[0]) for r in ridge]
def learn(tr, te):
    """same learner for every arm: linear or quadratic discriminant, ridge and form chosen on held-out training patients"""
    st = lambda a: (a.flatten(0, 1).mean(0), a.flatten(0, 1).std(0)+1e-9); best = (-1,); h = tr.shape[1]*4//5; mu, sd = st(tr); tr, te = [((v-mu)/sd).clamp(-6, 6).double() for v in (tr, te)]
    for q in (lambda v: v, quadf):
        a = q(tr); mu, sd = st(a); a = (a-mu)/sd
        for r, v in zip(RIDGE, solve(a[:, :h], RIDGE)):
            s = F.rank_auc(*(a[:, h:]@v))
            if s > best[0]: best = (s, q, r)
    a = best[1](tr); mu, sd = st(a); v = solve((a-mu)/sd, (best[2],))[0]; return F.rank_auc(*(((best[1](te)-mu)/sd)@v))
def features(X, sd, vox=None):
    """X (2,n,V,M) -> feature sets; overall signal scale removed, noise variance subtracted"""
    m = X.mean(2); lm = torch.log(m); lm = (lm-lm.mean(-1, keepdim=True))[..., :-1]; z = X-m[:, :, None]; C = torch.einsum('cnvi,cnvj->cnij', z, z)/(X.shape[2]-1); d = (torch.diagonal(C, dim1=2, dim2=3)-sd**2).clamp(min=.05*sd**2); lv = .5*torch.log(d)-torch.log(m)
    R = C/torch.sqrt(d[..., None]*d[..., None, :]); i, j = torch.triu_indices(X.shape[-1], X.shape[-1], 1); co = R[..., i, j].clamp(-1.5, 1.5); q = torch.quantile(X, torch.tensor([.1, .5, .9], device=X.device), dim=2); hi = torch.log((q/m).clamp(min=1e-2)).permute(1, 2, 0, 3).flatten(2)
    out = dict(mean=lm, var=torch.cat([lm, lv], -1), hist=torch.cat([lm, lv, hi], -1), cov=torch.cat([lm, lv, co], -1))
    lx = torch.log(X.clamp(min=1e-3)); lx = quadf((lx-lx.mean(-1, keepdim=True))[..., :-1])
    if vox is None: a = lx[:, :, :20].flatten(1, 2); mu, s = a.flatten(0, 1).mean(0), a.flatten(0, 1).std(0); vox = (mu, s, solve(((a-mu)/s).double(), (1e-2,))[0].float())
    h = ((lx-vox[0])/vox[1])@vox[2]; out['habitat'] = torch.cat([lm, h.mean(2)[..., None], h.std(2)[..., None], torch.quantile(h, torch.tensor([.1, .5, .9], device=X.device), dim=2).permute(1, 2, 0)], -1); return out, vox
def evaluate(P, target, env, seed, nw, nte, ntr, dev, hd, V=V0, kind='main', widen=.25, direct=False, noise=1., arms=ARMS):
    C = env.coef(P.g, P.prep); te, tr = lesions(target, nw, nte, seed, seed+1, widen, hd, kind, dev), lesions(target, nw, ntr, seed, seed+2, widen, hd, kind, dev); out = {k: [] for k in arms}; D = None
    if direct:
        D = []; 
        for v in te['raw']:
            h = []; Xf = v.reshape(-1, 9)
            for c in range(0, len(Xf), 240): Q, W = B.make_bank(Xf[c:c+240], 6000, dev, seed+c, chunk=120); h.append(B.signal(Q, W, P.g, P.prep, chunk=24)); del Q, W
            D.append(torch.cat(h).view(nw, 2, nte, -1))
        out.update({k+'|direct': [] for k in arms})
    for w in range(nw):
        g = torch.Generator(device=dev).manual_seed(seed*1000+w); X, sd = voxels(tr, w, P, C, V, g, noise=noise); ftr, vox = features(X, sd); st = g.get_state()
        for nm, d in (('', None),)+((('|direct', D),) if direct else ()):
            g.set_state(st); fte = features(*voxels(te, w, P, C, V, g, d, noise), vox)[0]
            for k in arms: out[k+nm].append(learn(ftr[k], fte[k]))
    return {k: np.array(v) for k, v in out.items()}
def compare(s, seed=1, nb=2000):
    r = dict(worst={k: S.cv(v) for k, v in s.items()}, mean={k: float(v.mean()) for k, v in s.items()}); base = max((k for k in s if k != 'cov'), key=lambda k: r['worst'][k]); rng = np.random.default_rng(seed); n = len(s['cov']); d = [S.cv(s['cov'][i])-S.cv(s[base][i]) for i in rng.integers(0, n, (nb, n))]; r.update(best_known=base, gain=r['worst']['cov']-r['worst'][base], ci=[float(v) for v in np.percentile(d, [100*ALPHA/2, 100*(1-ALPHA/2)])]); return r
def main():
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=('dev', 'dev2', 'sealed'), required=True); p.add_argument('--target', required=True); p.add_argument('--seed', type=int, required=True); p.add_argument('--out', required=True); p.add_argument('--nt', type=int, default=3072); p.add_argument('--worlds', type=int, default=0); p.add_argument('--protocols', default='results/09_design.json'); a = p.parse_args(); assert not os.path.exists(a.out), 'already used'; dev, t0 = 'cuda', time.time(); say = lambda *x: print(round(time.time()-t0), *x, flush=True)
    env = S.Env(a.nt, 4000, a.seed, dev); say('bank'); pr = {k: K.proto(v, dev) for k, v in json.load(open(a.protocols))[a.target].items()}; r = dict(target=a.target, args=vars(a)); sm = lambda s: {k: round(S.cv(v), 3) for k, v in s.items()}; n = a.worlds
    if a.mode == 'dev2':   # decoy drawn exactly like a tumour, a control without any effect, and nearly uniform mixing
        r['cells'] = {}
        for kind, V in (('matched', 100), ('noeffect', 100), ('uniform', 100), ('matched', 30)): s = evaluate(pr['best'], a.target, env, a.seed*7+9, n or 48, 300, 1000, dev, 1., V, kind); r['cells'][f'{kind}_V{V}'] = compare(s, nb=200); say(kind, V, 'worst', sm(s), 'mean', {k: round(float(v.mean()), 3) for k, v in s.items()})
        r['verdict'] = 'DEV'
    elif a.mode == 'dev':
        r['cells'] = {}
        for nm, P in (('best', pr['best']), ('general', pr['general'])):
            for hd, V, no in ((1., 100, 1.), (.3, 100, 1.))+(((0., 100, 1.), (1., 30, 1.), (1., 300, 1.), (1., 100, .25)) if nm == 'best' else ()): s = evaluate(P, a.target, env, a.seed*7+3, n or 48, 300, 1000, dev, hd, V, noise=no); r['cells'][f'{nm}_decoy{hd}_V{V}_noise{no}'] = compare(s, nb=200); say(nm, hd, V, no, sm(s))
        s = evaluate(pr['best'], a.target, env, a.seed*7+5, n or 24, 300, 1000, dev, 0., kind='planted'); r['planted'] = compare(s, nb=200); say('planted', sm(s)); r['verdict'] = 'DEV'
    else:
        P = pr['best']; r['null'] = {k: float(v.mean()) for k, v in evaluate(P, a.target, env, a.seed+100, n or 40, 300, 1000, dev, 1., kind='null').items()}; r['planted'] = compare(evaluate(P, a.target, env, a.seed+150, n or 40, 300, 1000, dev, 0., kind='planted'), nb=200); q = evaluate(P, a.target, env, a.seed+200, n or 24, 40, 1000, dev, 1., direct=True); g = lambda z: float((q['cov'+z]-q['mean'+z]).mean()); r['direct_check'] = dict(direct=g('|direct'), surrogate=g(''))
        r['gates'] = dict(G0=all(G0[0] <= v <= G0[1] for v in r['null'].values()), G1=abs(g('|direct')-g('')) <= G_DIRECT, G2=r['planted']['worst']['cov']-r['planted']['worst']['mean'] >= G_POS); say(r['null'], r['direct_check'], r['gates'])
        if not all(r['gates'].values()): r['verdict'] = 'VOID'
        else:
            for hd in DECOY: r[f'decoy{hd}'] = compare(evaluate(P, a.target, env, a.seed+1000, n or 200, 400, 1500, dev, hd)); say(hd, r[f'decoy{hd}'])
            r['pass'] = {str(h): r[f'decoy{h}']['gain'] >= MIN_GAIN and r[f'decoy{h}']['ci'][0] > 0 for h in DECOY}; r['verdict'] = 'PASS' if all(r['pass'].values()) else 'FAIL'
    r['seconds'] = time.time()-t0; json.dump(r, open(a.out, 'w'), indent=1); say('DONE', r['verdict'], r.get('pass'))
if __name__ == '__main__': main()
