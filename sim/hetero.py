"""Sequences designed for the spread between voxels of one lesion instead of the lesion average.
preregistration: results/12_PREREGISTRATION.md ; output: results/12_design_<target>.json, results/12_seal_<target>.json"""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, autoseq as A, storage as S, freeseq as F, covary as C
MIN_GAIN, ALPHA, G_DIRECT, G0, G_GRAD, V0, NW = .05, .05/9, .015, (.45, .55), (.8, 1.25), 100, 200
READ = ('mean', 'var', 'hist', 'cov')
def noise_sd(ct, ci, share): return C.VOX/torch.sqrt(share*A.TBUD/ct.shot(ci))
def fractions(L, w, V, gen):
    be = lambda m, k: (lambda a, c: a/(a+c))(*(torch._standard_gamma((k*v)[..., None].expand(-1, -1, V).contiguous().clamp(min=.01), generator=gen)+1e-6 for v in (m, 1-m)))[..., None]; x, y = be(L['xb'][w], L['kx'][w]), be(L['yb'][w], L['ky'][w]); return x, y, (L['fw'][w][..., None, None]*(1+L['dfw']*torch.randn(x.shape, device=x.device, generator=gen))).clamp(0, .5)
def clean(ends, T2, fr, bv, ct, ci):
    """voxel signals (2,n,V,M) without noise from the three end-member signals"""
    x, y, fw = fr; m = [(e.clamp(min=1e-3)*torch.exp(-ct.TE[ci]/t))[:, :, None] for e, t in zip(ends, T2)]; return ct.fac[ci]*((1-fw)*((1-x)*((1-y)*m[0]+y*m[1])+x*m[2])+fw*ct.fww[ci]*torch.exp(-3e-3*bv-ct.TE[ci]/1000-ct.TM[ci]/4000))
def moments(X, sd):
    """log mean and log noise-corrected spread relative to the mean"""
    m = X.mean(2); return torch.log(m), .5*torch.log((X.var(2)-sd**2).clamp(min=.05*sd**2))-torch.log(m)
def stats(L, Cf, bv, ct, ci, share, seed, spread, n=None):
    """per-world class difference and covariance of [log mean, log spread]; spread off reproduces the usual average-only design"""
    nw = len(L['T2'][0]); D, K = [], []; sd = noise_sd(ct, ci, share)
    for w in range(nw):
        g = torch.Generator(device=Cf.device).manual_seed(seed*100+w); fr = fractions(L, w, V0, g); s = clean([p[w]@Cf for p in L['poly']], [t[w] for t in L['T2']], fr, bv, ct, ci); z = lambda: torch.randn(s.shape, device=s.device, generator=g)*sd; a, b = moments(torch.sqrt((s+z())**2+z()**2), sd); f = torch.cat([a, b], -1) if spread else a; mu = f.mean(1); Z = (f-mu[:, None]).flatten(0, 1); D.append(mu[1]-mu[0]); K.append(Z.T@Z/(len(Z)-2))
    D, K = torch.stack(D), torch.stack(K); M = len(ci); K[:, :M, :M] += 4.; return D, K
def auc2(D, K): D, K = D.double(), K.double(); return torch.special.ndtr(torch.sqrt((D*torch.linalg.solve(K+1e-7*torch.eye(K.shape[-1], device=K.device).double(), D)).sum(-1).clamp(min=1e-9)/2)).float()
def pick(st, sv, M, size, pool, warm=()):
    """greedy + swaps over images; each image brings its mean and, if present, its spread"""
    D, K = st; two = D.shape[1] == 2*M; dev = D.device; pool = torch.tensor(pool, device=dev)
    def ev(I, s=st):
        out = []
        for J in I.split(2000): f = torch.cat([J, J+M], 1) if two else J; out.append(torch.sort(auc2(s[0][:, f], s[1][:, f[:, :, None], f[:, None, :]]), 0).values[:round(len(s[0])*.25)].mean(0))
        return torch.cat(out)
    v1 = ev(pool[:, None]); begin = [pool[i][None] for i in torch.topk(v1, 5).indices.tolist()]+[torch.tensor(w, device=dev) for w in warm]; sols = []
    for cur in begin:
        cv = ev(cur[None])[0].item() if len(cur) == size else 0.
        while True:
            if len(cur) < size: opts = [torch.cat([cur.expand(len(pool), -1), pool[:, None]], 1)]
            else: opts = [torch.cat([cur[torch.arange(size, device=dev) != j].expand(len(pool), -1), pool[:, None]], 1) for j in range(size)]
            nb, nx = (0. if len(cur) < size else cv+2e-4), None
            for o in opts:
                e = torch.where((torch.sort(o, 1).values.diff(dim=1) != 0).all(1), ev(o), torch.zeros(len(o), device=dev)); j = e.argmax()
                if e[j] > nb: nb, nx = e[j].item(), o[j]
            if nx is None: break
            cur, cv = nx, nb
        sols.append(cur)
    best = max(sols, key=lambda c: ev(c[None], sv)[0].item()); return best.tolist(), ev(best[None])[0].item(), ev(best[None], sv)[0].item()
def objective(L, Cf, bv, ct, p, share, seed, spread): return A.cvar(auc2(*stats(L, Cf, bv, ct, p.ci, share, seed, spread)))
def climb(env, val, L, Lv, p0, spread, steps=100, lr=.03):
    ct = env.ct; still = (p0.g.abs().amax(1) == 0)[:, None]; th = torch.atanh((p0.g/B.GMAX).clamp(-.97, .97)).detach().requires_grad_(True); al = torch.log(p0.share+1e-4).detach().requires_grad_(True); opt = torch.optim.Adam([dict(params=[th], lr=lr), dict(params=[al], lr=.05)]); sc = lambda e, l, p: objective(l, e.coef(p.g, p.ci), B.bvalue(p.g), ct, p, p.share, 11, spread).item()
    with torch.no_grad(): best = (sc(val, Lv, p0), p0); hist = [best[0]]
    for it in range(steps):
        g = B.shape(th, ct.mask[p0.ci])*~still; Sd = env.raw(g.detach(), p0.ci).detach().requires_grad_(True); J = objective(L, env.pinv@Sd, B.bvalue(g), ct, p0, torch.softmax(al, 0), 12, spread); opt.zero_grad(); (-J).backward(retain_graph=True); g.backward(B.signal_grad(env.Q, env.W, g.detach(), p0.ci.tolist(), Sd.grad))
        for q in opt.param_groups: q['lr'] = q.setdefault('lr0', q['lr'])*(.5+.5*np.cos(np.pi*it/steps))+1e-5
        opt.step()
        if it % 20 == 19:
            with torch.no_grad(): p = F.Proto((B.shape(th, ct.mask[p0.ci])*~still).detach().clone(), p0.ci, torch.softmax(al, 0).detach().clone()); v = sc(val, Lv, p); hist.append(v)
            if v > best[0]: best = (v, p)
    return best[1], hist
def gradcheck(env, L, p, spread, eps=1.):
    ct = env.ct; g = p.g.clone().requires_grad_(True); Sd = env.raw(p.g, p.ci).clone().requires_grad_(True); f = lambda s, g_: auc2(*stats(L, env.pinv@s, B.bvalue(g_), ct, p.ci, p.share, 12, spread)).mean(); f(Sd, g).backward(); G = g.grad+B.signal_grad(env.Q, env.W, p.g, p.ci.tolist(), Sd.grad); m = ct.mask[p.ci]; u = G*m; u = u-u.sum(1, keepdim=True)/m.sum(1, keepdim=True)*m; u = u/u.norm(); h = lambda e: f(env.raw(p.g+e*u, p.ci), p.g+e*u).item(); return (h(eps)-h(-eps))/(2*eps)/(G*u).sum().item()
def evaluate(arms, target, env, seed, nw, nte, ntr, V=V0, kind='matched', widen=.25, direct=False, read=READ):
    """per-world AUC for every protocol and every reader; one common learner"""
    dev, ct = env.dev, env.ct; te, tr = C.lesions(target, nw, nte, seed, seed+1, widen, 1., kind, dev), C.lesions(target, nw, ntr, seed, seed+2, widen, 1., kind, dev); out = {}; raw = {k: [] for k in arms}
    if direct:
        for v in te['raw']:
            h = {k: [] for k in arms}; Xf = v.reshape(-1, 9)
            for c in range(0, len(Xf), 240):
                Q, W = F.make_bank(Xf[c:c+240], 6000, dev, seed+c, ct, chunk=120)
                for k, p in arms.items(): h[k].append(B.signal(Q, W, p.g, p.ci.tolist(), chunk=24))
                del Q, W
            for k in arms: raw[k].append(torch.cat(h[k]).view(nw, 2, nte, -1))
    for k, p in arms.items():
        bv, Cf, sd = B.bvalue(p.g), env.coef(p.g, p.ci), noise_sd(ct, p.ci, p.share)
        def img(L, w, g, ends): s = clean(ends, [t[w] for t in L['T2']], fractions(L, w, V, g), bv, ct, p.ci); z = lambda: torch.randn(s.shape, device=dev, generator=g)*sd; return torch.sqrt((s+z())**2+z()**2)
        for w in range(nw):
            g = torch.Generator(device=dev).manual_seed(seed*1000+w); ftr, vox = C.features(img(tr, w, g, [q[w]@Cf for q in tr['poly']]), sd); st = g.get_state()
            for nm, ends in (('', [q[w]@Cf for q in te['poly']]),)+((('|direct', [d[w] for d in raw[k]]),) if direct else ()):
                g.set_state(st); fte = C.features(img(te, w, g, ends), sd, vox)[0]
                for r in (read[k] if isinstance(read, dict) else read): out.setdefault(f'{k}/{r}{nm}', []).append(C.learn(ftr[r], fte[r]))
    return {k: np.array(v) for k, v in out.items()}
def controls(seed, dev, n=64): r = np.random.default_rng(seed); return F.Controls(F.known_controls()+[F.random_control(r) for _ in range(n)], dev), r
def design(a, dev, say):
    ct, rng = controls(a.seed, dev, a.controls); nkc = len(F.known_controls()); Gk, Ik, name = F.atoms_known(ct); If = torch.arange(nkc, len(ct.c), device=dev).repeat_interleave(6); G, I = torch.cat([Gk, F.random_waves(ct, If, rng)]), torch.cat([Ik, If]); nk, M = len(Gk), len(G); bv = B.bvalue(G); env, val = F.Env(a.nt, a.spins, a.seed, dev, ct), F.Env(a.nt, a.spins, a.seed+500, dev, ct); CA, CB = env.coef(G, I), val.coef(G, I); say('banks', nk, M); nw = a.worlds
    L, Lv = [C.lesions(a.target, nw, 250, a.seed*7+i, a.seed*7+100*(i+1), .25, 1., 'matched', dev) for i in (0, 1)]; r = dict(target=a.target, args=vars(a), picks={}); arms = {'best09': from09(a.target, ct, dev)}
    for spread in (False, True):
        cand = []
        for k in (2, 3, 4, 6):
            sh = torch.full((M,), 1/k, device=dev)
            with torch.no_grad(): st, sv = stats(L, CA, bv, ct, I, sh, 1, spread), stats(Lv, CB, bv, ct, I, sh, 2, spread)
            for pn, pool in (('known', list(range(nk))), ('all', list(range(M)))): j, s1, s2 = pick(st, sv, M, k, pool, warm=[c[2] for c in cand if c[3] == k and c[1] == 'known']); cand.append((s2, pn, j, k)); say('spread' if spread else 'mean', k, pn, round(s1, 3), round(s2, 3), [name[i] if i < nk else ('free', round(float(bv[i])), ct.c[int(I[i])].TE) for i in j])
            del st, sv
        for pn in ('known', 'all'): s, _, j, k = max(c for c in cand if c[1] == pn); arms[('het_' if spread else 'avg_')+pn] = F.Proto(G[j], I[j], torch.full((k,), 1/k, device=dev)); r['picks'][('het_' if spread else 'avg_')+pn] = dict(val=s, size=k)
    r['gradcheck'] = {k: gradcheck(env, L, arms[k], k[:3] == 'het') for k in ('avg_known', 'het_known')}; say('gradcheck', r['gradcheck']); assert all(G_GRAD[0] < v < G_GRAD[1] for v in r['gradcheck'].values()), 'climbing gradient is wrong'
    for k in ('avg_known', 'het_known', 'het_all'): arms[k+'_free'], h = climb(env, val, L, Lv, arms[k], k[:3] == 'het'); say(k+'_free', [round(v, 4) for v in h])
    r['protocols'] = {k: p.dump(ct) for k, p in arms.items()}; del env.Q, env.W; torch.cuda.empty_cache(); e = evaluate(arms, a.target, val, a.seed*7+300, 80, 250, 800); r['dev'] = {k: S.cv(v) for k, v in e.items()}; say('dev', {k: {q: round(r['dev'][f'{k}/{q}'], 3) for q in READ} for k in arms})
    # readers and protocols are frozen here, before the sealed run
    top = lambda names, rd=READ: max((f'{k}/{q}' for k in names for q in rd), key=lambda z: r['dev'][z]); r['frozen'] = dict(average=top(GROUP['rival'], ('mean',)), rival=top(GROUP['rival']), known=top(GROUP['known']), free=top(GROUP['free'])); say('frozen', {k: (v, round(r['dev'][v], 3)) for k, v in r['frozen'].items()}); return r
GROUP = dict(rival=('best09', 'avg_known', 'avg_known_free'), known=('het_known',), free=('het_known_free', 'het_all', 'het_all_free')); TESTS = (('rival', 'average'), ('known', 'rival'), ('free', 'rival'), ('free', 'known'))
def find(ct, d): q = F.Ctl(d['TE'], tuple(d['sto']), tuple(d['rf']), d['sat'], d['hold'], tuple(d['water']), tuple(d['srf']), d['known']); return ct.c.index(q)
def from09(target, ct, dev):
    """the frozen step 9 protocol for this target, expressed with the control table used here"""
    v = json.load(open('results/09_design.json'))[target]['best']; on = (1,)*12; pre = {'none': (F.OFF, False), 'sto': (F.OFF, False), 'long': (F.OFF, True), 'long+sto': (F.OFF, True), 'mt50': ((0,)*10+(1, 1), False), 'mt300': (on, False), 'mt300+sto': (on, False)}; ci = [ct.c.index(F.Ctl(TE, (TM,) if TM else (), pre[p.split('@')[0]][0], -1, pre[p.split('@')[0]][1], (), (0,)*int(TM/F.SSEG), True)) for p, TE, TM in zip(v['prep'], v['TE'], v['TM'])]; f = lambda x: torch.tensor(x, dtype=torch.float32, device=dev); sh = f(v['share']); return F.Proto(f(v['g']), torch.tensor(ci, device=dev), sh/sh.sum())
def sealed(a, dev, say):
    d = json.load(open(a.design)); fz = d['frozen']; ct = controls(d['args']['seed'], dev, d['args']['controls'])[0]; f = lambda v: torch.tensor(v, dtype=torch.float32, device=dev); arms, read = {}, {}
    for z in fz.values(): k, q = z.split('/'); v = d['protocols'][k]; arms[k] = F.Proto(f(v['g']), torch.tensor([find(ct, c) for c in v['ctl']], device=dev), f(v['share'])/sum(v['share'])); read.setdefault(k, []); read[k] += [q] if q not in read[k] else []
    env = F.Env(a.nt, a.spins, a.seed, dev, ct); r = dict(target=a.target, args=vars(a), frozen=fz); ev = lambda s, n, te, tr, **k: evaluate(arms, a.target, env, s, n, te, tr, read=read, **k); r['noeffect'] = {k: float(v.mean()) for k, v in ev(a.seed+100, 60, 250, 800, kind='noeffect').items()}; q = ev(a.seed+200, 20, 40, 800, direct=True); g = lambda x, y, z: float((q[fz[x]+z]-q[fz[y]+z]).mean()); r['direct_check'] = {f'{x}-{y}': [g(x, y, '|direct'), g(x, y, '')] for x, y in TESTS}
    r['gates'] = dict(G0=all(G0[0] <= v <= G0[1] for v in r['noeffect'].values()), G1=all(abs(u-v) <= G_DIRECT for u, v in r['direct_check'].values())); say(r['noeffect'], r['direct_check'], r['gates'])
    if not all(r['gates'].values()): r['verdict'] = 'VOID'; return r
    rng = np.random.default_rng(1)
    def table(s): n = len(next(iter(s.values()))); ii = [rng.integers(0, n, n) for _ in range(2000)]; return dict(worst={k: S.cv(s[z]) for k, z in fz.items()}, mean={k: float(s[z].mean()) for k, z in fz.items()}, diff={f'{x}-{y}': dict(gain=S.cv(s[fz[x]])-S.cv(s[fz[y]]), ci=[float(v) for v in np.percentile([S.cv(s[fz[x]][i])-S.cv(s[fz[y]][i]) for i in ii], [100*ALPHA/2, 100*(1-ALPHA/2)])]) for x, y in TESTS}, per_world={k: s[z].round(4).tolist() for k, z in fz.items()})
    r['main'] = table(ev(a.seed+1000, NW, 400, 1200)); say({k: v for k, v in r['main'].items() if k != 'per_world'}); r['uniform'] = table(ev(a.seed+2000, 80, 250, 800, kind='uniform')); r['few_voxels'] = table(ev(a.seed+3000, 80, 250, 800, V=30)); r['pass'] = {k: v['gain'] >= MIN_GAIN and v['ci'][0] > 0 for k, v in r['main']['diff'].items()}; r['verdict'] = 'PASS' if r['pass']['known-rival'] or r['pass']['free-rival'] else 'FAIL'; return r
def main():
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=('design', 'sealed'), required=True); p.add_argument('--target', required=True); p.add_argument('--seed', type=int, required=True); p.add_argument('--out', required=True); p.add_argument('--design'); p.add_argument('--nt', type=int, default=3072); p.add_argument('--spins', type=int, default=3000); p.add_argument('--controls', type=int, default=64); p.add_argument('--worlds', type=int, default=48); a = p.parse_args(); assert not os.path.exists(a.out), 'already used'
    t0 = time.time(); say = lambda *x: print(round(time.time()-t0), *x, flush=True); r = (design if a.mode == 'design' else sealed)(a, 'cuda', say); r['seconds'] = time.time()-t0; json.dump(r, open(a.out, 'w'), indent=1); say('DONE', r.get('verdict'), r.get('pass'))
if __name__ == '__main__': main()
