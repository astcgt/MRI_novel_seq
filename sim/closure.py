"""Does any free waveform or control schedule measure something the known building blocks do not? (ceiling, closure, novelty search)
preregistration: results/10_PREREGISTRATION.md ; output: results/10_<target>.json
Naive = linear prediction from known measurements. Mentor = the exact simulator, run twice with independent trajectories: a residual counts
as novel only if both runs agree on it, so Monte Carlo noise cannot pass as novelty."""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, autoseq as A, storage as S, freeseq as F
G_BIAS, G_RMS, G_SURR, G_GRAD, G_POS, G_DUP = .003, .010, .012, (.8, 1.25), 1., 1.   # gates; any miss = VOID
MAX_CEIL, MAX_DIM, MIN_GAIN = .02, 1, .05
KS, QS, SHARE = (2, 4, 6, 8, 12, 16, 24), (1, 8, 30), 6
NAMES = ('R', 'f', 'kap', 'Di', 'De', 'Fi', 'Fe', 'kba', 'T1')
unit = lambda nv, ct, ci: nv/(A.TBUD/SHARE/ct.shot(ci))   # log-noise variance when one image takes 1/6 of the 2 minutes
def center(L): g = torch.log(L); return (g-g.mean(2, keepdim=True)).flatten(1, 2).double()
def crosscheck(dev):
    """same tissues through the older storage-period code"""
    X = B.sobol(128, 5)[:96]; ct = F.Controls(F.known_controls(), dev); mp = {(100., (), 0, False): 'none', (100., (), 0, True): 'long', (100., (), 12, False): 'mt300', (72., (100.,), 0, False): 'sto@72_100', (72., (100.,), 12, False): 'mt300+sto@72_100'}
    ix = [(i, mp[k]) for i, c in enumerate(ct.c) if (k := (c.TE, c.sto, sum(c.rf), c.hold)) in mp]; g = torch.stack([v for i, _ in ix for v in (torch.zeros(B.NN, device=dev), B.classic('pgse_long', ct.c[i].TE, sum(ct.c[i].sto), 1, 1000, dev))]); a = [i for i, _ in ix for _ in (0, 1)]; b = [B.PREP.index(p) for _, p in ix for _ in (0, 1)]
    Q, W = F.make_bank(X, 16000, dev, 31, ct, chunk=48); s1 = B.signal(Q, W, g, a, chunk=8); del Q, W; Q, W = S.make_bank(X, 16000, dev, 32, chunk=48); s2 = B.signal(Q, W, g, b, chunk=8); e = (s1-s2).cpu().numpy(); return dict(bias=float(np.abs(e.mean(0)).max()), rms=float(np.sqrt((e**2).mean(0)).max()))
def surrogate_check(env, g, ci, dev):
    X = B.sobol(256, 77)[100:196]; Q, W = F.make_bank(X, 10000, dev, 41, env.ct, chunk=48); d = B.signal(Q, W, g, ci.tolist(), chunk=8); e = (torch.tensor(A.poly(X), device=dev)@env.coef(g, ci)-d).cpu().numpy(); r = np.sqrt((e**2).mean(0)); return dict(rms_median=float(np.median(r)), rms_max=float(r.max()), bias_max=float(np.abs(e.mean(0)).max()))
class Naive:
    """linear prediction, per world, from a library of measurements with given log-noise variance"""
    def __init__(s, Zk, nk): s.Z = Zk; n = Zk.shape[1]; s.K = torch.einsum('wni,wnj->wij', Zk, Zk)/n+torch.diag_embed(nk.double())+1e-12*torch.eye(Zk.shape[2], device=Zk.device).double(); s.ch = torch.linalg.cholesky(s.K)
    def beta(s, Za): return torch.cholesky_solve(torch.einsum('wni,wna->wia', s.Z, Za)/Za.shape[1], s.ch)
    def novelty(s, ZaA, ZaB, ZkB, u): b = s.beta(ZaA); rA, rB = ZaA-s.Z@b, ZaB-ZkB@b; return (rA*rB).mean(1)/u, rB
    def var(s, Za): c = torch.einsum('wni,wna->wia', s.Z, Za)/Za.shape[1]; return (Za**2).mean(1)-(c*torch.cholesky_solve(c, s.ch)).sum(1)
def direct_novelty(naive, w, Gk, Ik, Gn, ci, ct, u, dev, nw=8, n=16):
    """novelty of optimised atoms with both signals simulated directly (no surrogate), two independent runs; prediction weights stay as fitted"""
    q = {k: v[:nw, :, :n] for k, v in w['q'].items()}; X = np.concatenate([v[:nw, :, :n].reshape(-1, 9) for v in w['raw'][:2]]); G, I = torch.cat([Gk, Gn]), torch.cat([Ik, ci]); bv = B.bvalue(G); R = []
    b = torch.cholesky_solve(naive.cross, naive.ch)[:nw]
    for sd in (51, 52):
        h = []
        for c in range(0, len(X), 128): Q, W = F.make_bank(X[c:c+128], 6000, dev, sd*100+c, ct, chunk=64); h.append(torch.cat([B.signal(Q, W, G[i:i+32], I[i:i+32].tolist(), chunk=16) for i in range(0, len(G), 32)], 1)); del Q, W
        h = torch.cat(h).view(2, nw, 2, n, -1); Z = center(F.compose(h[0], h[1], q, bv, ct, I)); R.append(Z[:, :, len(Gk):]-Z[:, :, :len(Gk)]@b)
    return (R[0]*R[1]).mean(1)*n/(n-1)/u[:nw]
def dims(C, nv, M_time):
    """independent quantities above noise when the fixed 2 minutes are shared equally by all images in the pool"""
    d = 1/torch.sqrt(nv*M_time); return torch.linalg.eigvalsh(d[:, :, None]*C*d[:, None, :]).flip(-1)
def greedy(st, q, kmax):
    D, C, nv = (v.double() for v in st); R = C+torch.diag_embed(nv/q**2)+4.; D = D.clone(); d2 = torch.zeros(len(D), device=D.device).double(); out, sc = [], []
    for _ in range(kmax):
        r = torch.diagonal(R, dim1=1, dim2=2).clamp(min=1e-14); c = d2[:, None]+D**2/r; v = torch.sort(torch.special.ndtr(torch.sqrt(c.clamp(min=0)/2)), 0).values[:round(len(D)*.25)].mean(0)
        if out: v[out] = 0
        j = int(v.argmax()); out.append(j); sc.append(float(v[j])); d2 = c[:, j]; f = R[:, :, j]/r[:, j, None]; D = D-f*D[:, j, None]; R = R-f[:, :, None]*R[:, None, j]
    return out, sc
def run(a, dev, say):
    rng = np.random.default_rng(a.seed); r = dict(target=a.target, args=vars(a)); r['crosscheck'] = crosscheck(dev); say('crosscheck', r['crosscheck']); ct = F.Controls(F.known_controls()+[F.random_control(rng) for _ in range(a.controls)], dev); nkc = len(F.known_controls())
    env, val = F.Env(a.nt, a.spins, a.seed, dev, ct), F.Env(a.nt, a.spins, a.seed+500, dev, ct); say('banks', round(torch.cuda.max_memory_allocated()/2**30, 1), 'GB', len(ct.pk), len(ct.sk))
    Gk, Ik, name = F.atoms_known(ct); If = torch.arange(nkc, len(ct.c), device=dev).repeat_interleave(a.waves); Gf = F.random_waves(ct, If, rng); nk = len(Gk); r['surrogate'] = surrogate_check(env, Gf[::max(1, len(Gf)//64)], If[::max(1, len(If)//64)], dev); say('atoms', nk, len(Gf), 'surrogate', r['surrogate'])
    G, I = torch.cat([Gk, Gf]), torch.cat([Ik, If]); bv = B.bvalue(G); CA, CB = env.coef(G, I), val.coef(G, I); w1 = F.world(a.target, a.worlds, 500, a.seed*7, a.seed*7+1, .25, dev); LA, LB = F.images(w1, CA, bv, ct, I), F.images(w1, CB, bv, ct, I); ZA, ZB = center(LA), center(LB); st = F.lda(LA); u = unit(st[2], ct, I).double(); K = slice(0, nk)
    # gates: a new physical dimension must be seen, a repeated image must not
    nomt = [i for i in range(nk) if name[i][0] == 'none' and name[i][2] == 0]   # storage periods carry exchange with the bound pool, so they are not MT-free
    mt = name.index(('mt300', 72., 0, 'b0', 0)); low = lambda ix: st[2][:, ix]/QS[-1]**2
    r['positive'] = float(Naive(ZA[:, :, nomt], low(nomt)).novelty(ZA[:, :, [mt]], ZB[:, :, [mt]], ZB[:, :, nomt], u[:, [mt]])[0].mean()); allk = Naive(ZA[:, :, K], low(K)); r['duplicate'] = float(allk.novelty(ZA[:, :, [mt]], ZB[:, :, [mt]], ZB[:, :, K], u[:, [mt]])[0].mean())
    # what a good known protocol, and what the whole known pool, cannot predict
    w2 = F.world(a.target, 96, 150, a.seed*7+50, a.seed*7+51, .25, dev); s2, sv = F.lda(F.images(w2, CA, bv, ct, I)), F.lda(F.images(F.world(a.target, 96, 150, a.seed*7+60, a.seed*7+61, .25, dev), CB, bv, ct, I)); sub = lambda s, ix: (s[0][:, ix], s[1][:, ix][:, :, ix], s[2][:, ix]); ts = ct.shot(I); kn = torch.arange(nk, device=dev); bestk, sc = F.pick(sub(s2, kn), sub(sv, kn), ts[kn]); say('best known', sc, [name[i] for i in bestk])
    p0 = F.Proto(G[bestk], I[bestk], torch.full((len(bestk),), 1/len(bestk), device=dev)); r['gradcheck'] = F.gradcheck(env, w2, p0); r['gates'] = dict(bias=r['crosscheck']['bias'] <= G_BIAS, rms=r['crosscheck']['rms'] <= G_RMS, surrogate=r['surrogate']['rms_median'] <= G_SURR, positive=r['positive'] > G_POS, duplicate=r['duplicate'] < G_DUP, grad=G_GRAD[0] < r['gradcheck'] < G_GRAD[1]); say('gates', r['gates'], {k: r[k] for k in ('positive', 'duplicate', 'gradcheck')})
    if not all(r['gates'].values()): r['verdict'] = 'VOID'; return r
    fr = slice(nk, None); par = {k: torch.log(torch.tensor(w1['raw'][1][..., j], device=dev)) for j, k in enumerate(NAMES)}; par.update({k: w1['q'][k][..., 0].double() for k in ('x', 'Tt', 'Tb', 'fw')}); par = {k: (v-v.mean(2, keepdim=True)).flatten(1).double() for k, v in par.items()}
    corr = lambda R: {k: round(float(((R*v).mean(1)/(R.std(1)*v.std(1)+1e-12)).mean()), 2) for k, v in par.items()}; desc = lambda c: dict(TE=c.TE, sto=c.sto, rf=''.join(map(str, c.rf)), sat=c.sat, water=c.water, srf=''.join(map(str, c.srf))); r['novelty'] = {}
    for nm, nv in (('best6', Naive(ZA[:, :, bestk], u[:, bestk])), ('all_known', allk)):
        zk = bestk if nm == 'best6' else K; n, res = nv.novelty(ZA[:, :, fr], ZB[:, :, fr], ZB[:, :, zk], u[:, fr]); n = n.mean(0); o = torch.argsort(n, descending=True)
        r['novelty'][nm] = dict(quantiles={q: float(torch.quantile(n, q)) for q in (.1, .5, .9, 1.)}, above1=float((n > 1).double().mean()), top=[dict(novelty=round(float(n[i]), 3), b=round(float(bv[nk+i])), **desc(ct.c[int(I[nk+i])]), corr=corr(res[:, :, i])) for i in o[:8].tolist()]); say('novelty', nm, r['novelty'][nm]['quantiles'], r['novelty'][nm]['above1'], r['novelty'][nm]['top'][0])
    # push waveforms towards what the known pool cannot predict, then ask again
    top = []; seen = set()
    for i in o.tolist():
        c = int(I[nk+i])
        if c not in seen: seen.add(c); top.append(nk+i)
        if len(top) == 24: break
    ci = I[top]; g0 = G[top]; th = torch.atanh((g0/B.GMAX).clamp(-.97, .97)).detach().requires_grad_(True); opt = torch.optim.Adam([th], lr=.04); w3 = {**w1, 't': w1['t'][:, :, :150], 'b': w1['b'][:, :, :150], 'q': {k: v[:, :, :150] for k, v in w1['q'].items()}}; nv3 = Naive(center(F.images(w3, CA[:, K], bv[K], ct, I[K])), low(K)); gen = lambda: B.shape(th, ct.mask[ci]); hist = []
    for it in range(80):
        g = gen(); Sd = env.raw(g.detach(), ci).detach().requires_grad_(True); L = F.images(w3, env.pinv@Sd, B.bvalue(g), ct, ci); v = (nv3.var(center(L))/unit((1/L**2).mean((1, 2))*A.SD1**2, ct, ci)).mean(0); opt.zero_grad(); (-torch.log(v.clamp(min=1e-9)).sum()).backward(retain_graph=True); g.backward(B.signal_grad(env.Q, env.W, g.detach(), ci.tolist(), Sd.grad)); opt.step(); hist.append(float(v.mean()))
    Gn = gen().detach(); bn = B.bvalue(Gn); NA, NB = F.images(w1, env.coef(Gn, ci), bn, ct, ci), F.images(w1, val.coef(Gn, ci), bn, ct, ci); un = unit(F.lda(NA)[2], ct, ci).double(); zn = center(NA); n, res = allk.novelty(zn, center(NB), ZB[:, :, K], un); n = n.mean(0); allk.cross = torch.einsum('wni,wna->wia', allk.Z, zn)/zn.shape[1]; dn = direct_novelty(allk, w1, G[:nk], I[:nk], Gn, ci, ct, un, dev).mean(0); o = torch.argsort(n, descending=True)
    r['novelty']['ascended'] = dict(start=hist[0], end=hist[-1], replicated_max=float(n.max()), replicated_median=float(n.median()), direct_max=float(dn.max()), direct_median=float(dn.median()), direct_mean=float(dn.mean()), above1=float((n > 1).double().mean()), top=[dict(novelty=round(float(n[i]), 3), direct=round(float(dn[i]), 3), b=round(float(bn[i])), **desc(ct.c[int(ci[i])]), corr=corr(res[:, :, i]), g=[round(x, 1) for x in Gn[i].tolist()]) for i in o[:4].tolist()]); say('ascended', {k: v for k, v in r['novelty']['ascended'].items() if k != 'top'}, {k: v for k, v in r['novelty']['ascended']['top'][0].items() if k != 'g'})
    # add the ascended atoms to the free pool; dimension and ceiling
    G, I = torch.cat([G, Gn]), torch.cat([I, ci]); bv = B.bvalue(G); CA, CB = torch.cat([CA, env.coef(Gn, ci)], 1), torch.cat([CB, val.coef(Gn, ci)], 1); LA, LB = torch.cat([LA, NA], -1), torch.cat([LB, NB], -1); st = F.lda(LA); ZA, ZB = center(LA), center(LB); X = torch.einsum('wni,wnj->wij', ZA, ZB)/ZA.shape[1]; X = (X+X.transpose(1, 2))/2; ts = ct.shot(I); r['dims'] = {}
    for q in QS:
        ev = {k: dims(X[:, :m, :m], st[2][:, :m].double()*ts[:m].double()*m/A.TBUD/q**2, 1.) for k, m in (('known', nk), ('all', len(G)))}; r['dims'][q] = {k: float((v > 1).double().sum(1).mean()) for k, v in ev.items()}; r['dims'][q]['spectrum'] = {k: [float(x) for x in v[:, :12].mean(0)] for k, v in ev.items()}; say('dims', q, r['dims'][q])
    te, tr = F.world(a.target, a.worlds, 400, a.seed*7, a.seed*7+2, .25, dev), F.world(a.target, a.worlds, 1000, a.seed*7, a.seed*7+3, .25, dev); r['ceiling'] = {}
    for q in QS:
        sel = {k: greedy(sub(st, torch.arange(m, device=dev)), q, max(KS)) for k, m in (('known', nk), ('all', len(G)))}; c = r['ceiling'][q] = {}
        for k, (ix, sc) in sel.items():
            c[k] = {}
            for n in KS:
                j = ix[:n] if sc[n-1] >= sel['known'][1][n-1] else sel['known'][0][:n]; f = lambda w: F.images(w, CB[:, j], bv[j], ct, I[j]); Ftr, Fte = f(tr), f(te); gen_ = torch.Generator(device=dev).manual_seed(n); sd = torch.full((n,), A.SD1/q, device=dev); c[k][n] = S.cv(np.array([F.fit_auc(Ftr[i], Fte[i], sd, gen_, ridge=1e-6, reps=2) for i in range(a.worlds)]))
        say('ceiling', q, {k: {n: round(x, 3) for n, x in v.items()} for k, v in c.items()})
    # best sequence at the real noise, same optimiser for both pools
    s2, sv = F.lda(F.images(w2, CA, bv, ct, I)), F.lda(F.images(F.world(a.target, 96, 150, a.seed*7+60, a.seed*7+61, .25, dev), CB, bv, ct, I)); wv = F.world(a.target, 96, 150, a.seed*7+60, a.seed*7+61, .25, dev); new, sc = F.pick(s2, sv, ts, warm=[bestk]); say('pool pick', sc, [name[i] if i < nk else ('free', round(float(bv[i])), desc(ct.c[int(I[i])])) for i in new]); eq = lambda ix: F.Proto(G[ix], I[ix], torch.full((len(ix),), 1/len(ix), device=dev))
    arms = dict(known=F.climb(env, val, w2, wv, eq(bestk), free=False)[0], known_free=F.climb(env, val, w2, wv, eq(bestk))[0], new=F.climb(env, val, w2, wv, eq(new))[0]); e = F.evaluate(arms, a.target, val, a.seed*7+900, 400, 150, 500); r['screen'] = {k: S.cv(v) for k, v in e.items()}; r['screen_mean'] = {k: float(v.mean()) for k, v in e.items()}; r['protocols'] = {k: p.dump(ct) for k, p in arms.items()}; say('screen', r['screen'])
    r['ceiling_gain'] = r['ceiling'][30]['all'][24]-r['ceiling'][30]['known'][24]; r['dim_gain'] = max(r['dims'][q]['all']-r['dims'][q]['known'] for q in (1, 8)); r['pass'] = dict(ceiling_closed=r['ceiling_gain'] <= MAX_CEIL, dim_closed=r['dim_gain'] <= MAX_DIM, novel_go=max(r['screen']['new'], r['screen']['known_free'])-r['screen']['known'] >= MIN_GAIN); r['verdict'] = 'PASS' if r['pass']['ceiling_closed'] and r['pass']['dim_closed'] else 'FAIL'; return r
def main():
    p = argparse.ArgumentParser(); p.add_argument('--target', required=True); p.add_argument('--out', required=True); p.add_argument('--seed', type=int, default=1010); p.add_argument('--nt', type=int, default=3072); p.add_argument('--spins', type=int, default=3000); p.add_argument('--controls', type=int, default=64); p.add_argument('--waves', type=int, default=12); p.add_argument('--worlds', type=int, default=64); a = p.parse_args(); assert not os.path.exists(a.out), 'already used'
    t0 = time.time(); say = lambda *x: print(round(time.time()-t0), *x, flush=True); r = run(a, 'cuda', say); r['seconds'] = time.time()-t0; json.dump(r, open(a.out, 'w'), indent=1); say('DONE', r['verdict'], r.get('pass'), r.get('ceiling_gain'), r.get('dim_gain'), r.get('screen'))
if __name__ == '__main__': main()
