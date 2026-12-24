"""MT saturation switched on/off inside the stimulated-echo storage period, for small residual tumour mixed into benign tissue.
preregistration: results/06_PREREGISTRATION.md (between patients), results/07_PREREGISTRATION.md (within lesion, --pair), results/08_PREREGISTRATION.md (stacked filters, --joint) ; output: results/06_screen_<target>.json, results/06_seal_<target>.json
Stored component: bound pool starts empty (its transverse part is lost), so exchange itself attenuates; RF removes what returns."""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, worlds as Wd, autoseq as A, seal_test as T
W_RF, MIN_GAIN, ALPHA, G_DIRECT, NW = .030, .05, .05/3, .015, 400
STO = ('sto', 'long+sto', 'mt300+sto', 'stoMT', 'mt300+stoMT')
CFG = [(72, 50), (72, 100), (100, 50), (100, 100)]
B.PREP = ('none', 'long', 'mt50', 'mt300')+tuple(f'{p}@{a}_{b}' for a, b in CFG for p in STO); B.TEND = {p: {'n': 0., 'l': 300., 's': 0.}.get(p[0], 50. if p == 'mt50' else 300.) for p in B.PREP}
# class 0 = benign tissue; class 1 = benign tissue containing a tumour fraction x (or pure tumour when x = 1). T2 in ms: (tumour range, benign range)
TARGET = {'rectal': dict(fam='rectal', x=(.15, .40), T2=((85., 105.), (52., 75.))), 'glioma': dict(fam='glioma', x=(.15, .40), T2=((80., 120.), (80., 120.))), 'stromal_bph': dict(fam='stromal_bph', x=(1., 1.), T2=((70., 95.), (60., 90.))), 'null': dict(fam='rectal', x=(0., 0.), T2=((85., 105.), (52., 75.)))}
class Walker(B.Walker):
    def prepare(s):
        P = 4; m = torch.ones(P, s.K, s.N, device=s.dev); mb = torch.ones(P, s.K, 2, device=s.dev); n50 = int((B.TPRE-50)/B.DT)
        for n in range(int(B.TPRE/B.DT)):
            s.step(); w = s.ins.float(); ni = w.sum(1).clamp(min=1); no = (1-w).sum(1).clamp(min=1); k = torch.where(s.ins, s.kba*s.Fi, s.kba*s.Fe)
            for p in [1, 3]+([2] if n >= n50 else []):
                if p == 1 and n == 0: mb[p] = 1-B.SAT
                mi = (m[p]*w).sum(1)/ni; mo = (m[p]*(1-w)).sum(1)/no; tgt = torch.where(s.ins, mb[p][:, 1:], mb[p][:, :1]); m[p] += B.DT*(-k*(m[p]-tgt)+(1-m[p])/s.T1)
                if p > 1: mb[p] += B.DT*(s.kba*(torch.stack([mo, mi], 1)-mb[p])+(1-mb[p])/s.T1-W_RF*mb[p])
        return m
    def start_store(s): s.m = torch.ones(len(CFG), 2, s.K, s.N, device=s.dev); s.b = torch.zeros(len(CFG), 2, s.K, 2, device=s.dev)
    def store(s, t):
        on = [i for i, (TE, TM) in enumerate(CFG) if TE/2 <= t < TE/2+TM]
        if not on: return
        w = s.ins.float(); ni = w.sum(1).clamp(min=1); no = (1-w).sum(1).clamp(min=1); k = torch.where(s.ins, s.kba*s.Fi, s.kba*s.Fe)
        for i in on:
            for r in (0, 1):
                m, b = s.m[i, r], s.b[i, r]; mi = (m*w).sum(1)/ni; mo = (m*(1-w)).sum(1)/no; tgt = torch.where(s.ins, b[:, 1:], b[:, :1]); s.m[i, r] = m+B.DT*(-k*(m-tgt)-m/s.T1); s.b[i, r] = b+B.DT*(s.kba*(torch.stack([mo, mi], 1)-b)-b/s.T1-r*W_RF*b)
def make_bank(X, N, dev, seed, chunk=300):
    Q = torch.zeros(len(X), 3*N, B.NN, dtype=torch.float16, device=dev); W = torch.zeros(len(X), N, len(B.PREP), dtype=torch.float16, device=dev)
    for c in range(0, len(X), chunk):
        w = Walker(X[c:c+chunk], N, dev, seed*1000+c); pre = w.prepare(); w.start_store(); x0 = w.x.clone(); acc = torch.zeros(2, 3, w.K, N, device=dev)
        for n in range(int(B.TMAX/B.DT)):
            w.step(); w.store(n*B.DT); u = w.x-x0; a = ((n+.5) % B.RE)/B.RE; acc[0] += u*(1-a)*B.DT; acc[1] += u*a*B.DT
            if (n+1) % B.RE == 0: Q[c:c+chunk, :, n//B.RE] = acc[0].permute(1, 0, 2).reshape(w.K, -1).half(); acc = torch.stack([acc[1], torch.zeros_like(acc[1])])
        Q[c:c+chunk, :, B.NN-1] = acc[0].permute(1, 0, 2).reshape(w.K, -1).half(); out = list(pre)
        for i in range(len(CFG)): out += [w.m[i, 0], pre[1]*w.m[i, 0], pre[3]*w.m[i, 0], w.m[i, 1], pre[3]*w.m[i, 1]]
        W[c:c+chunk] = torch.stack(out, -1).half()
    return Q, W
B.make_bank = make_bank
PAIR = None   # within-lesion mode: regional variability as a fraction of between-patient variability
XPAIR = (.05, .25)
def tissues(target, nw, n, seed, seed2, widen):
    if PAIR is None or target == 'null_unpaired': return _tissues(target, nw, n, seed, seed2, widen)
    keep = TARGET[target]; TARGET[target] = {**keep, 'x': (0., 0.) if target == 'null' else XPAIR}
    try: t, b, q = _tissues(target, nw, n, seed, seed2, widen); t2, b2, q2 = _tissues(target, nw, n, seed, seed2+500000, widen)
    finally: TARGET[target] = keep
    lo, hi = Wd.LO, Wd.HI; reg = lambda ref, oth: np.clip(ref+PAIR*(oth-oth.mean(2, keepdims=True)), lo, hi)   # region = same patient plus a smaller regional deviation
    q['ref'] = b; q['Tr'] = q['Tb']; q['fr'] = q['fw']; b3 = reg(b, b2); q = {**q, 'Tb': q['Tb']+PAIR*(q2['Tb']-q2['Tb'].mean(2, keepdims=True)), 'Tt': q['Tt'], 'fw': np.clip(q['fw']+PAIR*(q2['fw']-.1), 0, .4)}; return t, b3, q
def _tissues(target, nw, n, seed, seed2, widen):
    """returns tumour and benign parameter arrays (nw,2,n,9) plus nuisances; class 1 mixes tumour fraction x into benign tissue"""
    c = TARGET[target]; hy, r2 = np.random.default_rng(seed), np.random.default_rng(seed2)
    class R:
        def __init__(s, h): s.h = np.random.default_rng(h)
        def uniform(s, a, b, size): return s.h.uniform(a, b, size) if np.isscalar(size) else r2.uniform(a, b, size)
        def normal(s, size): return r2.normal(size=size)
    h = int(hy.integers(1 << 31)); pair = [Wd.draw(c['fam'], nw, n, R(h), widen)[0] for _ in (0, 1)]   # family class 0 = tumour, class 1 = benign; same worlds, fresh tissues
    tum = np.stack([pair[0][:, 0], pair[1][:, 0]], 1); ben = np.stack([pair[0][:, 1], pair[1][:, 1]], 1); T1 = ben[..., 8]; tum[..., 8] = T1
    def u(r): m, w = (r[0]+r[1])/2, (r[1]-r[0])/2*(1+widen); return hy.uniform(m-w, m+w, nw)
    x, tt, tb = u(c['x']), u(c['T2'][0]), u(c['T2'][1]); g = lambda m, s: m[:, None, None]*(1+s*r2.normal(size=(nw, 2, n))); x = np.clip(g(x, .2 if c['x'][0] < 1 else 0.), 0, 1); x[:, 0] = 0
    return tum, ben, dict(x=x, Tt=g(tt, .10), Tb=g(tb, .10), fw=r2.uniform(0, .2, (nw, 2, n)))
def mix(St, Sb, q, b, TE, TM, Sr=None):
    if Sr is not None:   # signal relative to the reference region of the same patient, rescaled to the mean reference level so that noise stays in signal units
        R = mix(Sr, Sr, dict(x=0*q['x'], Tb=q['Tr'], Tt=q['Tr'], fw=q['fr']), b, TE, TM); return mix(St, Sb, q, b, TE, TM)/R*R.mean((1, 2), keepdim=True)
    s = lambda S, T2: S.clamp(min=1e-3)*torch.exp(-TE/T2); return torch.where(TM > 0, .5, 1.)*((1-q['fw'])*((1-q['x'])*s(Sb, q['Tb'])+q['x']*s(St, q['Tt']))+q['fw']*torch.exp(-3e-3*b-TE/1000-TM/4000))
class Env(A.Env):
    def __init__(s, nt, N, seed, dev): super().__init__([], nt, N, 1, 1, seed, dev)
    def add(s, key, target, nw, n, seed, seed2, widen):
        t, b, q = tissues(target, nw, n, seed, seed2, widen); ref = q.pop('ref', None); s.world[key] = (torch.tensor(A.poly(t), device=s.dev), torch.tensor(A.poly(b), device=s.dev), None if ref is None else torch.tensor(A.poly(ref), device=s.dev), {k: torch.tensor(v, dtype=torch.float32, device=s.dev)[..., None] for k, v in q.items()}); return t, b, q
    def logs(s, key, C, b, TE, TM): At, Ab, Ar, q = s.world[key]; return mix(At@C, Ab@C, q, b, TE, TM, None if Ar is None else Ar@C)
def dictionary(dev):
    M, G = [], []; bs = lambda k, TE, TM, n: sorted({b for b in (250, 500, 1000, 1250, 1900, 2000, 3500, 5000) if B.classic(k, TE, TM, n, b) is not None})
    for TE in (72, 100, 140):
        for TM in (0, 50, 100):
            if TM and (TE, TM) not in CFG: continue
            for p in (('none', 'long', 'mt50', 'mt300') if not TM else tuple(f'{a}@{TE}_{TM}' for a in STO)):
                M.append(dict(kind='b0', TE=TE, TM=TM, prep=p, b=0)); G.append(torch.zeros(B.NN, device=dev))
                for k, n in (('pgse_long', 1), ('pgse_short', 1), ('dde', 1))+(() if TM else (('ogse', 1), ('ogse', 2))):
                    for b in bs(k, TE, TM, n): M.append(dict(kind=f'{k}{n}', TE=TE, TM=TM, prep=p, b=b)); G.append(B.classic(k, TE, TM, n, b, dev))
    return M, torch.stack(G)
def pick(env, val, key, M, G, dev, warm=(), size=6):
    """greedy + swaps from several starts, optionally warm-started; the winner is chosen on the validation bank"""
    f = lambda k: torch.tensor([float(m[k]) for m in M], device=dev); TE, TM, prep = f('TE'), f('TM'), [B.PREP.index(m['prep']) for m in M]; b = B.bvalue(G); ts = A.shot_time(TE, TM, prep, dev)
    def stats(e):
        L = e.logs(key, torch.cat([e.coef(G[i:i+40], prep[i:i+40]) for i in range(0, len(G), 40)], 1), b, TE, TM); lg = torch.log(L); mu = lg.mean(2); Z = (lg-mu[:, :, None]).flatten(1, 2); return mu[:, 1]-mu[:, 0], torch.einsum('wni,wnj->wij', Z, Z)/(Z.shape[1]-2), (1/L**2).mean((1, 2))*A.SD1**2
    with torch.no_grad(): SE, SV = stats(env), stats(val)
    def ev(I, st=SE):
        D, CV, NV = st; out = []
        for J in I.split(3000):
            k = J.shape[1]; dl = D[:, J]; C = CV[:, J[:, :, None], J[:, None, :]]+torch.diag_embed(NV[:, J]*ts[J]*k/A.TBUD)+4.+1e-8*torch.eye(k, device=dev); a = torch.special.ndtr(torch.sqrt((dl*torch.linalg.solve(C, dl)).sum(-1).clamp(min=1e-9)/2)); out.append(torch.sort(a, 0).values[:round(len(D)*.25)].mean(0))
        return torch.cat(out)
    n = len(M); al = torch.arange(n, device=dev); pr = torch.combinations(al, 2); v = ev(pr); starts = [pr[i] for i in torch.topk(v, 5).indices.tolist()]+[torch.tensor(w, device=dev) for w in warm]; sols = list(starts[5:])
    for cur in starts:
        cv = ev(cur[None])[0].item()
        while True:
            opts = ([torch.cat([cur.expand(n, -1), al[:, None]], 1)] if len(cur) < size else [])+[torch.cat([cur[torch.arange(len(cur), device=dev) != j].expand(n, -1), al[:, None]], 1) for j in range(len(cur))]; nb, nx = cv, None
            for o in opts:
                w = torch.where((torch.sort(o, 1).values.diff(dim=1) != 0).all(1), ev(o), torch.zeros(n, device=dev)); j = w.argmax()
                if w[j] > nb+2e-4: nb, nx = w[j].item(), o[j]
            if nx is None: break
            cur, cv = nx, nb
        sols.append(cur)
    best = max(sols, key=lambda c: ev(c[None], SV)[0].item()); idx = best.tolist(); p = A.from_dict(M, G, idx, torch.full((len(idx),), 1/len(idx), device=dev), dev); return A.climb(env, val, key, p, 'worst', free=False, steps=80)[0], idx, [round(ev(best[None], q)[0].item(), 4) for q in (SE, SV)]
cv = lambda a: float(np.sort(a)[:max(1, round(len(a)*.25))].mean())
def evaluate(arms, target, env, seed, nw, nte, ntr, dev, widen=.25, direct=False):
    t = lambda q: {k: torch.tensor(v, dtype=torch.float32, device=dev)[..., None] for k, v in q.items()}; te, tr = tissues(target, nw, nte, seed, seed+1, widen), tissues(target, nw, ntr, seed, seed+2, widen); rf = [z[2].pop('ref', None) for z in (te, tr)]; P1, P2 = ([torch.tensor(A.poly(v), device=dev) for v in z[:2]+(() if r is None else (r,))] for z, r in zip((te, tr), rf)); qe, qr = t(te[2]), t(tr[2]); out = {}
    if direct:
        S = {k: [] for k in arms}; Xf = np.concatenate([v.reshape(-1, 9) for v in te[:2]+(() if rf[0] is None else (rf[0],))])
        for c in range(0, len(Xf), 240):
            Q, W = B.make_bank(Xf[c:c+240], 6000, dev, seed+c, chunk=120)
            for k, P in arms.items(): S[k].append(B.signal(Q, W, P.g, P.prep, chunk=24))
            del Q, W
    for k, P in arms.items():
        b = B.bvalue(P.g); C = env.coef(P.g, P.prep); sd = A.SD1/torch.sqrt(P.share*A.TBUD/A.shot_time(P.TE, P.TM, P.prep, dev)); r3 = lambda p: p[2] if len(p) > 2 else None; Ftr = mix(P2[0]@C, P2[1]@C, qr, b, P.TE, P.TM, None if len(P2) < 3 else P2[2]@C); src = {'': tuple(v@C for v in P1)}
        if direct: h = torch.cat(S[k]).view(len(P1), nw, 2, nte, -1); src['|direct'] = tuple(h)
        for nm, a in src.items(): F = mix(a[0], a[1], qe, b, P.TE, P.TM, r3(a)); g = torch.Generator(device=dev).manual_seed(seed); out[k+nm] = np.array([T.auc(T.fit_auc(Ftr[w], F[w], sd, g)) for w in range(nw)])
    return out
MAIN = ('new-prior', 'new_free-prior')
PAIRS = (('new', 'prior'), ('prior', 'standard'), ('new', 'standard'))
def report(s, rng):
    r = dict(worst={k: cv(v) for k, v in s.items()}, mean={k: float(v.mean()) for k, v in s.items()}, diff={}); n = len(s['prior']); ii = [rng.integers(0, n, n) for _ in range(1000)]
    for x, y in (PAIRS if PAIR is None else PAIRS+(('new_free', 'prior'), ('prior_free', 'prior'), ('new_free', 'prior_free'))): r['diff'][f'{x}-{y}'] = dict(gain=cv(s[x])-cv(s[y]), ci=[float(v) for v in np.percentile([cv(s[x][i])-cv(s[y][i]) for i in ii], [100*ALPHA/2, 100*(1-ALPHA/2)])])
    return r
def joint_screen(a, dev, say):
    """does stacking MT, long TE and diffusion weighting in ONE image beat measuring them in separate images?"""
    d = a.target; env, val = Env(a.nt, 4000, a.seed, dev), Env(a.nt, 4000, a.seed+500, dev); env.add(d, d, 96, 150, a.seed*7, a.seed*7+1, .25); val.add(d, d, 96, 150, a.seed*7+50, a.seed*7+51, .25); M, G = dictionary(dev); say('ready')
    mt, dw, te = lambda m: m['prep'] != 'none', lambda m: m['b'] > 0, lambda m: m['TE'] > 72; base = [i for i, m in enumerate(M) if m['TM'] == 0]; arms = {}
    pool = {'separate': [i for i in base if mt(M[i])+dw(M[i])+te(M[i]) <= 1 or (M[i]['kind'] == 'pgse_long1' and M[i]['prep'] == 'none' and M[i]['TE'] <= 100)], 'pairs': [i for i in base if not (mt(M[i]) and dw(M[i]) and te(M[i]))], 'joint': base}; warm = []
    for k, ix in pool.items(): arms[k], j, sc = pick(env, val, d, [M[i] for i in ix], G[ix], dev, warm=[[ix.index(i) for i in w] for w in warm]); warm.append([ix[i] for i in j]); say(k, len(ix), sc, [(m['prep'], m['TE'], m['kind'], m['b']) for m in (M[ix[i]] for i in j)], [round(v, 2) for v in arms[k].share.tolist()])
    s = evaluate(arms, d, val, a.seed*7+900, NW, 150, 500, dev); rng = np.random.default_rng(1); ii = [rng.integers(0, NW, NW) for _ in range(1000)]; r = dict(worst={k: cv(v) for k, v in s.items()}, mean={k: float(v.mean()) for k, v in s.items()}, diff={f'{x}-{y}': dict(gain=cv(s[x])-cv(s[y]), ci=[float(v) for v in np.percentile([cv(s[x][i])-cv(s[y][i]) for i in ii], [100*ALPHA/2, 100*(1-ALPHA/2)])]) for x, y in (('joint', 'separate'), ('pairs', 'separate'), ('joint', 'pairs'))}, protocols={k: P.dump() for k, P in arms.items()}); r['go'] = r['diff']['joint-separate']['gain'] >= MIN_GAIN; return r
def screen(a, dev, say):
    d = a.target; env, val = Env(a.nt, 4000, a.seed, dev), Env(a.nt, 4000, a.seed+500, dev); say('banks'); env.add(d, d, 96, 150, a.seed*7, a.seed*7+1, .25); val.add(d, d, 96, 150, a.seed*7+50, a.seed*7+51, .25); M, G = dictionary(dev); arms = {}
    std = [next(i for i, m in enumerate(M) if m['TM'] == 0 and (m['TE'], m['prep'], m['b']) == q and m['kind'] in ('b0', 'pgse_long1')) for q in ((72, 'none', 0), (140, 'none', 0), (72, 'none', 1000), (72, 'none', 2000), (72, 'long', 0))]
    arms['standard'] = A.from_dict(M, G, std, torch.full((5,), .2, device=dev), dev); old = [i for i, m in enumerate(M) if 'stoMT' not in m['prep']]
    arms['prior'], ix, sc = pick(env, val, d, [M[i] for i in old], G[old], dev); say('prior', sc); arms['new'], _, sc = pick(env, val, d, M, G, dev, warm=[[old[i] for i in ix]]); say('new', sc)
    if PAIR is not None:   # noise matters more here, so let waveforms move too; both arms get the same treatment
        for k in ('prior', 'new'): arms[k+'_free'], v, h = A.climb(env, val, d, arms[k], 'worst', free=True, steps=120); say(k+'_free', round(h[0][2], 4), round(v, 4), 'design', round(h[0][1], 4), round(max(x[1] for x in h), 4))
    for k, P in arms.items(): say(k, [(B.PREP[p], int(x), int(y), round(z), round(s, 2)) for p, x, y, z, s in zip(P.prep, P.TE.tolist(), P.TM.tolist(), B.bvalue(P.g).tolist(), P.share.tolist())])
    r = report(evaluate(arms, d, val, a.seed*7+900, NW, 150, 500, dev), np.random.default_rng(1)); r.update(protocols={k: P.dump() for k, P in arms.items()}); r['go'] = r['diff'][MAIN[PAIR is not None]]['gain'] >= MIN_GAIN; return r
def sealed(a, dev, say):
    r0 = json.load(open(a.protocols)); arms = {k: A.Proto(*(torch.tensor(v[q], dtype=torch.float32, device=dev) for q in ('g', 'TE', 'TM')), [B.PREP.index(p) for p in v['prep']], torch.tensor(v['share'], device=dev)/sum(v['share'])) for k, v in r0['protocols'].items()}
    env = Env(a.nt, 4000, a.seed, dev); r = dict(null={k: float(v.mean()) for k, v in evaluate(arms, 'null', env, a.seed+100, 40, 150, 500, dev).items()}); q = evaluate(arms, a.target, env, a.seed+200, 32, 40, 500, dev, direct=True); nm = MAIN[PAIR is not None].split('-')[0]; gd, gs = (float((q[nm+z]-q['prior'+z]).mean()) for z in ('|direct', '')); r['direct_check'] = dict(gain_direct=gd, gain_surrogate=gs, worst={k: cv(v) for k, v in q.items()}); say(r)
    r['gates'] = dict(G0=all(.45 <= v <= .55 for v in r['null'].values()), G1=abs(gd-gs) <= G_DIRECT and gs != 0)
    if not all(r['gates'].values()): r['verdict'] = 'VOID'; return r
    r.update(report(evaluate(arms, a.target, env, a.seed+1000, NW, 200, 600, dev), np.random.default_rng(1))); x = r['diff'][MAIN[PAIR is not None]]; r['pass'] = x['gain'] >= MIN_GAIN and x['ci'][0] > 0; r['verdict'] = 'PASS' if r['pass'] else 'FAIL'; return r
def set_pair(v):
    global PAIR
    PAIR = v
    if v is not None: A.SD1 = 1/(30*np.sqrt(20))*np.sqrt(4/3)   # reference region has three times the voxels
def main():
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=('screen', 'sealed'), required=True); p.add_argument('--target', required=True); p.add_argument('--out', required=True); p.add_argument('--protocols'); p.add_argument('--seed', type=int, required=True); p.add_argument('--nt', type=int, default=3072); p.add_argument('--pair', type=float); p.add_argument('--joint', action='store_true'); a = p.parse_args(); set_pair(a.pair); assert a.mode == 'screen' or not os.path.exists(a.out), 'sealed test already used'
    t0 = time.time(); T.NREP = 4; say = lambda *x: print(round(time.time()-t0), *x, flush=True); r = (joint_screen if a.joint and a.mode == 'screen' else screen if a.mode == 'screen' else sealed)(a, 'cuda', say); r.update(target=a.target, args=vars(a), seconds=time.time()-t0); json.dump(r, open(a.out, 'w'), indent=1); say('DONE', {k: r.get(k) for k in ('go', 'verdict', 'worst', 'mean', 'diff')})
if __name__ == '__main__': main()
