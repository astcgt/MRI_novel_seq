"""Free sequence space: any gradient waveform x any on/off radio-frequency schedule x zero, one or two storage periods.
A control = everything except the gradient. Weights of all controls are simulated together with the trajectories, so every
(control, waveform) pair can be evaluated and differentiated afterwards."""
import os, sys
from collections import namedtuple
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, worlds as Wd, autoseq as A, seal_test as T, storage as S
SEG, SSEG, H = 25., 10., 2          # ms per preparation segment, ms per storage segment, trajectory steps per exchange update
Ctl = namedtuple('Ctl', 'TE sto rf sat hold water srf known')
# TE ms; sto: storage durations; rf: on/off per 25 ms of the 300 ms preparation; sat: time of an instantaneous bound-pool saturation (-1 none)
# hold: bound pool held saturated; water: (time, remaining fraction) of a water pulse or (); srf: on/off per 10 ms of storage
OFF = (0,)*12


def intervals(c):
    if len(c.sto) == 0: return []
    if len(c.sto) == 1: return [(c.TE/2, c.TE/2+c.sto[0])]
    a, b = c.sto; return [(c.TE/4, c.TE/4+a), (3*c.TE/4+a, 3*c.TE/4+a+b)]


def mask(c):
    """nodes where encoding gradients may be on: 4 ms guards around every pulse, 15 ms before the echo"""
    t = np.arange(B.NN)*B.NODE; iv = intervals(c); ok = (t > 4) & (t < c.TE+sum(c.sto)-15)
    for e in ([c.TE/2] if not iv else [v for i in iv for v in i]): ok &= np.abs(t-e) > 4
    for a, b in iv: ok &= (t < a) | (t > b)
    return ok


def tend(c):
    if c.hold: return 300.
    on = [i*SEG for i, v in enumerate(c.rf) if v]+([c.sat] if c.sat >= 0 else [])+([c.water[0]] if c.water else []); return 300.-min(on) if on else 0.


def known_controls():
    out = []; on = (1,)*12
    pre = dict(none=(OFF, False), long=(OFF, True), mt50=((0,)*10+(1, 1), False), mt300=(on, False))
    for TE in (72., 100., 140.):
        for p in pre.values(): out.append(Ctl(TE, (), p[0], -1, p[1], (), (), True))
    for TE in (72., 100.):
        for TM in (50., 100.):
            for k in ('none', 'long', 'mt300'): out.append(Ctl(TE, (TM,), pre[k][0], -1, pre[k][1], (), (0,)*int(TM/SSEG), True))
    return out


def random_control(r):
    TE = float(r.choice([72, 100, 140])); n = int(r.choice(3, p=[.4, .35, .25])); lim = 230-TE; sto = tuple(float(r.choice([v for v in (20, 30, 50, 80, 100) if v <= lim/n])) for _ in range(n))
    rf, sat, wat = OFF, -1, ()
    if r.random() < .6: d = r.uniform(.2, .9); rf = tuple(int(v) for v in r.random(12) < d)
    if r.random() < .3: sat = float(r.choice([100, 200, 250, 280, 295]))
    if r.random() < .3: wat = (float(r.choice([100, 200, 250, 280])), float(r.choice([0., .5])))
    m = int(sum(sto)/SSEG); d = r.uniform(.2, .9); srf = tuple(int(v) for v in (r.random(m) < d)) if m and r.random() < .5 else (0,)*m
    return Ctl(TE, sto, rf, sat, False, wat, srf, False)


class Controls:
    def __init__(s, ctls, dev):
        s.c, s.dev = list(ctls), dev; f = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)
        s.TE, s.TM, s.tend = f([c.TE for c in s.c]), f([sum(c.sto) for c in s.c]), f([tend(c) for c in s.c]); s.fac = f([.5**len(c.sto) for c in s.c])
        s.fww = f([1-(1-c.water[1])*np.exp(-(300-c.water[0])/4000) if c.water else 1. for c in s.c]); s.mask = f(np.array([mask(c) for c in s.c]))
        pk, sk = {}, {}; s.pi = [pk.setdefault((c.rf, c.sat, c.hold, c.water), len(pk)) for c in s.c]; s.si = [sk.setdefault((tuple(intervals(c)), c.srf), len(sk)) if c.sto else -1 for c in s.c]; s.pk, s.sk = list(pk), list(sk)
    def shot(s, ci): return A.TR0+s.TE[ci]+s.TM[ci]+s.tend[ci]


def exchange(w, m, b, rf, dt, recover):
    """one explicit step: m (P,K,N) water per spin, b (P,K,2) bound pool in the outer/inner compartment"""
    i = w.ins.float(); ni = i.sum(1).clamp(min=1); no = (1-i).sum(1).clamp(min=1); k = torch.where(w.ins, w.kba*w.Fi, w.kba*w.Fe)
    mi = (m*i).sum(2)/ni; mo = (m*(1-i)).sum(2)/no; tgt = torch.where(w.ins, b[:, :, 1:], b[:, :, :1]); eq = 1. if recover else 0.
    return m+dt*(-k*(m-tgt)+(eq-m)/w.T1), b+dt*(w.kba*(torch.stack([mo, mi], 2)-b)+(eq-b)/w.T1-rf[:, None, None]*S.W_RF*b)


def make_bank(X, N, dev, seed, ct, chunk=256):
    K = len(X); Q = torch.zeros(K, 3*N, B.NN, dtype=torch.float16, device=dev); W = torch.zeros(K, N, len(ct.c), dtype=torch.float16, device=dev); dt = H*B.DT; nT, nM = int(B.TPRE/B.DT), int(B.TMAX/B.DT); f = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)
    P, R = len(ct.pk), len(ct.sk); t = np.arange(0, nT, H)*B.DT; near = lambda u: np.abs(t-u) < dt/2
    rf = f(np.array([[p[0][int(u/SEG)] for u in t] for p in ct.pk])); sat = f(np.array([np.where(near(p[1]), 1-B.SAT, 1.) if p[1] >= 0 else np.ones(len(t)) for p in ct.pk])); wat = f(np.array([np.where(near(p[3][0]), p[3][1], 1.) if p[3] else np.ones(len(t)) for p in ct.pk])); hold = torch.tensor([p[2] for p in ct.pk], device=dev)[:, None, None]
    ts = np.arange(0, nM, H)*B.DT; on = np.zeros((R, len(ts)), bool); srf = np.zeros((R, len(ts))); first = np.zeros((R, len(ts)), bool)
    for r, (iv, bits) in enumerate(ct.sk):
        el = 0.
        for a, b in iv:
            z = (ts >= a) & (ts < b); on[r] |= z; first[r, np.argmax(z)] = True; srf[r, z] = [bits[min(int((u-a+el)/SSEG), len(bits)-1)] for u in ts[z]]; el += b-a
    srf = f(srf)
    for c in range(0, K, chunk):
        w = B.Walker(X[c:c+chunk], N, dev, seed*1000+c); m, b = torch.ones(P, w.K, N, device=dev), torch.ones(P, w.K, 2, device=dev)
        for n in range(nT):
            w.step()
            if n % H == 0: j = n//H; b = torch.where(hold, torch.full_like(b, 1-B.SAT), b*sat[:, j, None, None]); m = m*wat[:, j, None, None]; m, b = exchange(w, m, b, rf[:, j], dt, True)
        ms, bs = torch.ones(R, w.K, N, device=dev), torch.zeros(R, w.K, 2, device=dev); x0 = w.x.clone(); acc = torch.zeros(2, 3, w.K, N, device=dev)
        for n in range(nM):
            w.step(); u = w.x-x0; a = ((n+.5) % B.RE)/B.RE; acc[0] += u*(1-a)*B.DT; acc[1] += u*a*B.DT
            if n % H == 0 and on[:, n//H].any():
                j = n//H; i = torch.tensor(np.flatnonzero(on[:, j]), device=dev); fr = torch.tensor(first[on[:, j], j], device=dev)[:, None, None]; ms[i], bs[i] = exchange(w, ms[i], torch.where(fr, torch.zeros_like(bs[i]), bs[i]), srf[i, j], dt, False)
            if (n+1) % B.RE == 0: Q[c:c+chunk, :, n//B.RE] = acc[0].permute(1, 0, 2).reshape(w.K, -1).half(); acc = torch.stack([acc[1], torch.zeros_like(acc[1])])
        Q[c:c+chunk, :, B.NN-1] = acc[0].permute(1, 0, 2).reshape(w.K, -1).half()
        for j, (p, r) in enumerate(zip(ct.pi, ct.si)): W[c:c+chunk, :, j] = (m[p]*ms[r] if r >= 0 else m[p]).half()
    return Q, W


class Env:
    def __init__(s, nt, N, seed, dev, ct):
        s.ct, s.dev, s.seed = ct, dev, seed; X = B.sobol(nt, seed); s.X = X; s.Q, s.W = make_bank(X, N, dev, seed, ct, chunk=768); V = torch.tensor(A.poly(X), device=dev).double(); s.pinv = torch.linalg.solve(V.T@V+1e-3*len(X)/50*torch.eye(V.shape[1], device=dev).double(), V.T).float()
    def raw(s, g, ci, step=32): return torch.cat([B.signal(s.Q, s.W, g[i:i+step], ci[i:i+step].tolist()) for i in range(0, len(g), step)], 1)
    def coef(s, g, ci): return s.pinv@s.raw(g, ci)


def world(target, nw, n, seed, seed2, widen, dev):
    t, b, q = S.tissues(target, nw, n, seed, seed2, widen); return dict(t=torch.tensor(A.poly(t), device=dev), b=torch.tensor(A.poly(b), device=dev), q={k: torch.tensor(v, dtype=torch.float32, device=dev)[..., None] for k, v in q.items()}, raw=(t, b, q))


def compose(St, Sb, q, bv, ct, ci):
    TE, TM = ct.TE[ci], ct.TM[ci]; s = lambda S_, T2: S_.clamp(min=1e-3)*torch.exp(-TE/T2)
    return ct.fac[ci]*((1-q['fw'])*((1-q['x'])*s(Sb, q['Tb'])+q['x']*s(St, q['Tt']))+q['fw']*ct.fww[ci]*torch.exp(-3e-3*bv-TE/1000-TM/4000))


def images(w, C, bv, ct, ci): return compose(w['t']@C, w['b']@C, w['q'], bv, ct, ci)


def lda(L):
    """class difference, within-class covariance and one-shot log-noise variance per world"""
    g = torch.log(L); mu = g.mean(2); Z = (g-mu[:, :, None]).flatten(1, 2); return mu[:, 1]-mu[:, 0], torch.einsum('wni,wnj->wij', Z, Z)/(Z.shape[1]-2), (1/L**2).mean((1, 2))*A.SD1**2


def atoms_known(ct):
    G, I, name = [], [], []; lab = lambda c: ('hold' if c.hold else f'mt{25*sum(c.rf)}' if any(c.rf) else 'none')
    for i, c in enumerate(ct.c):
        if not c.known: continue
        TM = sum(c.sto); G.append(torch.zeros(B.NN, device=ct.dev)); I.append(i); name.append((lab(c), c.TE, TM, 'b0', 0))
        for k, n in (('pgse_long', 1), ('pgse_short', 1), ('dde', 1))+(() if TM else (('ogse', 1), ('ogse', 2))):
            for bv in (250, 500, 1000, 1250, 2000, 3500, 5000):
                g = B.classic(k, c.TE, TM, n, bv, ct.dev)
                if g is not None: G.append(g); I.append(i); name.append((lab(c), c.TE, TM, f'{k}{n}', bv))
    return torch.stack(G), torch.tensor(I, device=ct.dev), name


def random_waves(ct, ci, rng):
    t = np.arange(B.NN)*B.NODE; k = len(ci); th = sum(rng.normal(size=(k, 1))*np.sin(2*np.pi*rng.uniform(.002, .04, (k, 1))*t+rng.uniform(0, 6.28, (k, 1))) for _ in range(3))*rng.uniform(.05, 1.2, (k, 1)); return B.shape(torch.tensor(th, dtype=torch.float32, device=ct.dev), ct.mask[ci]).detach()


class Proto:
    def __init__(s, g, ci, share): s.g, s.ci, s.share = g, ci, share
    def shots(s, ct): return s.share*A.TBUD/ct.shot(s.ci)
    def dump(s, ct): return dict(g=[[round(v, 3) for v in r] for r in s.g.tolist()], ctl=[ct.c[i]._asdict() for i in s.ci.tolist()], share=s.share.tolist(), b=B.bvalue(s.g).tolist())


cvar = A.cvar
def auc_worlds(L, shots):
    D, C, nv = lda(L); C = C+torch.diag_embed(nv/shots)+4.+1e-8*torch.eye(C.shape[-1], device=L.device); return torch.special.ndtr(torch.sqrt((D*torch.linalg.solve(C, D)).sum(-1).clamp(min=1e-9)/2))
def score(env, w, p): return cvar(auc_worlds(images(w, env.coef(p.g, p.ci), B.bvalue(p.g), env.ct, p.ci), p.shots(env.ct))).item()


def pick(st, sv, ts, warm=(), size=6, starts=5):
    """greedy + swaps at a fixed scan time, several starts plus warm starts; the winner is chosen on validation statistics"""
    dev = ts.device; n = len(ts); al = torch.arange(n, device=dev)
    def ev(I, s=st):
        D, CV, NV = s; out = []
        for J in I.split(3000):
            k = J.shape[1]; dl = D[:, J]; C = CV[:, J[:, :, None], J[:, None, :]]+torch.diag_embed(NV[:, J]*ts[J]*k/A.TBUD)+4.+1e-8*torch.eye(k, device=dev); out.append(torch.sort(torch.special.ndtr(torch.sqrt((dl*torch.linalg.solve(C, dl)).sum(-1).clamp(min=1e-9)/2)), 0).values[:round(len(D)*.25)].mean(0))
        return torch.cat(out)
    seeds = torch.randperm(n, device=dev, generator=torch.Generator(device=dev).manual_seed(0))[:300]; pr = torch.cartesian_prod(seeds, al); pr = pr[pr[:, 0] != pr[:, 1]]; v = ev(pr); begin = [pr[i] for i in torch.topk(v, starts).indices.tolist()]+[torch.tensor(z, device=dev) for z in warm]; sols = list(begin[starts:])
    for cur in begin:
        cv = ev(cur[None])[0].item()
        while True:
            opts = ([torch.cat([cur.expand(n, -1), al[:, None]], 1)] if len(cur) < size else [])+[torch.cat([cur[torch.arange(len(cur), device=dev) != j].expand(n, -1), al[:, None]], 1) for j in range(len(cur))]; nb, nx = cv, None
            for o in opts:
                e = torch.where((torch.sort(o, 1).values.diff(dim=1) != 0).all(1), ev(o), torch.zeros(n, device=dev)); j = e.argmax()
                if e[j] > nb+2e-4: nb, nx = e[j].item(), o[j]
            if nx is None: break
            cur, cv = nx, nb
        sols.append(cur)
    best = max(sols, key=lambda c: ev(c[None], sv)[0].item()); return best.tolist(), [ev(best[None], s)[0].item() for s in (st, sv)]


def climb(env, val, w, wv, p0, free=True, steps=160, lr=.03):
    """gradient ascent on waveform nodes and time shares; keeps the state that is best on the validation bank and worlds"""
    ct = env.ct; still = (p0.g.abs().amax(1) == 0)[:, None]; th = torch.atanh((p0.g/B.GMAX).clamp(-.97, .97)).detach().requires_grad_(free); al = torch.log(p0.share+1e-4).detach().requires_grad_(True)
    opt = torch.optim.Adam(([dict(params=[th], lr=lr)] if free else [])+[dict(params=[al], lr=.05)]); best = (score(val, wv, p0), p0); hist = [(score(env, w, p0), best[0])]; S0 = None if free else env.raw(p0.g, p0.ci)
    for it in range(steps):
        g = B.shape(th, ct.mask[p0.ci])*~still if free else p0.g
        with torch.no_grad(): Sr = env.raw(g, p0.ci) if free else S0
        Sd = Sr.detach().requires_grad_(True); sh = torch.softmax(al, 0); J = cvar(auc_worlds(images(w, env.pinv@Sd, B.bvalue(g), ct, p0.ci), sh*A.TBUD/ct.shot(p0.ci))); opt.zero_grad(); (-J).backward(retain_graph=free)
        if free: g.backward(B.signal_grad(env.Q, env.W, g.detach(), p0.ci.tolist(), Sd.grad))
        for q in opt.param_groups: q['lr'] = q.setdefault('lr0', q['lr'])*(.5+.5*np.cos(np.pi*it/steps))+1e-5
        opt.step()
        if it % 20 == 19:
            with torch.no_grad(): p = Proto((B.shape(th, ct.mask[p0.ci])*~still if free else p0.g).detach().clone(), p0.ci, torch.softmax(al, 0).detach().clone()); v = score(val, wv, p); hist.append((J.item(), v))
            if v > best[0]: best = (v, p)
    return best[1], best[0], hist


def gradcheck(env, w, p, eps=1.):
    ct = env.ct; g = p.g.clone().requires_grad_(True); Sr = env.raw(p.g, p.ci); Sd = Sr.clone().requires_grad_(True); f = lambda S_, g_: auc_worlds(images(w, env.pinv@S_, B.bvalue(g_), ct, p.ci), p.shots(ct)).mean(); f(Sd, g).backward(); G = g.grad+B.signal_grad(env.Q, env.W, p.g, p.ci.tolist(), Sd.grad)
    m = ct.mask[p.ci]; u = G*m; u = u-u.sum(1, keepdim=True)/m.sum(1, keepdim=True)*m; u = u/u.norm(); ff = lambda e: f(env.raw(p.g+e*u, p.ci), p.g+e*u).item(); return (ff(eps)-ff(-eps))/(2*eps)/(G*u).sum().item()


def fit_auc(tr, te, sd, gen, ridge=1e-3, reps=4):
    """quadratic discriminant on noisy log images, overall scale removed; tr, te (2,n,M)"""
    nz = lambda F: T.quad(torch.log(torch.maximum(F+torch.randn(F.shape, device=F.device, generator=gen)*sd, sd/2))).double()
    a = nz(tr.repeat_interleave(2, 1)); mu, s = a.flatten(0, 1).mean(0), a.flatten(0, 1).std(0); f = lambda v: (v-mu)/s; a = f(a); m = a.mean(1); z = (a-m[:, None]).flatten(0, 1); C = z.T@z/len(z); v = torch.linalg.solve(C+ridge*torch.eye(len(C), device=C.device).double(), m[1]-m[0])
    return float(np.mean([rank_auc(*(f(nz(te))@v)) for _ in range(reps)]))
def rank_auc(n, p): r = torch.cat([n, p]).argsort().argsort().double()+1; return float((r[len(n):].sum()-len(p)*(len(p)+1)/2)/(len(n)*len(p)))


def evaluate(arms, target, env, seed, nw, nte, ntr, widen=.25, direct=False):
    """per-world AUC of a classifier trained in that world; test tissues are fresh, optionally simulated directly"""
    dev, ct = env.dev, env.ct; te, tr = world(target, nw, nte, seed, seed+1, widen, dev), world(target, nw, ntr, seed, seed+2, widen, dev); out, sv = {}, {k: [] for k in arms}
    if direct:
        Xf = np.concatenate([v.reshape(-1, 9) for v in te['raw'][:2]])
        for c in range(0, len(Xf), 240):
            Q, W = make_bank(Xf[c:c+240], 6000, dev, seed+c, ct, chunk=80)
            for k, p in arms.items(): sv[k].append(B.signal(Q, W, p.g, p.ci.tolist(), chunk=24))
            del Q, W
    for k, p in arms.items():
        b = B.bvalue(p.g); C = env.coef(p.g, p.ci); sd = A.SD1/torch.sqrt(p.shots(ct)); Ftr = images(tr, C, b, ct, p.ci); src = {'': images(te, C, b, ct, p.ci)}
        if direct: h = torch.cat(sv[k]).view(2, nw, 2, nte, -1); src['|direct'] = compose(h[0], h[1], te['q'], b, ct, p.ci)
        for nm, F in src.items(): gen = torch.Generator(device=dev).manual_seed(seed); out[k+nm] = np.array([fit_auc(Ftr[i], F[i], sd, gen) for i in range(nw)])
    return out
