"""Automatic sequence search. preregistration: results/04_PREREGISTRATION.md ; output: results/auto_<disease>.json
Climb on design worlds, select on validation worlds with an independent trajectory bank, never touch the sealed test here."""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, worlds as Wd
torch.set_num_threads(1)
SD1, TBUD, TR0 = 1/(30*np.sqrt(20)), 40*3000., 3000.   # one-shot ROI noise; scan time ms; base TR ms
def poly(X):
    Z = 2*(np.asarray(X)-Wd.LO)/(Wd.HI-Wd.LO)-1; k = Wd.KEYS.index('kap'); Z[..., k] = 2*np.sqrt((Z[..., k]+1)/2)-1
    d = Z.shape[-1]; F = [np.ones(Z.shape[:-1])]+[Z[..., i] for i in range(d)]
    F += [Z[..., i]*Z[..., j] for i in range(d) for j in range(i, d)]+[Z[..., i]*Z[..., j]*Z[..., l] for i in range(d) for j in range(i, d) for l in range(j, d)]
    return np.stack(F, -1).astype(np.float32)
class Env:
    """one independent bank plus tissue worlds"""
    def __init__(s, diseases, nt, N, nw, n, seed, dev, widen=0.):
        X = B.sobol(nt, seed); s.X, s.dev = X, dev; s.Q, s.W = B.make_bank(X, N, dev, seed); A = torch.tensor(poly(X), device=dev).double()
        s.pinv = torch.linalg.solve(A.T@A+1e-3*len(X)/50*torch.eye(A.shape[1], device=dev).double(), A.T).float(); s.world = {}
        for i, d in enumerate(diseases):
            x, q = Wd.draw(d, nw, n, np.random.default_rng(seed*100+i), widen); s.world[d] = (torch.tensor(poly(x), device=dev), *(torch.tensor(v, dtype=torch.float32, device=dev)[..., None] for v in (q['fw'], q['T2'], x[..., 8])))
    def coef(s, g, prep): return s.pinv@B.signal(s.Q, s.W, g, prep)
    def logs(s, d, C, b, TE, TM):
        """C (npoly,M) -> composed signal (nw,2,n,M)"""
        A, fw, T2, T1 = s.world[d]; S = (A@C).clamp(min=1e-3); return torch.where(TM > 0, .5, 1.)*((1-fw)*S*torch.exp(-TE/T2-TM/T1)+fw*torch.exp(-3e-3*b-TE/1000-TM/4000))
def auc_worlds(F, shots):
    """linear-discriminant AUC per world; unknown overall signal scale is a nuisance"""
    L = torch.log(F); mu = L.mean(2); dl = mu[:, 1]-mu[:, 0]; Z = L-mu[:, :, None]; C = torch.einsum('wcni,wcnj->wij', Z, Z)/(2*Z.shape[2]-2); nv = (1/F**2).mean((1, 2))*SD1**2/shots
    C = C+torch.diag_embed(nv)+4.+1e-8*torch.eye(C.shape[-1], device=F.device); d2 = (dl*torch.linalg.solve(C, dl)).sum(-1); return torch.special.ndtr(torch.sqrt(d2.clamp(min=1e-9)/2))
def shot_time(TE, TM, prep, dev): return TR0+TE+TM+torch.tensor([B.TEND[B.PREP[p]] for p in prep], device=dev)
def cvar(a): k = max(1, round(len(a)*.25)); return torch.sort(a).values[:k].mean()
OBJ = {'worst': cvar, 'mean': lambda a: a.mean()}
def dictionary(preps, tms, dev):
    M, G = [], []
    for TE in (72, 100, 140):
        for TM in tms:
            for p in preps:
                M.append(dict(kind='b0', TE=TE, TM=TM, prep=p)); G.append(torch.zeros(B.NN, device=dev))
                for kind, n in (('pgse_long', 1), ('pgse_short', 1), ('dde', 1), ('ogse', 1), ('ogse', 2)):
                    if TM and kind == 'ogse': continue
                    bm = float(B.bvalue(B.classic(kind, TE, TM, n, 1.)[None])[0]) and max(b for b in (250, 500, 800, 1000, 1250, 1900, 2000, 3500) if B.classic(kind, TE, TM, n, b) is not None or b == 250)
                    for b in sorted({500, 1000, 2000, 3500, bm}):
                        g = B.classic(kind, TE, TM, n, b, dev)
                        if g is not None: M.append(dict(kind=f'{kind}{n}', TE=TE, TM=TM, prep=p, b=int(b))); G.append(g)
    return M, torch.stack(G)
class Proto:
    def __init__(s, g, TE, TM, prep, share): s.g, s.TE, s.TM, s.prep, s.share = g, TE, TM, prep, share
    def score(s, env, d, obj): C = env.coef(s.g, s.prep); return OBJ[obj](auc_worlds(env.logs(d, C, B.bvalue(s.g), s.TE, s.TM), s.share*TBUD/shot_time(s.TE, s.TM, s.prep, s.g.device))).item()
    def dump(s): return dict(g=[[round(v, 3) for v in r] for r in s.g.tolist()], TE=s.TE.tolist(), TM=s.TM.tolist(), prep=[B.PREP[p] for p in s.prep], share=s.share.tolist(), b=B.bvalue(s.g).tolist())
def from_dict(M, G, idx, share, dev): f = lambda k: torch.tensor([float(M[i][k]) for i in idx], device=dev); return Proto(G[idx], f('TE'), f('TM'), [B.PREP.index(M[i]['prep']) for i in idx], share)
def pick_classic(env, val, d, M, G, obj, dev, size=6):
    """same optimiser for every conventional pool: greedy forward + swaps, then continuous scan-time shares"""
    f = lambda k: torch.tensor([float(m[k]) for m in M], device=dev); TE, TM, prep = f('TE'), f('TM'), [B.PREP.index(m['prep']) for m in M]
    with torch.no_grad(): L = env.logs(d, torch.cat([env.coef(G[i:i+40], prep[i:i+40]) for i in range(0, len(G), 40)], 1), B.bvalue(G), TE, TM)
    lg = torch.log(L); mu = lg.mean(2); D = mu[:, 1]-mu[:, 0]; Z = (lg-mu[:, :, None]).flatten(1, 2); CV = torch.einsum('wni,wnj->wij', Z, Z)/(Z.shape[1]-2); NV = (1/L**2).mean((1, 2))*SD1**2; ts = shot_time(TE, TM, prep, dev)
    def val_of(I):
        """I (c,k) candidate index sets, equal time shares"""
        c, k = I.shape; nw = len(D); C = CV[:, I[:, :, None], I[:, None, :]]; dl = D[:, I]; nv = NV[:, I]*ts[I]*k/TBUD
        C = C+torch.diag_embed(nv)+4.+1e-8*torch.eye(k, device=dev); d2 = (dl*torch.linalg.solve(C, dl)).sum(-1); a = torch.special.ndtr(torch.sqrt(d2.clamp(min=1e-9)/2))
        return torch.sort(a, 0).values[:round(nw*.25)].mean(0) if obj == 'worst' else a.mean(0)
    ev = lambda I: torch.cat([val_of(I[j:j+3000]) for j in range(0, len(I), 3000)]); n = len(M); al = torch.arange(n, device=dev); best = None
    pr = torch.combinations(al, 2); v = ev(pr)
    for s0 in torch.topk(v, 4).indices.tolist():   # four starting pairs against local optima
        cur = pr[s0]; cv = v[s0].item()
        while True:
            opts = [torch.cat([cur.expand(n, -1), al[:, None]], 1)] if len(cur) < size else []
            opts += [torch.cat([cur[torch.arange(len(cur), device=dev) != j].expand(n, -1), al[:, None]], 1) for j in range(len(cur))]; nb = cv
            for o in opts:
                w = ev(o); w = torch.where(torch.stack([torch.bincount(r, minlength=n).max() == 1 for r in o[:0]]) if 0 else (torch.sort(o, 1).values.diff(dim=1) != 0).all(1), w, torch.zeros_like(w)); j = w.argmax()
                if w[j] > nb+2e-4: nb, nx = w[j].item(), o[j]
            if nb == cv: break
            cur, cv = nx, nb
        if best is None or cv > best[0]: best = (cv, cur)
    idx = best[1].tolist(); p = from_dict(M, G, idx, torch.full((len(idx),), 1/len(idx), device=dev), dev); return climb(env, val, d, p, obj, free=False, steps=80)[0]
def climb(env, val, d, p0, obj, free=True, steps=240, extra=None, lr=.03, size=6, log=None):
    """gradient ascent on waveform nodes and scan-time shares; keeps the state that is best on the validation worlds"""
    dev = p0.g.device; g, TE, TM, prep, sh = p0.g, p0.TE, p0.TM, list(p0.prep), p0.share
    if extra is not None: g, TE, TM, prep, sh = torch.cat([g, extra.g]), torch.cat([TE, extra.TE]), torch.cat([TM, extra.TM]), prep+list(extra.prep), torch.cat([sh*.7, extra.share*.3])
    mask = torch.tensor(np.array([B.windows(a, b) for a, b in zip(TE.tolist(), TM.tolist())]), dtype=torch.float32, device=dev); isb0 = (g.abs().amax(1) == 0)
    th = torch.atanh((g/B.GMAX).clamp(-.97, .97)).detach().requires_grad_(free); al = torch.log(sh+1e-4).detach().requires_grad_(True); opt = torch.optim.Adam(([dict(params=[th], lr=lr)] if free else [])+[dict(params=[al], lr=.05)]); fixedC = None
    wave = lambda: B.shape(th, mask)*(~isb0)[:, None] if free else g
    keep = torch.arange(len(g), device=dev); best = (p0.score(val, d, obj), p0); hist = [(0, p0.score(env, d, obj), best[0])]
    for it in range(steps):
        if it == steps//2 and len(keep) > size:
            keep = keep[torch.topk(torch.softmax(al[keep], 0), size).indices]
        w = wave(); gg = w[keep]; pk = [prep[i] for i in keep.tolist()]
        if free:   # two-pass gradient keeps memory bounded
            with torch.no_grad(): S = B.signal(env.Q, env.W, gg, pk)
        elif fixedC is None or fixedC.shape[1] != len(keep): S = B.signal(env.Q, env.W, gg, pk).detach(); fixedC = S
        else: S = fixedC
        Sd = S.detach().requires_grad_(True); bb = B.bvalue(gg); share = torch.softmax(al[keep], 0); shots = share*TBUD/shot_time(TE[keep], TM[keep], pk, dev)
        J = OBJ[obj](auc_worlds(env.logs(d, env.pinv@Sd, bb, TE[keep], TM[keep]), shots)); opt.zero_grad(); (-J).backward(retain_graph=free)
        if free:
            gg.backward(B.signal_grad(env.Q, env.W, gg.detach(), pk, Sd.grad))
        for q in opt.param_groups: q['lr'] = q.setdefault('lr0', q['lr'])*(.5+.5*np.cos(np.pi*it/steps))+1e-5
        opt.step()
        if it % 20 == 19 or it == steps-1:
            with torch.no_grad(): w = wave()[keep]; p = Proto(w.detach().clone(), TE[keep], TM[keep], [prep[i] for i in keep.tolist()], torch.softmax(al[keep], 0).detach().clone()); v = p.score(val, d, obj); hist.append((it+1, J.item(), v))
            if v > best[0] and len(keep) <= size: best = (v, p)
    return best[1], best[0], hist
def gradcheck(env, d, p, obj='mean', eps=1.):
    """directional derivative by finite difference versus the climbing gradient; returns ratio (1 = correct direction and size)"""
    dev = p.g.device; mask = torch.tensor(np.array([B.windows(a, b) for a, b in zip(p.TE.tolist(), p.TM.tolist())]), dtype=torch.float32, device=dev); g = p.g.clone().requires_grad_(True); S = B.signal(env.Q, env.W, p.g, p.prep); Sd = S.clone().requires_grad_(True)
    sh = p.share*TBUD/shot_time(p.TE, p.TM, p.prep, dev); f = lambda S, g: OBJ[obj](auc_worlds(env.logs(d, env.pinv@S, B.bvalue(g), p.TE, p.TM), sh)); f(Sd, g).backward(); G = g.grad+B.signal_grad(env.Q, env.W, p.g, p.prep, Sd.grad)
    u = G*mask; u = u-(u*mask).sum(1, keepdim=True)/mask.sum(1, keepdim=True)*mask; u = u/u.norm(); ff = lambda e: f(B.signal(env.Q, env.W, p.g+e*u, p.prep), p.g+e*u).item(); return (ff(eps)-ff(-eps))/(2*eps)/(G*u).sum().item()
def random_slots(k, rng, dev, preps, tms):
    TE = torch.tensor(rng.choice([72., 100., 140.], k), dtype=torch.float32, device=dev); TM = torch.tensor(rng.choice(tms, k), dtype=torch.float32, device=dev); pr = [B.PREP.index(p) for p in rng.choice(preps, k)]
    mask = torch.tensor(np.array([B.windows(a, b) for a, b in zip(TE.tolist(), TM.tolist())]), dtype=torch.float32, device=dev); t = np.arange(B.NN)*2.; th = sum(rng.normal(size=(k, 1))*np.sin(2*np.pi*rng.uniform(.002, .03, (k, 1))*t+rng.uniform(0, 6.28, (k, 1))) for _ in range(3))
    return Proto(B.shape(torch.tensor(th*.5, dtype=torch.float32, device=dev), mask).detach(), TE, TM, pr, torch.full((k,), 1/k, device=dev))
def main():
    P = argparse.ArgumentParser(); P.add_argument('--disease', required=True); P.add_argument('--out', required=True); P.add_argument('--nt', type=int, default=2048); P.add_argument('--spins', type=int, default=4000); P.add_argument('--steps', type=int, default=240)
    P.add_argument('--restarts', type=int, default=3); P.add_argument('--worlds', type=int, default=48); P.add_argument('--seed', type=int, default=41); P.add_argument('--device', default='cuda'); a = P.parse_args(); dev, d = a.device, a.disease; t0 = time.time()
    say = lambda *x: print(round(time.time()-t0, 1), *x, flush=True); env = Env([d], a.nt, a.spins, a.worlds, 150, a.seed, dev); val = Env([d], a.nt, a.spins, a.worlds, 150, a.seed+500, dev); say('banks', torch.cuda.max_memory_allocated()/2**30)
    tms = [0., 50., 100.]; prior = ('none', 'long', 'tm5'); Mp, Gp = dictionary(prior, tms, dev); Ma, Ga = dictionary(B.PREP, tms, dev); res = dict(disease=d, args=vars(a), arms={}); arms = {}; rng = np.random.default_rng(a.seed)
    std = [next(i for i, m in enumerate(Mp) if m['TE'] == 72 and m['TM'] == 0 and m['prep'] == p and m.get('b', 0) == b and m['kind'] in ('b0', 'pgse_long1')) for p, b in (('none', 0), ('none', 1000), ('none', 2000), ('long', 0))]
    arms['standard'] = from_dict(Mp, Gp, std, torch.full((4,), .25, device=dev), dev)
    for ob in ('worst', 'mean'):
        arms[f'prior_{ob}'] = pick_classic(env, val, d, Mp, Gp, ob, dev); arms[f'delay_{ob}'] = pick_classic(env, val, d, Ma, Ga, ob, dev); say(ob, 'conventional done')
    gc = [gradcheck(env, d, arms[k]) for k in ('prior_worst', 'delay_worst')]; res['gradcheck'] = gc; say('gradcheck', gc); assert all(.8 < v < 1.25 for v in gc), 'climbing gradient is wrong'
    def free(name, start, ob, preps):
        best = (-1,); H = []
        for r in range(a.restarts):
            p, v, h = climb(env, val, d, arms[start], ob, steps=a.steps, extra=random_slots(6, rng, dev, list(preps), tms) if r else None); H.append(h)
            if v > best[0]: best = (v, p)
        arms[name] = best[1]; res.setdefault('history', {})[name] = H; say(name, round(best[0], 4))
    free('free_worst', 'prior_worst', 'worst', prior); free('new_worst', 'delay_worst', 'worst', B.PREP); free('new_mean', 'delay_mean', 'mean', B.PREP)
    for k, p in arms.items():
        res['arms'][k] = dict(design={o: p.score(env, d, o) for o in OBJ}, val={o: p.score(val, d, o) for o in OBJ}, **p.dump()); say(k, {o: (round(res['arms'][k]['design'][o], 3), round(res['arms'][k]['val'][o], 3)) for o in OBJ}, list(zip(res['arms'][k]['prep'], p.TE.tolist(), p.TM.tolist(), [round(v) for v in res['arms'][k]['b']], [round(v, 2) for v in p.share.tolist()])))
    global SD1
    keep = SD1; res['noise_ladder'] = {}   # how much room is left if noise were smaller: tells whether climbing further can pay
    for q in (1, 2, 4, 16): SD1 = keep/q; res['noise_ladder'][q] = {k: {o: p.score(val, d, o) for o in OBJ} for k, p in arms.items()}
    SD1 = keep; res['seconds'] = time.time()-t0; json.dump(res, open(a.out, 'w')); say('DONE', {q: round(v['new_worst']['worst'], 3) for q, v in res['noise_ladder'].items()})
if __name__ == '__main__': main()
