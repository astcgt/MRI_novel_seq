"""Monte Carlo signal library: permeable spheres on a periodic lattice, all candidate waveforms at once."""
# preregistration: results/02_PREREGISTRATION.md ; output: results/lib2_s*.npz, results/direct_s*.npz
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make, bval, GAM, DT
P = argparse.ArgumentParser(); P.add_argument('--seed', type=int, required=True); P.add_argument('--out', required=True)
P.add_argument('--tissues', type=int, default=192); P.add_argument('--spins', type=int, default=40000); P.add_argument('--device', default='cuda')
P.add_argument('--direct', type=int, default=0); P.add_argument('--smoke', action='store_true')
SUB, GMAX, DR = 4, 80., (0., 3., 6., 10.)
BS = (500, 1000, 2000, 3500)
def library():
    W = []
    for TE in (70, 100, 140):
        for kind, n in (('pgse_long', 1), ('pgse_short', 1), ('dde', 1), ('ogse', 1), ('ogse', 2)): W.append((kind, TE, 0, n))
    for TM in (100, 200):
        for kind in ('pgse_short', 'dde'): W.append((kind, 70, TM, 1))
    M = []
    for i, (k, TE, TM, n) in enumerate(W):
        g, _ = make(k, TE, TM, n); bm = bval(g, GMAX)
        for b in BS:
            if b <= bm: M.append(dict(w=i, kind=k, TE=TE, TM=TM, n=n, b=b, G=GMAX*(b/bm)**.5))
    for TE, TM in ((70, 0), (100, 0), (140, 0)): M.append(dict(w=-1, kind='b0', TE=TE, TM=TM, n=0, b=0, G=0.))
    return W, M
LO, HI = np.array([5., .15, 0., .7, 1.1]), np.array([17., .5, .13, 1.3, 2.6])  # R, f, kappa, Di
def tissues(n, seed):
    from scipy.stats import qmc
    return LO + (HI-LO)*qmc.Sobol(5, seed=seed).random(n)
def run(X, W, M, N, dev, seed):
    torch.manual_seed(seed); K = len(X); t = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)[:, None]
    R, f, kap, Di, D0 = (t(X[:, j]) for j in range(5)); L = (4/3*np.pi*R**3/f)**(1/3)
    # x[0] is the encoded axis; kept unwrapped for phase
    x = (torch.rand(3, K, N, device=dev)-.5)*L; wrap = lambda y: y-L*torch.round(y/L)
    ins = (x**2).sum(0) < R*R; dt = DT/SUB
    pin, pex = kap*torch.sqrt(np.pi*dt/Di), kap*torch.sqrt(np.pi*dt/D0); si, se = torch.sqrt(2*dt*Di), torch.sqrt(2*dt*D0)
    gs = [make(*a) for a in W]; T = max(len(g) for g, _ in gs)
    A = torch.tensor(np.array([np.pad(g, (0, T-len(g)))*GAM*DT for g, _ in gs]), dtype=torch.float32, device=dev)
    ph = torch.zeros(len(W), K, N, device=dev); tout = torch.zeros(K, N, device=dev); S = torch.zeros(K, len(M), len(DR), device=dev)
    st = np.zeros((len(W), T), bool); [st.__setitem__((i, slice(0, len(s))), s) for i, (_, s) in enumerate(gs)]
    ends = {}; [ends.setdefault(len(g), []).append(i) for i, (g, _) in enumerate(gs)]
    tstore = {TM: torch.zeros(K, N, device=dev) for TM in {a[2] for a in W} if TM}
    rep = {a[2]: i for i, a in enumerate(W) if a[2]}; b0at = {int(m['TE']/DT): j for j, m in enumerate(M) if m['kind'] == 'b0'}
    for n in range(T):
        for _ in range(SUB):
            y = x + torch.randn_like(x)*torch.where(ins, si, se)
            i2 = (wrap(y)**2).sum(0) < R*R; ok = (i2 == ins) | (torch.rand(K, N, device=dev) < torch.where(ins, pin, pex))
            x = torch.where(ok, y, x); ins = torch.where(ok, i2, ins)
        for i in torch.nonzero(A[:, n]).flatten().tolist(): ph[i].add_(x[0], alpha=float(A[i, n]))
        tout += (~ins)*DT
        for TM, i in rep.items():
            if st[i, n]: tstore[TM] += (~ins)*DT
        def put(j, c, to):
            for d, r in enumerate(DR): S[:, j, d] = (c*torch.exp(to*r*1e-3)).mean(1)
        if n+1 in b0at: put(b0at[n+1], 1., tout)
        for i in ends.get(n+1, []):
            to = tout-tstore[W[i][2]] if W[i][2] else tout
            for j, m in enumerate(M):
                if m['w'] == i: put(j, torch.cos(ph[i]*m['G']), to)
    return S.cpu().numpy()
if __name__ == '__main__':
    a = P.parse_args(); t0 = time.time(); W, M = library()
    if a.smoke: a.tissues, a.spins = 4, 2000
    X = tissues(a.tissues, a.seed); out = []
    if a.direct:
        from scenarios import micro
        X = np.concatenate([micro(s, a.direct, np.random.default_rng(a.seed)) for s in ('size_only', 'exchange_only')])
    for c in range(0, len(X), 32): out.append(run(X[c:c+32], W, M, a.spins, a.device, a.seed*1000+c)); print(c, round(time.time()-t0, 1), flush=True)
    S = np.concatenate(out); assert np.isfinite(S).all(), 'non-finite signal'
    np.savez(a.out, X=X, S=S, meas=json.dumps(M)); print('DONE', S.shape, time.time()-t0)
