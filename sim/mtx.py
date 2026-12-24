"""Saturation-labelled exchange: short MT label, delay tm, then diffusion readout. Direct Monte Carlo per tissue.
preregistration: results/03_PREREGISTRATION.md ; output: results/mtx_s*.npz"""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make, bval, GAM, DT
SUB, GMAX, SAT, TPRE = 4, 80., .8, 300.
TMS = (5., 30., 80., 200.); PREP = ('none', 'long')+tuple(f'tm{int(t)}' for t in TMS)
READ = [('b0', 'pgse_long', 70, 0), ('b1000', 'pgse_long', 70, 1000), ('b2500', 'pgse_long', 70, 2500), ('short_b1000', 'pgse_short', 70, 1000), ('TE100_b1000', 'pgse_long', 100, 1000), ('TE100_b3500', 'pgse_long', 100, 3500)]
MEAS = [f'{p}|{r[0]}' for p in PREP for r in READ]
KEYS = ('R', 'f', 'kap', 'Di', 'De', 'Fi', 'Fe', 'kba', 'T1')
U = lambda a, b: ('u', a, b); N = lambda m, s: ('n', m, s)
C = dict(kap=U(.02, .08), Di=U(.8, 1.2), De=U(1.2, 2.5), kba=U(20, 40), T1=U(1200, 1800))
SC = {'null': [dict(R=N(7, 1), f=U(.2, .45), Fi=U(.05, .09), Fe=U(.10, .20))]*2,
 'location': [dict(R=N(8, 1.2), f=U(.3, .5), tot=U(.06, .14), inside=.75), dict(R=N(8, 1.2), f=U(.3, .5), tot=U(.06, .14), inside=.25)],
 'permeability': [dict(R=N(8, 1.2), f=U(.3, .5), Fi=U(.05, .08), Fe=U(.12, .18), kap=N(.07, .015)), dict(R=N(8, 1.2), f=U(.3, .5), Fi=U(.05, .08), Fe=U(.12, .18), kap=N(.028, .01))],
 'rectal': [dict(R=N(7, 1), f=U(.2, .45), Fi=U(.05, .09), Fe=U(.10, .20)), dict(R=N(6, 1), f=U(.15, .35), Fi=U(.05, .09), Fe=U(.12, .22))],
 'glioma': [dict(R=N(8.5, 1.4), f=U(.25, .5), Fi=U(.05, .09), Fe=U(.02, .06)), dict(R=N(10, 1.5), f=U(.2, .45), Fi=U(.05, .09), Fe=U(.04, .10))],
 'stromal_bph': [dict(R=N(7.5, 1), f=U(.35, .5), Fi=U(.06, .10), Fe=U(.04, .08)), dict(R=N(6, 1), f=U(.3, .5), Fi=U(.08, .14), Fe=U(.08, .16))],
 'pancreas': [dict(R=N(8, 1.2), f=U(.15, .35), Fi=U(.05, .09), Fe=U(.10, .20)), dict(R=N(6, 1), f=U(.15, .35), Fi=U(.05, .09), Fe=U(.08, .18))]}
def draw(sc, c, n, rng):
    d = {**C, **SC[sc][c]}; g = lambda v: v if np.isscalar(v) else (rng.uniform(v[1], v[2], n) if v[0] == 'u' else rng.normal(v[1], v[2], n)); q = {k: g(v) for k, v in d.items()}
    if 'tot' in q: q['Fi'], q['Fe'] = q['tot']*q['inside']/q['f'], q['tot']*(1-q['inside'])/(1-q['f'])
    q['R'] = np.clip(q['R'], 4.5, 15); q['kap'] = np.clip(q['kap'], .002, .13)
    return np.stack([q[k] for k in KEYS], 1)
def run(X, N, dev, seed):
    torch.manual_seed(seed); K = len(X); R, f, kap, Di, De, Fi, Fe, kba, T1 = (torch.tensor(X[:, j], dtype=torch.float32, device=dev)[:, None] for j in range(9))
    kba = kba*1e-3; L = (4/3*np.pi*R**3/f)**(1/3); wrap = lambda y: y-L*torch.round(y/L); dt = DT/SUB
    x = (torch.rand(3, K, N, device=dev)-.5)*L; ins = (x**2).sum(0) < R*R
    pin, pex = kap*torch.sqrt(np.pi*dt/Di), kap*torch.sqrt(np.pi*dt/De); si, se = torch.sqrt(2*dt*Di), torch.sqrt(2*dt*De)
    def walk(x, ins):
        for _ in range(SUB):
            y = x+torch.randn_like(x)*torch.where(ins, si, se); i2 = (wrap(y)**2).sum(0) < R*R
            ok = (i2 == ins) | (torch.rand(K, N, device=dev) < torch.where(ins, pin, pex)); x = torch.where(ok, y, x); ins = torch.where(ok, i2, ins)
        return x, ins
    P = len(PREP); m = torch.ones(P, K, N, device=dev); mb = torch.ones(P, K, 2, device=dev); T = int(TPRE/DT)
    start = {P-len(TMS)+i: T-int(t/DT) for i, t in enumerate(TMS)}; F = torch.cat([Fe, Fi], 1)
    for n in range(T):
        x, ins = walk(x, ins); w = ins.float(); ni = w.sum(1).clamp(min=1); no = (1-w).sum(1).clamp(min=1)
        act = [1]+[p for p, s in start.items() if n >= s]
        for p in act:
            if n == start.get(p, 0): mb[p] = 1-SAT
            mi = (m[p]*w).sum(1)/ni; mo = (m[p]*(1-w)).sum(1)/no
            tgt = torch.where(ins, mb[p][:, 1:], mb[p][:, :1]); k = torch.where(ins, kba*Fi, kba*Fe)
            m[p] += DT*(-k*(m[p]-tgt)+(1-m[p])/T1)
            if p > 1: mb[p] += DT*(kba*(torch.stack([mo, mi], 1)-mb[p])+(1-mb[p])/T1)
    x0 = x.clone(); g = [make(r[1], r[2])[0] for r in READ]; G = [0. if r[3] == 0 else GMAX*(r[3]/bval(a, GMAX))**.5 for r, a in zip(READ, g)]
    ph = torch.zeros(len(READ), K, N, device=dev); S = torch.zeros(K, P, len(READ), device=dev)
    for n in range(max(map(len, g))):
        x, ins = walk(x, ins); u = x[0]-x0[0]
        for i, a in enumerate(g):
            if n < len(a) and a[n] != 0 and G[i]: ph[i].add_(u, alpha=float(a[n]*G[i]*GAM*DT))
    for i in range(len(READ)): S[:, :, i] = (torch.cos(ph[i])[None]*m).mean(2).T
    return S.reshape(K, -1).cpu().numpy()
if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('--seed', type=int, required=True); A.add_argument('--out', required=True); A.add_argument('--n', type=int, default=350); A.add_argument('--spins', type=int, default=30000); A.add_argument('--device', default='cuda'); a = A.parse_args()
    rng = np.random.default_rng(a.seed); X, lab = [], []
    for s in SC:
        for c in (0, 1): X.append(draw(s, c, a.n, rng)); lab += [(s, c)]*a.n
    X = np.concatenate(X); o = rng.permutation(len(X)); t0 = time.time(); S = np.zeros((len(X), len(MEAS)), np.float32)
    for c in range(0, len(X), 64): S[o[c:c+64]] = run(X[o[c:c+64]], a.spins, a.device, a.seed*10000+c)
    assert np.isfinite(S).all(); np.savez(a.out, X=X, S=S, sc=[l[0] for l in lab], y=[l[1] for l in lab], meas=MEAS); print('DONE', S.shape, round(time.time()-t0, 1))
