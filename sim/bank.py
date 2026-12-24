"""Trajectory bank: spins are simulated once, then the signal of ANY gradient waveform is a differentiable linear phase of stored positions.
Waveforms are piecewise linear between nodes 2 ms apart; the stored moments make the phase exact for that shape."""
import math, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GAM, DT, make
from worlds import LO, HI
SUB, NODE, TMAX, GMAX, SAT, TPRE = 4, 2., 240., 80., .8, 300.
NN = int(TMAX/NODE)+1; PREP = ('none', 'long', 'tm5', 'tm30', 'tm80', 'tm200'); TMS = (5., 30., 80., 200.)
TEND = {'none': 0., 'long': 300., 'tm5': 20., 'tm30': 45., 'tm80': 95., 'tm200': 215.}   # extra time per shot, ms
RE = int(NODE/DT)
class Walker:
    def __init__(s, X, N, dev, seed):
        torch.manual_seed(seed); s.K, s.N, s.dev = len(X), N, dev
        s.R, s.f, s.kap, Di, De, s.Fi, s.Fe, s.kba, s.T1 = (torch.tensor(X[:, j], dtype=torch.float32, device=dev)[:, None] for j in range(9))
        s.kba = s.kba*1e-3; s.L = (4/3*np.pi*s.R**3/s.f)**(1/3); dt = DT/SUB
        s.x = (torch.rand(3, s.K, N, device=dev)-.5)*s.L; s.ins = (s.x**2).sum(0) < s.R**2
        s.pin, s.pex = s.kap*torch.sqrt(np.pi*dt/Di), s.kap*torch.sqrt(np.pi*dt/De); s.si, s.se = torch.sqrt(2*dt*Di), torch.sqrt(2*dt*De)
    def step(s):
        for _ in range(SUB):
            y = s.x+torch.randn_like(s.x)*torch.where(s.ins, s.si, s.se); w = y-s.L*torch.round(y/s.L); i2 = (w**2).sum(0) < s.R**2
            ok = (i2 == s.ins) | (torch.rand(s.K, s.N, device=s.dev) < torch.where(s.ins, s.pin, s.pex)); s.x = torch.where(ok, y, s.x); s.ins = torch.where(ok, i2, s.ins)
    def prepare(s):
        """same saturation physics as sim/mtx.py; returns per-spin longitudinal weight (preps,K,N)"""
        P = len(PREP); m = torch.ones(P, s.K, s.N, device=s.dev); mb = torch.ones(P, s.K, 2, device=s.dev); T = int(TPRE/DT)
        start = {P-len(TMS)+i: T-int(t/DT) for i, t in enumerate(TMS)}
        for n in range(T):
            s.step(); w = s.ins.float(); ni = w.sum(1).clamp(min=1); no = (1-w).sum(1).clamp(min=1); k = torch.where(s.ins, s.kba*s.Fi, s.kba*s.Fe)
            for p in [1]+[p for p, a in start.items() if n >= a]:
                if n == start.get(p, 0): mb[p] = 1-SAT
                mi = (m[p]*w).sum(1)/ni; mo = (m[p]*(1-w)).sum(1)/no; tgt = torch.where(s.ins, mb[p][:, 1:], mb[p][:, :1])
                m[p] += DT*(-k*(m[p]-tgt)+(1-m[p])/s.T1)
                if p > 1: mb[p] += DT*(s.kba*(torch.stack([mo, mi], 1)-mb[p])+(1-mb[p])/s.T1)
        return m
def make_bank(X, N, dev, seed, chunk=300):
    Q = torch.zeros(len(X), 3*N, NN, dtype=torch.float16); W = torch.zeros(len(X), N, len(PREP), dtype=torch.float16)
    Q, W = Q.to(dev), W.to(dev)
    for c in range(0, len(X), chunk):
        w = Walker(X[c:c+chunk], N, dev, seed*1000+c); W[c:c+chunk] = w.prepare().permute(1, 2, 0).half(); x0 = w.x.clone(); acc = torch.zeros(2, 3, w.K, N, device=dev)
        for n in range(int(TMAX/DT)):
            w.step(); u = w.x-x0; a = ((n+.5) % RE)/RE; acc[0] += u*(1-a)*DT; acc[1] += u*a*DT
            if (n+1) % RE == 0: j = n//RE; Q[c:c+chunk, :, j] = acc[0].permute(1, 0, 2).reshape(w.K, -1).half(); acc = torch.stack([acc[1], torch.zeros_like(acc[1])])
        Q[c:c+chunk, :, NN-1] = acc[0].permute(1, 0, 2).reshape(w.K, -1).half()
    return Q, W
def windows(TE, TM):
    t = np.arange(NN)*NODE; m = TE/2
    return ((t > 4) & (t < m-4)) | ((t > m+TM+4) & (t < TE+TM-15))
def balance(g):
    p, n = g.clamp(min=0).sum(-1, keepdim=True), (-g).clamp(min=0).sum(-1, keepdim=True); s = torch.minimum(p, n)
    return g.clamp(min=0)*s/(p+1e-6)-(-g).clamp(min=0)*s/(n+1e-6)
def shape(theta, mask):
    """free waveform: |g| <= 80 mT/m, slew <= 70 T/m/s and zero net area by construction"""
    a = GMAX*torch.tanh(theta)*mask; p = torch.nn.functional.pad(a, (1, 1)); return balance((.8*a+.1*(p[:, 2:]+p[:, :-2]))*mask)
_t = (np.arange(int(TMAX/DT))+.5)*DT/NODE; _i = _t.astype(int); _B = np.zeros((len(_t), NN), np.float32); _B[np.arange(len(_t)), _i] = 1-(_t-_i); _B[np.arange(len(_t)), _i+1] = _t-_i
def bvalue(g): q = torch.cumsum(g @ torch.tensor(_B.T, device=g.device), -1)*DT*GAM; return (q*q).sum(-1)*DT*1e3
def classic(kind, TE, TM, n, b, dev='cpu'):
    g, _ = make(kind, TE, TM, n); g = np.pad(g, (0, int(TMAX/DT)-len(g))); a = torch.tensor((g @ _B)/_B.sum(0)*windows(TE, TM), dtype=torch.float32, device=dev)[None]
    a = balance(a/a.abs().max()*GMAX); bm = float(bvalue(a)[0]); return None if b > bm else a[0]*(b/bm)**.5
def signal(Q, W, g, prep, chunk=200):
    """g (M,NN) mT/m, prep index per measurement -> S (K,M); weights average the three axes"""
    out = []; w3 = W.shape[1]
    for c in range(0, len(Q), chunk):
        ph = torch.matmul(Q[c:c+chunk], (g.T*GAM*16).half())/16 if Q.dtype == torch.float16 else torch.matmul(Q[c:c+chunk], g.T*GAM)
        co = torch.cos(ph.float()).view(-1, 3, w3, g.shape[0]).mean(1); out.append((co*W[c:c+chunk][:, :, prep].float()).mean(1))
    return torch.cat(out)
def signal_grad(Q, W, g, prep, adj, chunk=100):
    """d(sum adj*S)/dg in full precision; half-precision autograd underflows to zero here"""
    out = torch.zeros_like(g); N = W.shape[1]
    for c in range(0, len(Q), chunk):
        q = Q[c:c+chunk].float(); k = len(q); si = torch.sin(torch.matmul(q, g.T*GAM)).view(k, 3, N, -1)
        a = (si*W[c:c+chunk][:, None, :, prep].float()*adj[c:c+chunk][:, None, None, :]).view(k, 3*N, -1); out -= torch.einsum('kim,kin->mn', a, q)*GAM/(3*N)
    return out
def sobol(n, seed):
    from scipy.stats import qmc
    return LO+(HI-LO)*qmc.Sobol(9, seed=seed).random(n)
