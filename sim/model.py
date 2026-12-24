"""Two exchanging compartments (sphere + hindered) plus free fluid. Units: ms, um, um^2/ms."""
import numpy as np, torch
from scipy.optimize import brentq
torch.set_num_threads(2)
GAM = 2.675e8*1e-3*1e-3*1e-6   # rad/(ms um (mT/m)): 2.675e8 rad/s/T
DT, RAMP = 0.25, 1.25
_f = lambda a: (a*a-2)*np.sin(a)+2*a*np.cos(a)
def roots(n):
    x = np.linspace(.5, 3.3*n+3, 20000); y = _f(x)
    return np.array([brentq(_f, x[i], x[i+1]) for i in range(len(x)-1) if y[i]*y[i+1] < 0][:n])
AL = roots(5)
def lobe(T, a, d, s=1.):
    t = (np.arange(T)+.5)*DT
    return s*np.clip(np.minimum((t-a)/RAMP, (a+d-t)/RAMP), 0, 1)
def bip(T, a, w): return lobe(T, a, w/2) - lobe(T, a+w/2, w/2)
def ogse(T, a, w, n):
    # cosine-like: end lobes have exactly half the area of the 2n-1 inner lobes, ramps included
    h = (w+RAMP*(1-n)-RAMP*(1-n))/(4*n); full = 2*h; half = (full-RAMP)/2+RAMP
    full = (w-2*half)/(2*n-1); half = (full-RAMP)/2+RAMP
    for _ in range(50): full = (w-2*half)/(2*n-1); half = (full-RAMP)/2+RAMP
    fine = lambda a0, d, s: s*np.interp(np.arange(T*10)*DT/10+DT/20, [a0, a0+RAMP, a0+d-RAMP, a0+d], [0, 1, 1, 0]).reshape(T, 10).mean(1)
    g = fine(a, half, 1.); t0 = a+half
    for i in range(2*n-1): g = g + fine(t0, full, (-1)**(i+1)); t0 += full
    g = g + fine(t0, half, 1.)
    on = np.abs(g) > 0; return g - on*g.sum()/on.sum()
def make(kind, TE, TM=0., n=1):
    """returns effective unit waveform and boolean storage mask"""
    T = int(round((TE+TM)/DT)); st = np.zeros(T, bool)
    m = TE/2; a1, w1 = 4., m-8.; a2, w2 = m+TM+4., m-19.
    w = min(w1, w2)
    if TM: st[int(m/DT):int((m+TM)/DT)] = True
    if kind == 'pgse_long':  g = lobe(T, a1, w) - lobe(T, a2+w2-w, w)
    if kind == 'pgse_short': d = min(w, 14.); g = lobe(T, m-4-d, d) - lobe(T, a2, d)
    if kind == 'ogse': g = ogse(T, a1+w1-w, w, n) + ogse(T, a2, w, n)
    if kind == 'dde': g = bip(T, a1+w1-w, w) + bip(T, a2, w)
    if kind == 'sde1': g = bip(T, a1, w1)
    if kind == 'b0': g = np.zeros(T)
    return g, st
def bval(g, G):
    q = np.cumsum(g)*DT*GAM*G; return (q*q).sum()*DT*1e3   # s/mm^2
def signal(p, g, st, G):
    """p: dict of tensors R,k,f,Di,De,T2i,T2e,fw,T1"""
    R, k, f = p['R'], p['k'], p['f']; ki, ke = k, k*f/(1-f)
    gg = GAM*G*g; q = np.cumsum(gg)*DT
    Mi, Me, Mw = (1-p['fw'])*f, (1-p['fw'])*(1-f), p['fw'].clone()
    al = torch.tensor(AL, dtype=torch.float32)[:, None]
    B = 2*(R/al)**2/(al**2-2); r = al**2*p['Di']/R**2
    ed, w = torch.exp(-r*DT), (1-torch.exp(-r*DT))/r
    H = torch.zeros_like(B); s = ki+ke; e = torch.exp(-s*DT); feq = ke/s
    e1, eT = torch.exp(-DT/p['T1']), None
    di, de = torch.exp(-DT/p['T2i']), torch.exp(-DT/p['T2e'])
    for n in range(len(g)):
        if gg[n] != 0:
            H1 = H*ed + float(gg[n])*w
            ri = float(gg[n])*(B*(H+H1)/2).sum(0)*DT; H = H1
        else:
            H = H*ed; ri = 0.
        b = float(q[n]**2)*DT
        if st[n]: Mi = Mi*e1; Me = Me*e1; Mw = Mw*np.exp(-DT/4000)
        else: Mi = Mi*di; Me = Me*de; Mw = Mw*np.exp(-DT/1000)
        if gg[n] != 0: Mi = Mi*torch.exp(-ri)
        if b > 0: Me = Me*torch.exp(-b*p['De']); Mw = Mw*np.exp(-3*b)
        tot = Mi+Me; Mi = tot*feq + (Mi-tot*feq)*e; Me = tot-Mi
    return (Mi+Me+Mw)*(.5 if st.any() else 1.)
