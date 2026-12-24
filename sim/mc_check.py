import numpy as np, torch, json, sys
from model import *
seed=int(sys.argv[1]); rng=np.random.default_rng(seed)
def mc(R,kap,f,Di,D0,waves,N=24000,sub=5):
    L=(4/3*np.pi*R**3/f)**(1/3); dt=DT/sub; x=rng.uniform(-L/2,L/2,(N,3)); wrap=lambda y:y-L*np.round(y/L)
    ins=(x**2).sum(1)<R*R; ins0=ins.copy(); stay=ins.copy(); T=max(len(g) for g,_ in waves); ph=np.zeros((len(waves),N))
    W=np.array([np.pad(g*GAM*G,(0,T-len(g))) for g,G in waves])
    pi,pe=kap*np.sqrt(np.pi*dt/Di),kap*np.sqrt(np.pi*dt/D0)
    for n in range(T):
        for _ in range(sub):
            y=x+rng.normal(size=(N,3))*np.sqrt(2*dt*np.where(ins,Di,D0))[:,None]
            i2=(wrap(y)**2).sum(1)<R*R
            ok=(i2==ins)|(rng.random(N)<np.where(ins,pi,pe)); x[ok]=y[ok]; ins=np.where(ok,i2,ins); stay&=ins
        ph+=W[:,n:n+1]*x[:,0]*DT
    return np.cos(ph).mean(1), (ins0&stay).sum()/ins0.sum(), T*DT
out=[]
R,tau=[(8.5,43),(8.5,100),(13,43),(13,100),(8.5,1e7),(13,1e7)][seed]; f,Di,D0=.45,1.,2.
kap=R/3/(tau-R*R/15/Di)
ws=[(make(*a)[0],G) for a in [('pgse_long',100),('pgse_short',100),('dde',140),('ogse',140)] for G in (40,80)]
S,surv,TT=mc(R,kap,f,Di,D0,ws); print('R',R,'tau set',tau,'tau measured',round(-TT/np.log(surv+1e-12),1),file=sys.stderr)
big=1e9; t=lambda v:torch.tensor([float(v)])
p=dict(R=t(R),k=t(1/tau),f=t(f),Di=t(Di),De=t(D0/(1+f/2)),T2i=t(big),T2e=t(big),fw=t(0),T1=t(big))
for (g,G),s in zip(ws,S):
    m=signal(p,g,np.zeros(len(g),bool),G).item(); out.append([R,tau,round(bval(g,G)),round(float(s),3),round(m,3)])
print(json.dumps(out))
