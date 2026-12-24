"""Follow-up to step 10: (1) novelty of one waveform per free control with both signals simulated directly, so the result does not rest on the
surrogate; (2) number of independent quantities for pools of equal size. preregistration: results/10_PREREGISTRATION.md (post hoc check,
declared in the audit) ; output: results/10_direct_<target>.json"""
import json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, autoseq as A, freeseq as F, closure as K
G_POS, MAX_NOV = 1., 1.
def main():
    target, out = sys.argv[1], sys.argv[2]; assert not os.path.exists(out); dev, t0, seed = 'cuda', time.time(), 1010; say = lambda *x: print(round(time.time()-t0), *x, flush=True); rng = np.random.default_rng(seed); ct = F.Controls(F.known_controls()+[F.random_control(rng) for _ in range(64)], dev); nkc = len(F.known_controls()); Gk, Ik, name = F.atoms_known(ct); If = torch.arange(nkc, len(ct.c), device=dev).repeat_interleave(12); Gf = F.random_waves(ct, If, rng); nk = len(Gk)
    env = F.Env(3072, 3000, seed, dev, ct); G, I = torch.cat([Gk, Gf]), torch.cat([Ik, If]); C = env.coef(G, I); del env.Q, env.W; torch.cuda.empty_cache(); bv = B.bvalue(G); w = F.world(target, 64, 500, seed*7, seed*7+1, .25, dev); L = F.images(w, C, bv, ct, I); Z = K.center(L); st = F.lda(L); u = K.unit(st[2], ct, I).double(); say('bank')
    r = dict(target=target, seed=seed); low = st[2]/K.QS[-1]**2
    def direct(lib, atoms): nv = K.Naive(Z[:, :, lib], low[:, lib]); z = Z[:, :, atoms]; nv.cross = torch.einsum('wni,wna->wia', nv.Z, z)/z.shape[1]; return K.direct_novelty(nv, w, G[lib], I[lib], G[atoms], I[atoms], ct, u[:, atoms], dev).mean(0).cpu().numpy()
    nomt = [i for i in range(nk) if name[i][0] == 'none' and name[i][2] == 0]; mt = [name.index(('mt300', 72., 0, 'b0', 0))]; one = [nk+12*k+3 for k in range(64)]; r['positive_direct'] = float(direct(nomt, mt)[0]); d = direct(list(range(nk)), one); r['free_direct'] = dict(max=float(d.max()), median=float(np.median(d)), p90=float(np.quantile(d, .9)), above1=int((d > 1).sum()), n=64, values=[round(float(v), 4) for v in d]); say(r['positive_direct'], {k: v for k, v in r['free_direct'].items() if k != 'values'})
    X = torch.einsum('wni,wnj->wij', Z, Z)/Z.shape[1]; ts = ct.shot(I).double(); f = np.arange(nk, len(G)); pools = dict(known=np.arange(nk), free=np.sort(rng.choice(f, nk, False)), mixed=np.sort(np.concatenate([rng.choice(nk, nk//2, False), rng.choice(f, nk-nk//2, False)]))); r['dims'] = {}
    for q in (1, 2, 4, 8, 16, 30): r['dims'][q] = {k: float((K.dims(X[:, j][:, :, j], st[2][:, j].double()*ts[j]*len(j)/A.TBUD/q**2, 1.) > 1).double().sum(1).mean()) for k, j in pools.items()}
    say('dims', r['dims']); r['pass'] = r['positive_direct'] > G_POS and r['free_direct']['max'] <= MAX_NOV; r['verdict'] = 'PASS' if r['pass'] else 'VOID' if r['positive_direct'] <= G_POS else 'FAIL'; json.dump(r, open(out, 'w'), indent=1); say('DONE', r['verdict'])
if __name__ == '__main__': main()
