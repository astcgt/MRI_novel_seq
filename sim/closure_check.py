"""Follow-up to step 10: the ceiling comparison there fell back to the known picks, so both arms were identical. Here the free arm is forced
to use free atoms. preregistration: results/10_PREREGISTRATION.md (post hoc check, declared in the audit) ; output: results/10_check_<target>.json"""
import json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, autoseq as A, storage as S, freeseq as F, closure as K
MAX_CEIL = .02
def grow(st, q, start, pool, kmax):
    """greedy continuation from a fixed start, adding only atoms in pool"""
    D, C, nv = (v.double() for v in st); base = C+4.; n = torch.diag_embed(nv/q**2); full = base+n; ix = list(start)
    while len(ix) < kmax:
        c = torch.linalg.cholesky(full[:, ix][:, :, ix]); y = torch.cholesky_solve(D[:, ix, None], c)[..., 0]; d2 = (D[:, ix]*y).sum(1); X = torch.cholesky_solve(full[:, ix], c); r = (torch.diagonal(full, dim1=1, dim2=2)-(full[:, ix]*X).sum(1)).clamp(min=1e-14); v = torch.sort(torch.special.ndtr(torch.sqrt((d2[:, None]+(D-(full[:, ix]*y[:, :, None]).sum(1))**2/r).clamp(min=0)/2)), 0).values[:round(len(D)*.25)].mean(0); m = torch.zeros_like(v); m[pool] = 1; m[ix] = 0; ix.append(int((v*m).argmax()))
    return ix
def main():
    target, out = sys.argv[1], sys.argv[2]; assert not os.path.exists(out); dev, t0, seed = 'cuda', time.time(), 1020; rng = np.random.default_rng(seed); say = lambda *x: print(round(time.time()-t0), *x, flush=True); ct = F.Controls(F.known_controls()+[F.random_control(rng) for _ in range(64)], dev); nkc = len(F.known_controls()); Gk, Ik, _ = F.atoms_known(ct); If = torch.arange(nkc, len(ct.c), device=dev).repeat_interleave(12); G, I = torch.cat([Gk, F.random_waves(ct, If, rng)]), torch.cat([Ik, If]); nk = len(Gk); bv = B.bvalue(G)
    env = F.Env(3072, 3000, seed, dev, ct); CA = env.coef(G, I); del env.Q, env.W; torch.cuda.empty_cache(); env = F.Env(3072, 3000, seed+500, dev, ct); CB = env.coef(G, I); del env.Q, env.W; torch.cuda.empty_cache(); say('banks'); NW = 96
    st = F.lda(F.images(F.world(target, NW, 400, seed*7, seed*7+1, .25, dev), CA, bv, ct, I)); te, tr = F.world(target, NW, 500, seed*7, seed*7+2, .25, dev), F.world(target, NW, 1500, seed*7, seed*7+3, .25, dev); kn, fr = list(range(nk)), list(range(nk, len(G))); r = dict(target=target, seed=seed, ceiling={})
    for q in (1, 8, 30):
        k24 = K.greedy(tuple(v[:, :nk] if v.dim() == 2 else v[:, :nk, :nk] for v in st), q, 24)[0]; arms = dict(known24=k24, known12=k24[:12], known12_free12=grow(st, q, k24[:12], fr, 24), free24=grow(st, q, k24[:1], fr, 25)[1:]); r['ceiling'][q] = {}; per = {}
        for nm, j in arms.items():
            f = lambda w: F.images(w, CB[:, j], bv[j], ct, I[j]); a, b = f(tr), f(te); sd = torch.full((len(j),), A.SD1/q, device=dev); g = torch.Generator(device=dev).manual_seed(5); per[nm] = np.array([F.fit_auc(a[i], b[i], sd, g, ridge=1e-6, reps=2) for i in range(NW)]); r['ceiling'][q][nm] = S.cv(per[nm])
        d = {x: per[x]-per['known24'] for x in ('known12_free12', 'free24')}; r['ceiling'][q]['paired_mean_diff'] = {x: [float(v.mean()), float(v.std()/np.sqrt(NW))] for x, v in d.items()}; say(q, r['ceiling'][q])
    r['pass'] = r['ceiling'][30]['known12_free12']-r['ceiling'][30]['known24'] <= MAX_CEIL; r['verdict'] = 'PASS' if r['pass'] else 'VOID or open'; json.dump(r, open(out, 'w'), indent=1); say('DONE', r['pass'])
if __name__ == '__main__': main()
