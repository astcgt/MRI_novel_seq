# preregistration: results/04_PREREGISTRATION.md (development diagnosis, uses no sealed seed)
"""Development-only diagnosis of proxy versus direct score, and the precision a new mechanism would need. No conclusion-bearing gate here.
output: results/05_diag_<disease>.json"""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, worlds as Wd, autoseq as A, seal_test as T
def main():
    p = argparse.ArgumentParser(); p.add_argument('--disease', required=True); p.add_argument('--out', required=True); a = p.parse_args(); dev, d = 'cuda', a.disease; t0 = time.time()
    arms = {k: v for k, v in T.load(f'results/auto_{d}.json', dev).items() if k in ('standard', 'prior_worst', 'new_worst', 'new_mean')}; res = dict(disease=d); cv = lambda v: float(np.sort(v)[:max(1, round(len(v)*.25))].mean())
    env = A.Env([], 2048, 4000, 1, 1, 60007, dev)
    for wi, seed in ((0., 60100), (.25, 60200)):
        NW, NT = 32, 40; rng = np.random.default_rng(seed); st = rng.bit_generator.state; Xw, q = Wd.draw(d, NW, NT, rng, wi); hyp = np.random.default_rng(0); hyp.bit_generator.state = st; Xt, qt = T.draw_like(d, NW, 1000, hyp, wi, seed+1)
        Xf = Xw.reshape(-1, 9); S = {k: [] for k in arms}; t = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)[..., None]
        for c in range(0, len(Xf), 240):
            Q, W = B.make_bank(Xf[c:c+240], 6000, dev, seed+c, chunk=120)
            for k in arms: S[k].append(B.signal(Q, W, arms[k].g, arms[k].prep, chunk=24))
            del Q, W
        for k, P in arms.items():
            b = B.bvalue(P.g); C = env.coef(P.g, P.prep); D = torch.cat(S[k]).view(NW, 2, NT, -1); Su = torch.tensor(A.poly(Xw), device=dev)@C; e = Su-D; cls = (e.mean(2)[:, 1]-e.mean(2)[:, 0])
            te = lambda s: T.compose(s, b, P.TE, P.TM, t(q['fw']), t(q['T2']), t(Xw[..., 8])); tr = T.compose(torch.tensor(A.poly(Xt), device=dev)@C, b, P.TE, P.TM, t(qt['fw']), t(qt['T2']), t(Xt[..., 8])); shots = P.share*A.TBUD/A.shot_time(P.TE, P.TM, P.prep, dev); sd = A.SD1/torch.sqrt(shots); out = {}
            for nm, s in (('direct', D), ('surrogate', Su)): g = torch.Generator(device=dev).manual_seed(5); out[nm] = [T.auc(T.fit_auc(tr[w], te(s)[w], sd, g)) for w in range(NW)]
            out['formula_big'] = A.auc_worlds(tr, shots).tolist(); res[f'{k}|{wi}'] = dict(rmse=float((e**2).mean().sqrt()), rmse_max=float((e**2).mean((0, 1, 2)).sqrt().max()), class_bias_rms=float((cls**2).mean().sqrt()), worst={n: cv(np.array(v)) for n, v in out.items()}, mean={n: float(np.mean(v)) for n, v in out.items()}, per_world=out)
            print(k, wi, {n: round(v, 3) for n, v in res[f'{k}|{wi}']['worst'].items()}, {n: round(v, 3) for n, v in res[f'{k}|{wi}']['mean'].items()}, 'rmse', round(res[f'{k}|{wi}']['rmse'], 4), 'class bias', round(res[f'{k}|{wi}']['class_bias_rms'], 4), flush=True)
    print('time', time.time()-t0, flush=True)
    # specification: how precise must a new, independent measurement of a parameter be to buy +0.05 for the worst quartile?
    names = {'R': [0], 'f': [1], 'kap': [2], 'Fi': [5], 'Fe': [6], 'Fi/Fe': [5, 6]}; res['spec'] = {}
    neutral = {k: ((1., 1.) if k != 'f' else (0., 0.)) for k in ('kap', 'Fi')}; keep = dict(Wd.REL[d])
    for mode in ('assumed', 'neutral_unsourced'):
        Wd.REL[d] = dict(keep) if mode == 'assumed' else {**keep, **neutral}; X, q = Wd.draw(d, 200, 200, np.random.default_rng(777), .25); P = arms['prior_worst']; b = B.bvalue(P.g); L = T.compose(torch.tensor(A.poly(X), device=dev)@env.coef(P.g, P.prep), b, P.TE, P.TM, t(q['fw']), t(q['T2']), t(X[..., 8])); sh = P.share*A.TBUD/A.shot_time(P.TE, P.TM, P.prep, dev)
        z = lambda ix, s: torch.log(torch.tensor(X[..., ix[0]]/(X[..., ix[1]] if len(ix) > 1 else 1), dtype=torch.float32, device=dev))+torch.randn(X.shape[:3], device=dev)*s
        def score(extra):
            lg = torch.log(L); nv = (1/L**2).mean((1, 2))*A.SD1**2/sh; M = lg.shape[-1]; F = torch.cat([lg]+[e[..., None] for e in extra], -1); mu = F.mean(2); Z = F-mu[:, :, None]; C = torch.einsum('wcni,wcnj->wij', Z, Z)/(2*Z.shape[2]-2); o = torch.zeros(F.shape[-1], device=dev); o[:M] = 1
            C = C+torch.diag_embed(torch.cat([nv, torch.full((len(nv), len(extra)), 1e-8, device=dev)], 1))+4*o[:, None]*o[None]; dl = mu[:, 1]-mu[:, 0]; return A.cvar(torch.special.ndtr(torch.sqrt((dl*torch.linalg.solve(C, dl)).sum(-1).clamp(min=1e-9)/2))).item()
        base = score([]); res['spec'][mode] = dict(base=base, **{n: {str(s): score([z(ix, s)])-base for s in (.02, .05, .1, .2, .4)} for n, ix in names.items()}); print(mode, 'base', round(base, 3), {n: {s: round(v, 3) for s, v in r.items()} for n, r in res['spec'][mode].items() if n != 'base'}, flush=True)
    Wd.REL[d] = keep; res['seconds'] = time.time()-t0; json.dump(res, open(a.out, 'w')); print('DONE', res['seconds'])
if __name__ == '__main__': main()
