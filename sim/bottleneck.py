"""Development only: is the storage-MT block active, and what limits separability (noise, or tissue variability in which parameter)?
preregistration: results/06_PREREGISTRATION.md (diagnosis, no sealed seed) ; output: results/06_bottleneck_<target>.json"""
import json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, worlds as Wd, autoseq as A, seal_test as T, storage as S
def main():
    d, dev, t0 = sys.argv[1], 'cuda', time.time(); T.NREP = 4; env = S.Env(2048, 4000, 83, dev); r = json.load(open(f'results/06_screen_{d}.json')); f = lambda v: A.Proto(*(torch.tensor(v[q], dtype=torch.float32, device=dev) for q in ('g', 'TE', 'TM')), [B.PREP.index(p) for p in v['prep']], torch.tensor(v['share'], device=dev)/sum(v['share'])); arms = {k: f(v) for k, v in r['protocols'].items() if k != 'new'}; out = {}
    g = torch.stack([torch.zeros(B.NN, device=dev), B.classic('pgse_long', 72, 100, 1, 2000, dev)]); w = torch.tensor(A.poly(S.tissues(d, 1, 400, 5, 6, 0.)[0][0, 0]), device=dev)
    out['storage_block'] = {p: [round(float(v), 4) for v in (w@env.coef(g, [B.PREP.index(p)]*2)).mean(0)] for p in ('none', 'sto@72_100', 'stoMT@72_100')}; print(out['storage_block'], flush=True)
    sw = lambda P, q: A.Proto(P.g, P.TE, P.TM, P.prep, P.share)
    # force the new block in by replacing each member of the prior protocol in turn (best of all replacements)
    ev = lambda a, nw=200: {k: round(S.cv(v), 4) for k, v in S.evaluate(a, d, env, 8300, nw, 150, 500, dev).items()}; P = arms['prior']; alt = {}
    for j in range(len(P.g)):
        for b in (0, 1000, 3500):
            q = [torch.cat([v[:j], v[j+1:], v[j:j+1]]) for v in (P.g, P.TE, P.TM, P.share)]; q[0] = q[0].clone(); q[0][-1] = B.classic('pgse_long', 72, 100, 1, b, dev) if b else 0; q[1] = q[1].clone(); q[1][-1] = 72; q[2] = q[2].clone(); q[2][-1] = 100; pr = [p for i, p in enumerate(P.prep) if i != j]+[B.PREP.index('stoMT@72_100')]; alt[f'{j}_{b}'] = A.Proto(q[0], q[1], q[2], pr, q[3])
    e = ev({'prior': P, **alt}); out['forced'] = dict(prior=e['prior'], best=max(v for k, v in e.items() if k != 'prior')); print('forced', out['forced'], flush=True)
    sd = A.SD1; out['noise_ladder'] = {}
    for q in (1, 2, 4, 8): A.SD1 = sd/q; out['noise_ladder'][q] = ev(arms); print('noise /', q, out['noise_ladder'][q], flush=True)
    A.SD1 = sd; tis = S.tissues; out['freeze'] = {}   # remove one source of between-patient variability at a time
    IX = dict(R=[0], f=[1], kap=[2], Di_De=[3, 4], MT=[5, 6, 7], T1=[8])
    for nm in list(IX)+['fw', 'T2', 'x']:
        def fr(*a, nm=nm):
            t, b, q = tis(*a); t, b = t.copy(), b.copy(); q = {k: v.copy() for k, v in q.items()}; m = lambda v: np.broadcast_to(v.mean(2, keepdims=True), v.shape)
            if nm in IX:
                for v in (t, b): v[..., IX[nm]] = m(v)[..., IX[nm]]
            else:
                for k in dict(fw=['fw'], T2=['Tt', 'Tb'], x=['x'])[nm]: q[k] = m(q[k]).copy()
            if nm == 'fw': q['fw'][:] = .1
            return t, b, q
        S.tissues = fr; out['freeze'][nm] = ev(dict(prior=P))['prior']; S.tissues = tis
    print('freeze', out['freeze'], round(time.time()-t0), 'DONE', flush=True); json.dump(out, open(sys.argv[2], 'w'), indent=1)
if __name__ == '__main__': main()
