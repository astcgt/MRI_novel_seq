"""Export the fitted world model (tissue -> signal of every image) and test it on tissues it never saw.
preregistration: results/10_PREREGISTRATION.md (no new conclusion) ; output: release/world_model.npz, release/validation.json"""
import json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, worlds as Wd, autoseq as A, freeseq as F
MAX_RMS = .012
def main():
    dev, seed, t0 = 'cuda', 1010, time.time(); rng = np.random.default_rng(seed); ct = F.Controls(F.known_controls()+[F.random_control(rng) for _ in range(64)], dev); nkc = len(F.known_controls()); Gk, Ik, name = F.atoms_known(ct); If = torch.arange(nkc, len(ct.c), device=dev).repeat_interleave(12); G, I = torch.cat([Gk, F.random_waves(ct, If, rng)]), torch.cat([Ik, If]); C = []
    for s in (seed, seed+500): e = F.Env(3072, 3000, s, dev, ct); C.append(e.coef(G, I)); del e; torch.cuda.empty_cache()
    C = (C[0]+C[1])/2; X = np.random.default_rng(99).uniform(Wd.LO, Wd.HI, (192, 9)); Q, W = F.make_bank(X, 10000, dev, 98, ct, chunk=64); d = torch.cat([B.signal(Q, W, G[i:i+32], I[i:i+32].tolist(), chunk=16) for i in range(0, len(G), 32)], 1); e = (torch.tensor(A.poly(X), device=dev)@C-d).cpu().numpy(); r = np.sqrt((e**2).mean(0)); v = dict(tissues=192, images=len(G), rms_median=float(np.median(r)), rms_p95=float(np.quantile(r, .95)), rms_max=float(r.max()), bias_max=float(np.abs(e.mean(0)).max()), seconds=time.time()-t0)
    v['verdict'] = 'PASS' if v['rms_median'] <= MAX_RMS else 'VOID'; print(v, flush=True)
    if v['verdict'] == 'VOID': sys.exit(1)
    im = [dict(label=('{} TE{:.0f} TM{:.0f} {} b{}'.format(*name[i]) if i < len(name) else f'free {i-len(name)} TE{c.TE:.0f} TM{sum(c.sto):.0f} b{float(B.bvalue(G[i:i+1])[0]):.0f}'), known=c.known, storage_ms=list(c.sto), rf_prep=list(c.rf), bound_pulse_ms=c.sat, bound_held=c.hold, water_pulse=list(c.water), rf_storage=list(c.srf)) for i, c in ((i, ct.c[int(j)]) for i, j in enumerate(I))]; n = lambda t: t.cpu().numpy().astype(np.float32)
    np.savez_compressed('release/world_model.npz', coef=n(C), g=n(G).astype(np.float16), b=n(B.bvalue(G)), TE=n(ct.TE[I]), TM=n(ct.TM[I]), fac=n(ct.fac[I]), fww=n(ct.fww[I]), shot_ms=n(ct.shot(I)), images=json.dumps(im)); json.dump(v, open('release/validation.json', 'w'), indent=1)
if __name__ == '__main__': main()
