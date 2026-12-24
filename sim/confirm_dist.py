"""Re-run the frozen step 9 sealed evaluation with its own seed, only to store per-world gains (no new test).
preregistration: results/09_PREREGISTRATION.md ; output: results/09_dist_<target>.json"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seal_test as T, storage as S, confirm as C
def main():
    d, seed = sys.argv[1], int(sys.argv[2]); T.NREP = 4; dev = 'cuda'; arms = {k: C.proto(v, dev) for k, v in json.load(open('results/09_design.json'))[d].items()}; env = S.Env(3072, 4000, seed, dev); s = S.evaluate(arms, d, env, seed+1000, C.NW, 200, 600, dev); old = json.load(open(f'results/09_seal_{d}.json'))['worst']
    r = dict(max_change_vs_sealed=max(abs(S.cv(v)-old[k]) for k, v in s.items()))
    for k in ('best', 'general'): g = s[k]-s['standard_opt']; r[k] = dict(n=len(g), mean=float(g.mean()), sd=float(g.std(ddof=1)), frac_positive=float((g > 0).mean()), quantiles=[float(v) for v in np.percentile(g, [0, 5, 25, 50, 75, 95, 100])], gain=g.round(4).tolist())
    json.dump(r, open(f'results/09_dist_{d}.json', 'w'), indent=1); print({k: ({a: b for a, b in v.items() if a != 'gain'} if isinstance(v, dict) else v) for k, v in r.items()}, 'DONE')
if __name__ == '__main__': main()
