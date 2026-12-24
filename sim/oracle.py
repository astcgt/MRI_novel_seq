"""Exploratory (development worlds only): AUC ceiling if tissue parameters could be read directly. Conditional on the assumed ranges in worlds.py.
output: results/04_oracle.json"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import worlds as W
from math import erf
SETS = {'cell_size': 'R', 'cell_fraction': 'f', 'permeability': 'kap', 'F_in': 'Fi', 'F_out': 'Fe', 'F_total': 'tot', 'size+fraction': 'R f', 'size+fraction+perm': 'R f kap', 'size+fraction+F_total': 'R f tot', 'fraction+F_in+F_out': 'f Fi Fe', 'all': 'R f kap Fi Fe'}
def main():
    res = {}
    for d in ('glioma', 'rectal', 'stromal_bph'):
        X, _ = W.draw(d, 200, 400, np.random.default_rng(4242)); g = {k: X[..., i] for i, k in enumerate(W.KEYS)}; g['tot'] = g['f']*g['Fi']+(1-g['f'])*g['Fe']; res[d] = {}
        for name, s in SETS.items():
            Z = np.stack([np.log(g[k]) for k in s.split()], -1); a = []
            for w in range(len(Z)):
                m = Z[w].mean(1); r = (Z[w]-m[:, None]).reshape(-1, Z.shape[-1]); C = r.T@r/len(r)+1e-9*np.eye(Z.shape[-1]); q = np.linalg.solve(C, m[1]-m[0]); a.append(.5*(1+erf(np.sqrt(max((m[1]-m[0])@q, 0))/2)))
            a = np.sort(a); res[d][name] = [round(float(a[:50].mean()), 3), round(float(a.mean()), 3)]
        print(d, res[d])
    json.dump(res, open('results/04_oracle.json', 'w'), indent=1)
if __name__ == '__main__': main()
