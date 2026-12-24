"""Known building blocks only: re-allocated protocols versus the usual DWI + T2 + MTR set, plus one shared protocol for three targets.
preregistration: results/09_PREREGISTRATION.md ; output: results/09_design.json, results/09_seal_<target>.json, results/09_rep_<target>.json"""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank as B, autoseq as A, seal_test as T, storage as S
TG = ('rectal', 'glioma', 'stromal_bph'); MIN_GAIN, ALPHA, G_DIRECT, NW = .05, .05/6, .015, 400
PAIRS = (('best', 'standard_opt'), ('general', 'standard_opt'), ('best', 'general'), ('standard_opt', 'standard'))
def proto(v, dev): return A.Proto(*(torch.tensor(v[q], dtype=torch.float32, device=dev) for q in ('g', 'TE', 'TM')), [B.PREP.index(p) for p in v['prep']], torch.tensor(v['share'], device=dev)/sum(v['share']))
def design(a, dev, say):
    env, val = S.Env(3072, 4000, 85, dev), S.Env(3072, 4000, 585, dev); say('banks'); out = {}
    for i, d in enumerate(TG): env.add(d, d, 96, 150, 8500+i, 8600+i, .25); val.add(d, d, 96, 150, 8700+i, 8800+i, .25); r = json.load(open(f'results/06_screen_{d}.json'))['protocols']; st = proto(r['standard'], dev); so = A.climb(env, val, d, st, 'worst', free=False, steps=100)[0]; out[d] = dict(standard=st.dump(), standard_opt=so.dump(), best=r['prior'])
    M, G = S.dictionary(dev); ix = [i for i, m in enumerate(M) if m['TM'] == 0]; M, G = [M[i] for i in ix], G[ix]; f = lambda k: torch.tensor([float(m[k]) for m in M], device=dev); TE, TM, prep, b = f('TE'), f('TM'), [B.PREP.index(m['prep']) for m in M], B.bvalue(G); ts = A.shot_time(TE, TM, prep, dev)
    def stats(e):
        C = torch.cat([e.coef(G[i:i+40], prep[i:i+40]) for i in range(0, len(G), 40)], 1); R = []
        for d in TG: L = e.logs(d, C, b, TE, TM); lg = torch.log(L); mu = lg.mean(2); Z = (lg-mu[:, :, None]).flatten(1, 2); R.append((mu[:, 1]-mu[:, 0], torch.einsum('wni,wnj->wij', Z, Z)/(Z.shape[1]-2), (1/L**2).mean((1, 2))*A.SD1**2))
        return R
    SE, SV = stats(env), stats(val)
    def ev(I, st=SE):
        out = []
        for J in I.split(2000):
            k = J.shape[1]; t = 0
            for D, CV, NV in st: dl = D[:, J]; C = CV[:, J[:, :, None], J[:, None, :]]+torch.diag_embed(NV[:, J]*ts[J]*k/A.TBUD)+4.+1e-8*torch.eye(k, device=dev); q = torch.special.ndtr(torch.sqrt((dl*torch.linalg.solve(C, dl)).sum(-1).clamp(min=1e-9)/2)); t = t+torch.sort(q, 0).values[:round(len(D)*.25)].mean(0)/len(st)
            out.append(t)
        return torch.cat(out)
    n = len(M); al = torch.arange(n, device=dev); pr = torch.combinations(al, 2); sols = []
    for s0 in torch.topk(ev(pr), 5).indices.tolist():
        cur = pr[s0]; c = ev(cur[None])[0].item()
        while True:
            nb, nx = c, None
            for o in ([torch.cat([cur.expand(n, -1), al[:, None]], 1)] if len(cur) < 6 else [])+[torch.cat([cur[torch.arange(len(cur), device=dev) != j].expand(n, -1), al[:, None]], 1) for j in range(len(cur))]:
                w = torch.where((torch.sort(o, 1).values.diff(dim=1) != 0).all(1), ev(o), torch.zeros(n, device=dev)); j = w.argmax()
                if w[j] > nb+2e-4: nb, nx = w[j].item(), o[j]
            if nx is None: break
            cur, c = nx, nb
        sols.append(cur)
    g = max(sols, key=lambda c: ev(c[None], SV)[0].item()).tolist(); P = A.from_dict(M, G, g, torch.full((len(g),), 1/len(g), device=dev), dev); say('general', [M[i] for i in g])
    for d in TG: out[d]['general'] = P.dump(); say(d, {k: round(proto(v, dev).score(val, d, 'worst'), 3) for k, v in out[d].items()})
    return out
def sealed(a, dev, say):
    arms = {k: proto(v, dev) for k, v in json.load(open('results/09_design.json'))[a.target].items()}; env = S.Env(3072, 4000, a.seed, dev); r = dict(target=a.target, null={k: float(v.mean()) for k, v in S.evaluate(arms, 'null', env, a.seed+100, 40, 150, 500, dev).items()}); q = S.evaluate(arms, a.target, env, a.seed+200, 32, 40, 500, dev, direct=True); r['direct_check'] = {f'{x}-{y}': [float((q[x+z]-q[y+z]).mean()) for z in ('|direct', '')] for x, y in PAIRS[:2]}; say(r)
    r['gates'] = dict(G0=all(.45 <= v <= .55 for v in r['null'].values()), G1=all(abs(u-v) <= G_DIRECT for u, v in r['direct_check'].values()))
    if not all(r['gates'].values()): r['verdict'] = 'VOID'; return r
    s = S.evaluate(arms, a.target, env, a.seed+1000, NW, 200, 600, dev); rng = np.random.default_rng(1); ii = [rng.integers(0, NW, NW) for _ in range(2000)]; c = S.cv; r['worst'], r['mean'] = {k: c(v) for k, v in s.items()}, {k: float(v.mean()) for k, v in s.items()}
    r['diff'] = {f'{x}-{y}': dict(gain=c(s[x])-c(s[y]), ci=[float(v) for v in np.percentile([c(s[x][i])-c(s[y][i]) for i in ii], [100*ALPHA/2, 100*(1-ALPHA/2)])]) for x, y in PAIRS}; r['pass'] = {k: r['diff'][k]['gain'] >= MIN_GAIN and r['diff'][k]['ci'][0] > 0 for k in ('best-standard_opt', 'general-standard_opt')}; r['verdict'] = 'PASS' if r['pass']['best-standard_opt'] else 'FAIL'; return r
def main():
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=('design', 'sealed'), required=True); p.add_argument('--target'); p.add_argument('--seed', type=int, default=0); p.add_argument('--out', required=True); a = p.parse_args(); assert not os.path.exists(a.out), 'already used'; T.NREP = 4; t0 = time.time(); say = lambda *x: print(round(time.time()-t0), *x, flush=True)
    r = (design if a.mode == 'design' else sealed)(a, 'cuda', say); json.dump(r, open(a.out, 'w'), indent=1); say('DONE', {k: r.get(k) for k in ('verdict', 'pass', 'worst', 'diff')})
if __name__ == '__main__': main()
