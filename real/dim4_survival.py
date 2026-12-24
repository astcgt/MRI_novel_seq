"""Does the part of perfusion and diffusion direction that the first three colours cannot explain carry survival information?
preregistration: results/15_PREREGISTRATION.md ; output: results/15_survival_<cohort>.json
cohorts: P = UCSF-PDGM wild-type glioblastoma (blood flow without contrast agent), U = UPENN-GBM (blood volume with contrast agent), Udev = development third of U
usage: dim4_survival.py extract U --data DIR --out table_U.csv ; dim4_survival.py analyse P|U|Udev --data DIR --out JSON [--shuffle]"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dim4_confirm as C
NCAND, NBOOT = 3, 1000; LEV = 1-.05/NCAND
MIN_U, MIN_LOW, MIN_SHARE_OF_T2, MIN_HR = .30, .15, .5, 1.                              # what counts, higher residual = worse survival
G_MIN_PATIENTS, G_MIN_DEATHS, G_MAX_NEGATIVE, G_MIN_CALIBRATION, G_MIN_COVER = 200, 150, .15, .15, .8   # gates
MAPS = dict(T2='T2', FLAIR='FLAIR', T1='T1', MD='DTI_TR', FA='DTI_FA', AD='DTI_AD', RD='DTI_RD', CBV='DSC_ap-rCBV', PH='DSC_PH'); C.NOISE.update(PH=.15, AD=.05, RD=.05)
SHAPE = ['vol', 'necrosis', 'enhancing']; f = lambda ks: [f'{k}_{s}' for k in ks for s in C.STAT]


def one(a):
    import nibabel as nib
    s, root = a; rd = lambda n: np.asarray(nib.load(os.path.join(root, 'upenn', f'{s}_{n}.nii.gz')).dataobj, dtype=np.float32)
    seg = rd('automated_approx_segm'); I = {q: rd(n) for q, n in MAPS.items()}; brain = I['T2'] > 0; I['MD'] /= 3
    for q in ('MD', 'AD', 'RD'): I[q] = I[q]*1e3
    seen = I['PH'] > 0; roi = np.isin(seg, (1, 2, 4)) & brain & (I['MD'] > 0); vol = roi.sum()/1000.
    if vol < 2: return dict(id=s, skip='small lesion')
    cover = float(seen[roi].mean())
    if cover < G_MIN_COVER: return dict(id=s, skip='perfusion does not cover the lesion')
    far = nd.distance_transform_edt(~(seg[::2, ::2, ::2] > 0)) > 5; far = np.repeat(np.repeat(np.repeat(far, 2, 0), 2, 1), 2, 2)[:seg.shape[0], :seg.shape[1], :seg.shape[2]]; ref = far & brain & (I['MD'] > .55) & (I['MD'] < 1.)
    if (ref & seen).sum() < 20000: return dict(id=s, skip='no reference tissue')
    lg = lambda x: float(np.log(max(x, .02))); r = dict(id=s, cover=cover, vol=np.log(vol), necrosis=float((seg[roi] == 1).mean()), enhancing=float((seg[roi] == 4).mean()), MD_normal=float(np.median(I['MD'][ref]))); odd = (sum(np.indices(seg.shape)//10) % 2).astype(bool)
    lo, hi = (lambda o: (o.min(0), o.max(0)))(np.argwhere(brain)); cen = (np.argwhere(roi).mean(0)-lo)/(hi-lo); r.update(x_mid=abs(cen[0]-.5), y=cen[1], z=cen[2]); m = nd.shift(roi[::-1].astype(np.float32), (lo[0]+hi[0]-(roi.shape[0]-1), 0, 0), order=0) > .5; m &= brain & ~(seg > 0)
    for q, v in I.items():
        per = q in ('CBV', 'PH'); k = roi & seen if per else roi; n = ref & seen if per else ref; z = 1. if q in ('MD', 'AD', 'RD', 'FA') else float(np.median(v[n]))
        if z <= 0: return dict(id=s, skip=f'reference {q} is zero')
        w = v[k]/z; o = odd[k]; r[q+'_m'], r[q+'_sd'], r[q+'_p10'], r[q+'_p90'] = lg(w.mean()), float(w.std()/max(w.mean(), .02)), lg(np.percentile(w, 10)), lg(np.percentile(w, 90)); r[q+'_h0'], r[q+'_h1'] = lg(w[~o].mean()) if (~o).any() else np.nan, lg(w[o].mean()) if o.any() else np.nan
        if q in ('T2', 'FA', 'CBV'): mm = m & seen if per else m; r[q+'_mirror'] = lg(v[mm].mean()/z) if mm.sum() > 1000 else np.nan
    return r


def extract(a):
    from multiprocessing import Pool
    ids = sorted(os.path.basename(x)[:-len('_automated_approx_segm.nii.gz')] for x in glob.glob(os.path.join(a.data, 'upenn', '*_11_automated_approx_segm.nii.gz'))); assert len(ids) == 467, len(ids)
    with Pool(a.procs) as p: d = pd.DataFrame(p.map(one, [(s, a.data) for s in ids], chunksize=2))
    d.to_csv(a.out, index=False); print(len(d), d.skip.fillna('ok').value_counts().to_dict())


def load(a):
    """table with features, place, scanner settings, survival; names of the perfusion candidate and of the place and scanner columns"""
    if a.set == 'P':
        d = pd.concat([pd.read_csv(os.path.join(a.data, t)) for t in ('table_A3.csv', 'table_B.csv')]); m = pd.read_csv(os.path.join(a.data, 'pdgm_meta.csv')); m = m[~m.ID.str.contains('FU')].copy(); m['id'] = 'UCSF-PDGM-'+m.ID.str.extract(r'(\d+)')[0].str.zfill(4)
        d = d.merge(m.drop_duplicates('id'), on='id'); d = d[d.IDH == 'wildtype']; d['age'], d['male'], d['time'], d['dead'] = d['Age at MRI'].astype(float), (d.Sex == 'M')*1., pd.to_numeric(d.OS, errors='coerce'), pd.to_numeric(d['1-dead 0-alive'], errors='coerce'); d['gtr'], d['biopsy'] = (d.EOR == 'GTR')*1., (d.EOR == 'biopsy')*1.; return d, 'CBF', [], ['gtr', 'biopsy']
    d = pd.read_csv(os.path.join(a.data, 'table_U.csv')); d = d[(np.arange(len(d)) % 3 == 0) == (a.set == 'Udev')]; m = pd.read_csv(os.path.join(a.data, 'UPENN-GBM_clinical_info_v2.1.csv')); q = pd.read_csv(os.path.join(a.data, 'UPENN-GBM_acquisition.csv')); d = d.merge(m, left_on='id', right_on='ID').merge(q, on='ID')
    d = d[(d['Magnetic Field Strength'] > 2.5) & (d.IDH1 != 'Mutated')]; d['age'], d['male'] = d.Age_at_scan_years.astype(float), (d.Gender == 'M')*1.; d['dead'] = d.Survival_Status.map(lambda s: 1. if s == 'Deceased' else 0. if s in ('Alive', 'Lost to Follow-up') else np.nan); t = pd.to_numeric(d.Survival_from_surgery_days_UPDATED, errors='coerce'); d['time'] = np.where(d.dead == 1, t, t.fillna(pd.to_numeric(d.Survival_Censor, errors='coerce'))); d['gtr'], d['unknown_extent'] = (d.GTR_over90percent == 'Y')*1., (d.GTR_over90percent == 'Not Available')*1.
    s = dict(space_t2=(d['T2 Echo Time'] > 200)*1., trio=(d.Model == 'TrioTim')*1., dti_te=d['DTI Echo Time'], dti_tr=d['DTI Repetition Time'], flair_te=d['FLAIR Echo Time'], t1_te=d['T1 Echo Time'], dsc_te=d['DSC Echo Time'])
    for k, v in s.items(): d[k] = pd.to_numeric(v, errors='coerce'); d[k] = d[k].fillna(d[k].median())
    return d, 'CBV', [k for k in s if d[k].nunique() > 1], ['gtr', 'unknown_extent']


def cox(X, t, e, steps=30):
    """partial likelihood with Breslow ties, Newton; returns coefficients and their standard errors"""
    o = np.argsort(-t, kind='stable'); X, t, e = X[o], t[o], e[o]; last = np.searchsorted(-t, -t, side='right')-1; b = np.zeros(X.shape[1])
    for _ in range(steps):
        w = np.exp(np.clip(X@b, -30, 30)); S0 = np.cumsum(w)[last]; S1 = np.cumsum(w[:, None]*X, 0)[last]; S2 = np.cumsum(w[:, None, None]*X[:, :, None]*X[:, None, :], 0)[last]; m = S1/S0[:, None]
        g = (e[:, None]*(X-m)).sum(0); H = (e[:, None, None]*(S2/S0[:, None, None]-m[:, :, None]*m[:, None, :])).sum(0)+1e-6*np.eye(len(b)); d = np.linalg.solve(H, g); b = b+np.clip(d, -1, 1)
        if np.abs(d).max() < 1e-7: break
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def hazard(e, Z, t, dead, seed=1):
    """hazard ratio per SD of e next to the clinical and imaging covariates Z"""
    z = lambda v: (v-v.mean(0))/np.where(v.std(0) > 0, v.std(0), 1.); X = np.column_stack([z(e), z(Z)]); X = X[:, X.std(0) > 0]; b, se = cox(X, t, dead); g = np.random.default_rng(seed); B = []
    for _ in range(NBOOT): i = g.integers(0, len(t), len(t)); B.append(cox(X[i], t[i], dead[i], 12)[0][0])
    return dict(HR=float(np.exp(b[0])), ci=[float(np.exp(v)) for v in np.percentile(B, [50*(1-LEV), 50*(1+LEV)])], wald_z=float(b[0]/se[0]))


def job(j):
    kind, *a = j; return C.unique(*a, LEV) if kind == 'U' else hazard(*a)


def analyse(a):
    from multiprocessing import Pool
    d, per, scan, ext = load(a); n0 = len(d); d = d[d.skip.isna()] if 'skip' in d else d; base = ['T2', 'FLAIR', 'T1', 'MD']; place = ['x_mid', 'y', 'z', per+'_mirror', 'FA_mirror', 'T2_mirror', 'age', 'male']+scan; clin = ['age', 'male']+ext+scan
    d = d.dropna(subset=f(base+[per, 'FA'])+place+['time', 'dead']); d = d[d.time > 0].reset_index(drop=True); t, dead = d.time.to_numpy(float), d.dead.to_numpy(float)
    if a.shuffle: i = np.random.default_rng(9).permutation(len(d)); t, dead = t[i], dead[i]
    B = f(base)+SHAPE; P = {}; sets = {per: B, 'FA': B, per+'_given_FA': B+f(['FA']), 'FA_given_'+per: B+f([per]), per+'_given_place': B+place, 'FA_given_place': B+place, 'T2': f(['MD', 'T1'])+SHAPE, 'T2_given_place': f(['MD', 'T1'])+SHAPE+place, 'MD_given_place': f(['T2', 'FLAIR', 'T1'])+SHAPE+place}
    J = {k: ('U', d, k.split('_')[0], v) for k, v in sets.items()}
    if per == 'CBV': J['negative_MD_from_AD_RD'] = ('U', d, 'MD', f(['AD', 'RD'])+SHAPE)
    with Pool(a.procs) as p: R = dict(zip(J, p.map(job, J.values(), chunksize=1)))
    res = dict(cohort=a.set, shuffled=bool(a.shuffle), rows=n0, n=len(d), deaths=int(dead.sum()), scanner_columns=scan, U={k: v[0] for k, v in R.items()}); mean = lambda ks: [k+'_m' for k in ks]
    H = {'age': (d.age.to_numpy(float), d[[c for c in clin if c != 'age']+mean(base)+SHAPE]), 'T2': (R['T2_given_place'][1], d[clin+mean(['T1', 'MD'])+SHAPE]), 'MD': (R['MD_given_place'][1], d[clin+mean(['T2', 'FLAIR', 'T1'])+SHAPE]), per: (R[per+'_given_place'][1], d[clin+mean(base)+SHAPE]), 'FA': (R['FA_given_place'][1], d[clin+mean(base)+SHAPE])}
    with Pool(a.procs) as p: res['hazard'] = dict(zip(H, p.map(job, [('H', e, Z.to_numpy(float), t, dead) for e, Z in H.values()], chunksize=1)))
    u, h = res['U'], res['hazard']; off = lambda q: h[q]['ci'][0] > 1 or h[q]['ci'][1] < 1; neg = u['negative_MD_from_AD_RD']['U'] if per == 'CBV' else None
    res['gates'] = dict(patients=len(d) >= G_MIN_PATIENTS, deaths=dead.sum() >= G_MIN_DEATHS, negative=True if neg is None else neg <= G_MAX_NEGATIVE, calibration=u['T2']['U'] >= G_MIN_CALIBRATION); res['endpoint_works'] = dict(age=h['age']['ci'][0] > 1, accepted_colour=bool(off('T2') or off('MD')))
    ind = lambda q, o: bool(min(u[q]['U'], u[q]['U_trimmed'], u[f'{q}_given_{o}']['U'], u[q+'_given_place']['U']) >= MIN_U and min(u[q]['ci'][0], u[q+'_given_place']['ci'][0]) >= MIN_LOW and u[q]['U'] >= MIN_SHARE_OF_T2*u['T2']['U'])
    res['pass'] = {q: dict(independent=ind(q, o), survival=h[q]['ci'][0] > MIN_HR) for q, o in ((per, 'FA'), ('FA', per))}
    res['verdict'] = 'VOID' if not all(res['gates'].values()) else {q: 'FAIL' if not v['independent'] else 'PASS' if v['survival'] and all(res['endpoint_works'].values()) else 'UNTESTABLE' if not all(res['endpoint_works'].values()) else 'INDEPENDENT_ONLY' for q, v in res['pass'].items()}; return res   # survival times stay out of the output: they are in the public clinical tables


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=('extract', 'analyse')); p.add_argument('set', choices=('P', 'U', 'Udev')); p.add_argument('--data', required=True); p.add_argument('--out', required=True); p.add_argument('--procs', type=int, default=8); p.add_argument('--shuffle', action='store_true'); a = p.parse_args(); assert not os.path.exists(a.out), 'already used'
    if a.mode == 'extract': return extract(a)
    r = analyse(a); num = lambda o: o.item(); s = json.dumps(r, indent=1, default=num); open(a.out, 'w').write(s); print(json.dumps({k: v for k, v in r.items() if k not in ('U', 'time', 'dead')}, indent=1, default=num)); print({k: (round(v['U'], 3), [round(x, 3) for x in v['ci']], round(v['U_trimmed'], 3)) for k, v in r['U'].items()})
if __name__ == '__main__': main()
