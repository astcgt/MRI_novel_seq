"""Which physical quantity is the fourth independent dimension of MRI in real patients?
preregistration: results/13_PREREGISTRATION.md ; output: results/13_dim4_<set>.json
usage: dim4.py extract G1|G2 --data DIR --out table.csv --procs 4 ; dim4.py analyse G1|G2|P --table FILE --out JSON"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy import ndimage as nd
from scipy.stats import rankdata
SETS = {'G1': dict(dir='ptgbm', seg='BraTS_tumor_seg', lab=(1, 2, 3), adc=1e-3, basic=dict(T2='T2', FLAIR='FLAIR', T1='T1pre', ADC='ADC_vendor', RC='RSI_Cell', RF='RSI_Free', RH='RSI_Hindered'), cand=dict(CBF='ASL_CBF', SWI='SWAN'), ref2=dict(CBV='CBV_LC')),
        'G2': dict(dir='pdgm', seg=None, lab=(1, 2, 4), adc=1e3, basic=dict(T2='T2_bias', FLAIR='FLAIR_bias', T1='T1_bias', ADC='ADC'), cand=dict(CBF='ASL', SWI='SWI_bias', FA='DTI_eddy_FA'), ref2={})}
NOISE = dict(CBF=.15, CBV=.15, SWI=.05, FA=.05, T2=.05, ADC=.05); STAT = ('m', 'sd', 'p10', 'p90'); NB, NCAND = 2000, 3
MIN_U, MIN_LOW, MIN_SHARE_OF_T2, MIN_RESID_R = .30, .15, .5, .30          # what counts as a fourth dimension
G_MIN_PATIENTS, G_MAX_NEGATIVE, G_MIN_CALIBRATION = 80, .15, .15       # gates: otherwise the set is VOID
def scale(root, s):
    """official per-patient factor that turns stored ADC pixels into mm2/s"""
    t = pd.read_csv(os.path.join(root, 'pdgm_adc_scale.csv'), encoding='utf-8-sig').set_index('PDGM_ID').ADC_scale_factor; return float(t.get(s, np.nan))
def one(a):
    import nibabel as nib
    s, k, root = a; c = SETS[k]; d = os.path.join(root, c['dir']); rd = lambda n: np.asarray(nib.load(os.path.join(d, f'{s}_{n}.nii.gz')).dataobj, dtype=np.float32); sg = os.path.join(d, f"{s}_{c['seg']}.nii.gz") if c['seg'] else os.path.join(root, 'pdgm_seg', f'{s}_tumor_segmentation.nii.gz'); every = {**c['basic'], **c['cand'], **c['ref2']}
    miss = [n for n in every.values() if not os.path.exists(os.path.join(d, f'{s}_{n}.nii.gz'))]+([] if os.path.exists(sg) else ['seg'])
    if miss: return dict(id=s, skip='missing '+' '.join(miss))
    try:
        seg = np.asarray(nib.load(sg).dataobj); I = {q: rd(n) for q, n in every.items()}
    except Exception as e: return dict(id=s, skip=f'unreadable {type(e).__name__}')
    I['ADC'] = I['ADC']*c['adc']*(1. if k == 'G1' else scale(root, s)); roi = np.isin(seg, c['lab']); brain = I['T2'] != 0
    if any(v.shape != seg.shape for v in I.values()): return dict(id=s, skip='shape')
    roi &= brain; vol = roi.sum()/1000.
    if vol < 2: return dict(id=s, skip='small lesion')
    far = nd.distance_transform_edt(~(seg[::2, ::2, ::2] > 0)) > 5; far = np.repeat(np.repeat(np.repeat(far, 2, 0), 2, 1), 2, 2)[:seg.shape[0], :seg.shape[1], :seg.shape[2]]; ref = far & brain & (I['ADC'] > .55) & (I['ADC'] < 1.)
    if ref.sum() < 20000: return dict(id=s, skip='no reference tissue')
    r = dict(id=s, vol=np.log(vol)); g = np.indices(seg.shape)//10; odd = (g.sum(0) % 2).astype(bool)
    for q, v in I.items():
        z = 1. if q in ('ADC', 'FA') else float(np.median(v[ref])); w = v[roi]/z; lg = lambda x: float(np.log(max(x, .02))); r[q+'_m'], r[q+'_sd'], r[q+'_p10'], r[q+'_p90'] = lg(w.mean()), float(w.std()/max(w.mean(), .02)), lg(np.percentile(w, 10)), lg(np.percentile(w, 90)); o = odd[roi]; r[q+'_h0'], r[q+'_h1'] = lg(w[~o].mean()) if (~o).any() else np.nan, lg(w[o].mean()) if o.any() else np.nan
    return r
def extract(a):
    from multiprocessing import Pool
    c = SETS[a.set]; n = 'T2' if a.set == 'G1' else 'ADC'; ids = sorted(os.path.basename(f)[:-len(f'_{n}.nii.gz')] for f in glob.glob(os.path.join(a.data, c['dir'], f'*_{n}.nii.gz')))
    with Pool(a.procs) as p: rows = p.map(one, [(s, a.set, a.data) for s in ids], chunksize=2)
    d = pd.DataFrame(rows); d.to_csv(a.out, index=False); print(len(d), d.get('skip', pd.Series(dtype=str)).fillna('ok').str[:40].value_counts().to_dict())
def oof(X, y, seed=0, trees=True):
    """out-of-fold predictions of two learners; the one that explains more is kept, which works against the claim"""
    from sklearn.ensemble import ExtraTreesRegressor as ET
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline as mp
    from sklearn.preprocessing import FunctionTransformer as FT, StandardScaler as SS
    L = dict(ridge=lambda: mp(SS(), FT(lambda z: np.hstack([z, np.clip(z, -4, 4)**2])), SS(), RidgeCV(np.logspace(-1, 4, 16)))); P = {}
    if trees: L['trees'] = lambda: ET(300, min_samples_leaf=3, random_state=0, n_jobs=1)
    for k, m in L.items():
        P[k] = np.zeros((5, len(y)))
        for r in range(5):
            for tr, te in KFold(min(10, len(y)), shuffle=True, random_state=seed+r).split(X): P[k][r, te] = m().fit(X[tr], y[tr]).predict(X[te])
        P[k] = P[k].mean(0)
    r2 = {k: 1-np.mean((y-p)**2)/y.var() for k, p in P.items()}; b = max(r2, key=r2.get); return P[b], b, r2
def share(y, p, nv): return 1-nv/y.var()-max(1-np.mean((y-p)**2)/y.var(), 0)
def boot(f, n, lev, seed=1): g = np.random.default_rng(seed); v = [f(g.integers(0, n, n)) for _ in range(NB)]; return [float(x) for x in np.nanpercentile(v, [50*(1-lev), 50*(1+lev)])]
def auc(s, l): r = rankdata(s); n = l.sum(); m = len(l)-n; return (r[l].sum()-n*(n+1)/2)/(n*m) if n and m else np.nan
def unique(d, q, preds, lev=1-.05/NCAND, trees=True):
    y = d[q+'_m'].to_numpy(); X = d[preds].to_numpy(); p, b, r2 = oof(X, y, trees=trees); h = d[[q+'_h0', q+'_h1']].dropna(); nv = max(NOISE.get(q, .05)**2, float((h.iloc[:, 0]-h.iloc[:, 1]).var()/4)); lo, hi = np.percentile(y, [2.5, 97.5]); k = (y >= lo) & (y <= hi)
    return dict(U=float(share(y, p, nv)), ci=boot(lambda i: share(y[i], p[i], nv), len(y), lev), U_trimmed=float(share(y[k], p[k], nv)), sd=float(y.std()), noise_sd=nv**.5, noise_share=float(nv/y.var()), learner=b, R2=r2, r={c[:-2]: float(np.corrcoef(d[c], y)[0, 1]) for c in d.columns if c.endswith('_m') and c != q+'_m'}, y=y.round(4).tolist(), pred=p.round(4).tolist()), y-p
def analyse(a):
    c = SETS[a.set]; d = pd.read_csv(a.table); n0 = len(d); d = d[d.skip.isna()] if 'skip' in d else d; f = lambda ks: [f'{k}_{s}' for k in ks for s in STAT]; res = dict(set=a.set, scans=n0)
    if a.set == 'G1': d['pt'] = d.id.str.split('_').str[0]; d = d.sort_values('id').drop_duplicates('pt')
    d = d.dropna(subset=[k+'_m' for k in {**c['basic'], **c['cand'], **c['ref2']}]).reset_index(drop=True); res['n'] = len(d); B = f(c['basic'])+['vol']; diff = [k for k in c['basic'] if k in ('ADC', 'RC', 'RF', 'RH')]
    res['calibration_T2'], _ = unique(d, 'T2', f(diff+['T1'])+['vol']); res['calibration_ADC'], _ = unique(d, 'ADC', f(['T2', 'FLAIR', 'T1'])+['vol'])
    if a.set == 'G1': res['negative_ADC_from_RSI'], _ = unique(d, 'ADC', f(['RC', 'RF', 'RH'])+['vol'])
    E = {}
    for q in list(c['cand'])+list(c['ref2']): res[q], E[q] = unique(d, q, B)
    lev = 1-.05/NCAND
    if a.set == 'G1':
        cr = lambda i: np.corrcoef(E['CBF'][i], E['CBV'][i])[0, 1]; res['residual_CBF_CBV'] = dict(r=float(cr(np.arange(len(d)))), ci=boot(cr, len(d), lev)); neg = pd.read_excel(os.path.join(os.path.dirname(a.table), 'ptgbm', 'details_of_negative_cases_TCIA.xlsx')).ID.str.strip(); lab = (~d.id.isin(neg)).to_numpy(); res['label'] = dict(tumour=int(lab.sum()), treatment_only=int((~lab).sum()), note='labels were set by readers who saw the images: exploratory')
    else:
        m = pd.read_csv(os.path.join(os.path.dirname(a.table), 'pdgm_meta.csv')); m['id'] = 'UCSF-PDGM-'+m.ID.str.extract(r'(\d+)')[0].str.zfill(4); m = m[~m.ID.str.contains('FU')].drop_duplicates('id').set_index('id'); idh = d.id.map(m.IDH); assert idh.notna().mean() > .95; lab = (idh != 'wildtype').to_numpy(); res['label'] = dict(idh_mutant=int(lab.sum()), wildtype=int((~lab).sum()), values=idh.value_counts().to_dict())
    res['residual_label_auc'] = {q: dict(auc=float(auc(E[q], lab)), ci=boot(lambda i: auc(E[q][i], lab[i]), len(d), lev), raw_auc=float(auc(d[q+'_m'].to_numpy(), lab))) for q in E}
    neg_ok = res['negative_ADC_from_RSI']['U'] <= G_MAX_NEGATIVE if a.set == 'G1' else True; res['gates'] = dict(n=len(d) >= G_MIN_PATIENTS, negative=neg_ok, calibration=res['calibration_T2']['U'] >= G_MIN_CALIBRATION)
    res['pass'] = dict(independent={q: min(res[q]['U'], res[q]['U_trimmed']) >= MIN_U and res[q]['ci'][0] >= MIN_LOW and res[q]['U'] >= MIN_SHARE_OF_T2*res['calibration_T2']['U'] for q in c['cand']})
    if a.set == 'G1': v = res['residual_CBF_CBV']; res['pass']['real_signal_CBF'] = v['r'] >= MIN_RESID_R and v['ci'][0] > 0
    else: res['pass']['biology'] = {q: v['ci'][0] > .5 or v['ci'][1] < .5 for q, v in res['residual_label_auc'].items()}
    res['verdict'] = 'MEASURED' if all(res['gates'].values()) else 'VOID'; res['ids'] = d.id.tolist(); return res
def prostate(a):
    d = pd.read_parquet(a.table); d = d[d.Contour == 'Prostate']; d['Parameter'] = d.Parameter.map({'ADC': 'ADC', 'Dslow': 'D', 'Dstar': 'Dstar', 'Perfusion Fraction': 'f', 'T2': 'T2'}); d = d[(d.Value > 0) & (d.Fraction <= 30)]; g = d.groupby(['Patient', 'Fraction', 'Parameter'], observed=True).Value; t = pd.concat([np.log(g.median()).rename('m'), (g.quantile(.75)/g.quantile(.25)).pipe(np.log).rename('iqr')], axis=1).unstack('Parameter').dropna(); t.columns = [f'{q}_{s}' for s, q in t.columns]; t = t.reset_index(); res = dict(set='P', patients=int(t.Patient.nunique()), rows=len(t), exploratory=True); mean = t.groupby('Patient', observed=True).mean(numeric_only=True)
    for q in ('f', 'Dstar', 'T2', 'D'):
        w = [(lambda x, y: ((y-np.polyval(np.polyfit(x, y, 1), x))**2).sum()/(len(x)-2))(v.Fraction.to_numpy(float), v[q+'_m'].to_numpy()) for _, v in t.groupby('Patient', observed=True) if len(v) > 4]; nv = float(np.mean(w)); tot = float(mean[q+'_m'].var(ddof=1)); P = [x for x in ('T2_m', 'T2_iqr', 'D_m', 'D_iqr') if not x.startswith(q+'_')]; y = mean[q+'_m'].to_numpy(); p, b, r2 = oof(mean[P].to_numpy(), y, trees=False); s = lambda i: 1-nv/(y[i].var(ddof=1)+nv)-max(1-np.mean((y[i]-p[i])**2)/y[i].var(), 0)*y[i].var(ddof=1)/(y[i].var(ddof=1)+nv); res[q] = dict(U_single_day=float(s(np.arange(len(y)))), ci=boot(s, len(y), .95), day_to_day_sd=nv**.5, between_patient_sd=tot**.5, icc_single_day=tot/(tot+nv), R2=r2, y=y.round(4).tolist())
    return res
def main():
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=('extract', 'analyse')); p.add_argument('set', choices=('G1', 'G2', 'P')); p.add_argument('--data'); p.add_argument('--table'); p.add_argument('--out', required=True); p.add_argument('--procs', type=int, default=4); a = p.parse_args(); assert not os.path.exists(a.out), 'already used'
    if a.mode == 'extract': return extract(a)
    r = prostate(a) if a.set == 'P' else analyse(a); json.dump(r, open(a.out, 'w'), indent=1); print(json.dumps({k: ({x: y for x, y in v.items() if x not in ('y', 'pred')} if isinstance(v, dict) else v) for k, v in r.items() if k != 'ids'}, indent=1))
if __name__ == '__main__': main()
