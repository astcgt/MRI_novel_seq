"""Signal of 1184 MRI images (416 textbook building blocks, 768 free waveforms/schedules) for any tissue, numpy only.
python predict.py            prints an example
Tissue: R cell radius um, f cell volume fraction, kap membrane permeability um/ms, Di De diffusivity um2/ms, Fi Fe bound-pool fraction
inside/outside, kba bound-to-free exchange 1/s, T1 ms. Valid only inside the LO-HI box."""
import json, os
import numpy as np
KEYS = ('R', 'f', 'kap', 'Di', 'De', 'Fi', 'Fe', 'kba', 'T1')
LO = np.array([4.5, .10, .002, .75, 1.15, .02, .02, 18, 1150]); HI = np.array([15., .55, .14, 1.25, 2.6, .20, .36, 42, 1850])


def features(X):
    """all monomials up to degree 3 of the scaled tissue parameters"""
    X = np.atleast_2d(np.asarray(X, float))
    if (X < LO-1e-9).any() or (X > HI+1e-9).any(): raise ValueError('tissue outside the fitted range')
    Z = 2*(X-LO)/(HI-LO)-1; Z[:, 2] = 2*np.sqrt((Z[:, 2]+1)/2)-1; d = 9; c = [Z[:, i] for i in range(d)]
    F = [np.ones(len(Z))]+c+[c[i]*c[j] for i in range(d) for j in range(i, d)]+[c[i]*c[j]*c[k] for i in range(d) for j in range(i, d) for k in range(j, d)]
    return np.stack(F, 1)


class WorldModel:
    def __init__(s, path=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'world_model.npz')):
        z = np.load(path); s.coef, s.g, s.b, s.TE, s.TM, s.fac, s.fww, s.shot_ms = (z[k] for k in ('coef', 'g', 'b', 'TE', 'TM', 'fac', 'fww', 'shot_ms')); s.images = json.loads(str(z['images']))
    def signal(s, tissue, T2=80., free_water=0.):
        """relative signal (tissues, images); T2 in ms, free_water = fraction with D 3 um2/ms, T2 1 s, T1 4 s"""
        S = np.clip(features(tissue)@s.coef, 1e-3, None)*np.exp(-s.TE/T2); return s.fac*((1-free_water)*S+free_water*s.fww*np.exp(-3e-3*s.b-s.TE/1000-s.TM/4000))


if __name__ == '__main__':
    m = WorldModel(); a = m.signal([8, .4, .03, 1., 1.8, .07, .10, 30, 1500]); b = m.signal([8, .3, .03, 1., 1.8, .07, .14, 30, 1500]); r = (b-a)[0]*30   # change in units of one-shot voxel noise (SNR 30)
    for i in np.argsort(-abs(r))[:5]: print(m.images[i]['label'], '| signal', round(float(a[0, i]), 3), '| change', round(float(r[i]), 2), 'noise units')
