---
tags:
- mri
- simulation
- diffusion-mri
- magnetization-transfer
- pulse-sequence
---
# MRI world model: tissue in, signal of 1184 images out

A 1 MB table that predicts the MRI signal of 1184 different images for any tissue inside the fitted range. It needs only numpy.
It replaces a Monte Carlo simulation of water diffusing among permeable cells and exchanging with macromolecules.

**Everything here is simulated. Nothing has been tested on a scanner or on patients. Not for clinical use.**

```python
from predict import WorldModel
m = WorldModel()
s = m.signal([8, .4, .03, 1.0, 1.8, .07, .10, 30, 1500], T2=80, free_water=0.05)   # shape (1, 1184)
print(m.images[0]['label'], s[0, 0])
```

## Files
| File | Content |
|---|---|
| `world_model.npz` | cubic polynomial coefficients, all gradient waveforms (2 ms steps, mT/m), timing and radio-frequency schedules |
| `predict.py` | reader, numpy only |
| `validation.json` | error on 192 tissues that were not used for fitting |
| `../ideas/naive_seeds.jsonl` | 192 idea seeds from Olmo-3-7B-Instruct: 96 to disguised puzzles, 96 to the same questions with MRI named |
| `protocols.json` | frozen protocols of steps 9 and 12 |

## Images
- 416 textbook images: spin echo and stimulated echo, long, short, double and oscillating diffusion gradients, b 0-5000 s/mm2, none, partial or held magnetization transfer.
- 768 free images: 64 random schedules (radio-frequency on/off every 25 ms, saturation or water pulses at any time, 0-2 storage periods) times 12 random gradient waveforms. Limits: 80 mT/m, 70 T/m/s, zero net area. Some have extreme b values and almost no signal.

## Accuracy
Error against a direct simulation of 192 unseen tissues, in units of the full signal: median 0.003, worst image 0.009.

## What the experiments found (simulation only)
- Free waveforms and free schedules added no new information about the lesion average in this tissue model. Largest novelty in direct simulation was 0.16 (threshold 1), against 14-28 for a truly new contrast (magnetization transfer).
- Two minutes of scanning gives about 3 independent quantities: mainly T2 with free water, diffusion, and magnetization transfer. Each further one costs about 1.6-1.9 times the scan time.
- Protocols designed for the spread between voxels inside a lesion failed the sealed test (gain at most 0.022 AUC, threshold 0.05).
- Re-allocating known images passed twice for rectal tumour and for cancer mixed with stromal hyperplasia, and failed for glioma. This is `step09` in `protocols.json`.

## Model limits
Two exchanging water compartments (permeable spheres and the space around them), one T1 and one T2 per tissue, a bound pool, and optional free water.
Not included: blood flow, susceptibility, chemical shift, direction dependence, separate T1 or T2 per compartment, image distortion, motion.
Tissue ranges are mostly assumptions. `predict.py` refuses tissues outside the fitted range.

Code, preregistrations and audits: https://github.com/astcgt/MRI_novel_seq
