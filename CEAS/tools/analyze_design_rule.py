"""A one-parameter design rule with a number of hypotheses that is fixed BEFORE the outcome is known.

H_pre is the number of hypotheses that precede the true error in the order of the search (by length L, start position p,
pattern m) when the search window is the failing row, i.e. the number of wrong hypotheses that the receiver must reject before
it reaches the true one:
    H_pre = sum_{L < L*} S * n(L)  +  (p* - p_lo) * n(L*)  +  m*,      n(L) = 2^max(L-2, 0),
with S the number of bits of the row that contains the first flipped bit, p_lo its first bit, L* the length of the true burst
(first to last flipped bit), p* its first bit and m* its interior pattern. H_pre depends only on the error and on the row, not
on the receiver's decisions. If every wrong hypothesis passes the checks independently with probability lambda = 2^-b_eff,
    P(fail) = 1 - exp(-lambda * H_pre).
lambda is fitted by maximum likelihood on a calibration set and then used without change to predict other sets.
Single-cluster scenarios only (one flip or one burst).

    python CEAS/tools/analyze_design_rule.py  ->  results/analysis/design_rule.csv, design_rule.md, design_rule_trials.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, data, stream  # noqa: E402
from edac_v2.experiment import wilson  # noqa: E402

RES = REPO / 'results'
SINGLE = ['single', 'burst4', 'burst8', 'burst10', 'burst10_paper']


def n_pat(L):
    return 1 << max(L - 2, 0)


def h_pre(flips, row_start):
    f = np.sort(np.asarray(flips, dtype=np.int64))
    p, last = int(f[0]), int(f[-1])
    L = last - p + 1
    g = int(np.searchsorted(row_start, p, side='right') - 1)
    lo, S = int(row_start[g]), int(row_start[g + 1] - row_start[g])
    m = 0
    for q in f[1:-1]:
        m |= 1 << (int(q) - p - 1)
    return sum(S * n_pat(l) for l in range(1, L)) + (p - lo) * n_pat(L) + m, L, S


def add_hpre(df):
    params = C.CodecParams(P=3, omega=4, vmin=6, vmax=9)
    out = []
    for ds, g in df.groupby('dataset'):
        scene, _ = data.load_scene(ds)
        for _, r in g.iterrows():
            z0, y0, x0 = int(r.crop_z0), int(r.crop_y0), int(r.crop_x0)
            cube = np.ascontiguousarray(scene[z0:z0 + int(r.nz), y0:y0 + int(r.ny), x0:x0 + int(r.nx)]).astype(np.int64)
            s = stream.encode(cube, params)
            assert s.nbits == int(r.stream_bits), 'crop does not reproduce the stream of the trial'
            flips = [int(x) for x in str(r.stream_flips).split()]
            H, L, S = h_pre(flips, s.row_start)
            out.append({**r.to_dict(), 'H_pre': H, 'L_true': L, 'row_bits': S})
    return pd.DataFrame(out)


def load(run):
    d = pd.read_csv(RES / run / 'trials.csv')
    d = d[(d.protected_metadata == 1) & d.scenario.isin(SINGLE)].drop_duplicates(['dataset', 'scenario', 'trial']).copy()
    d['fail'] = (d.outcome != 'exact').astype(int)
    d['set'] = run
    return d


def fit(d):
    H = d.H_pre.to_numpy(float); y = d.fail.to_numpy(float)

    def nll(loglam):
        p = np.clip(1 - np.exp(-np.exp(loglam) * H), 1e-12, 1 - 1e-12)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-30, -5), method='bounded').x))


def table(d, lam, name):
    rows = []
    for sc, g in d.groupby('scenario'):
        pred = float(np.mean(1 - np.exp(-lam * g.H_pre.to_numpy(float))))
        k = int(g.fail.sum()); lo, hi = wilson(k, len(g))
        rows.append({'set': name, 'scenario': sc, 'trials': len(g), 'median H_pre': int(g.H_pre.median()),
                     'failed observed %': round(100 * k / len(g), 1), 'interval %': f'[{100 * lo:.1f}, {100 * hi:.1f}]',
                     'failed predicted %': round(100 * pred, 1), 'inside interval': bool(lo <= pred <= hi)})
    return rows


def main():
    runs = [('E_A_s6', 'calibration (13 scenes)'), ('E_A2_s6', 'other 6 scenes'), ('E_Bstream_s6', 'bursts, 6 scenes'),
            ('E_F_fullwidth', 'full row width')]
    D = pd.concat([add_hpre(load(r)) for r, _ in runs if (RES / r / 'trials.csv').exists()], ignore_index=True)
    D.to_csv(RES / 'analysis/design_rule_trials.csv', index=False)
    names = dict(runs)
    lam = fit(D[D.set == 'E_A_s6'])
    rows = []
    for r, nm in runs:
        g = D[D.set == r]
        if len(g):
            rows += table(g, lam, nm)
    out = pd.DataFrame(rows)
    out.to_csv(RES / 'analysis/design_rule.csv', index=False)
    txt = f'lambda = {lam:.3e}  (effective check bits b_eff = {-np.log2(lam):.1f})\n\n' + out.to_markdown(index=False)
    (RES / 'analysis/design_rule.md').write_text(txt, encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    main()
