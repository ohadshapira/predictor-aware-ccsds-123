"""Static-weight experiments: receiver with the row-major pass only (D0) versus with the diagonal-major pass added (D1), paired.

    python CEAS/tools/analyze_static.py     -> results/analysis/static_diag.csv, static_diag.md, static_compression.csv

The codec has static weights (omega=4, nu_min=6, nu_max=9: every weight increment is zero), so that the diagonal reconstruction of
an error-free stream is identical to the raster one. Also measures the compression cost of static weights on the same crops.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, data, stream  # noqa: E402
from edac_v2.experiment import wilson  # noqa: E402

RES = REPO / 'results'
OUT = RES / 'analysis'
OUT.mkdir(exist_ok=True)


def ci(k, n):
    lo, hi = wilson(k, n)
    return f'{100 * k / n:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]'


def main():
    a = pd.read_csv(RES / 'E_D0_rowonly/trials.csv'); b = pd.read_csv(RES / 'E_D1_diag/trials.csv')
    m = a.merge(b, on=['dataset', 'scenario', 'trial', 'protected_metadata'], suffixes=('_0', '_1'))
    rows = []
    for sc, g in m.groupby('scenario', sort=False):
        n = len(g)
        e0, e1 = int((g.outcome_0 == 'exact').sum()), int((g.outcome_1 == 'exact').sum())
        al = g[g.diag_aligned_1 == 1]
        ap = g[g.diag_applied_1 == 1]
        rows.append({
            'scenario': sc, 'n': n,
            'exact_row_only_%': ci(e0, n), 'exact_with_diagonal_%': ci(e1, n),
            'fixed': int(((g.outcome_0 != 'exact') & (g.outcome_1 == 'exact')).sum()),
            'broken': int(((g.outcome_0 == 'exact') & (g.outcome_1 != 'exact')).sum()),
            'miscorrected_row_only': int((g.outcome_0 == 'miscorrected').sum()),
            'miscorrected_diagonal': int((g.outcome_1 == 'miscorrected').sum()),
            'aligned_%': round(100 * len(al) / n, 1),
            'span_narrowed_% of all': round(100 * len(ap) / n, 1),
            'upper_bound_correct_%': round(100 * ap.diag_loc_ok_1.mean(), 1) if len(ap) else None,
            'lower_bound_correct_%': round(100 * ap.diag_lo_ok_1.mean(), 1) if len(ap) else None,
            'fallback_to_upper_only_%': round(100 * ap.diag_fallback_lower_1.mean(), 1) if len(ap) else None,
            'fallback_to_full_%': round(100 * ap.diag_fallback_1.mean(), 1) if len(ap) else None,
            'mean_suspect_columns': round(ap.diag_S_cols_1.mean(), 1) if len(ap) else None,
            'mean_span_ratio': round((ap.diag_span_narrow_1 / ap.diag_span_full_1).mean(), 3) if len(ap) else None,
            'hyp_row_only': int(g.hypotheses_tested_0.mean()), 'hyp_diagonal': int(g.hypotheses_tested_1.mean()),
            'median_s_row_only': round(g.recover_seconds_0.median(), 3), 'median_s_diagonal': round(g.recover_seconds_1.median(), 3)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'static_diag.csv', index=False)
    (OUT / 'static_diag.md').write_text(df.to_markdown(index=False), encoding='utf-8')
    print(df.to_markdown(index=False))

    # compression cost of static weights on the same crops
    ds = sorted(a.dataset.unique())
    crow = []
    adaptive, static = C.CodecParams(), C.CodecParams(omega=4, vmin=6, vmax=9)
    for d in ds:
        r = []
        for t in range(10):
            rc = np.random.default_rng(np.random.SeedSequence([5, list(dict.fromkeys(a.dataset)).index(d), t, 0]))
            cube, _ = data.random_crop(rc, d, 101, 101, 6)
            r.append((stream.encode(cube, adaptive).nbits, stream.encode(cube, static).nbits))
        r = np.array(r, float)
        crow.append({'dataset': d, 'bits_per_sample_adaptive': round(r[:, 0].sum() / (10 * 6 * 101 * 101), 3),
                     'bits_per_sample_static': round(r[:, 1].sum() / (10 * 6 * 101 * 101), 3),
                     'increase_%': round(100 * (r[:, 1].sum() / r[:, 0].sum() - 1), 2)})
    cdf = pd.DataFrame(crow)
    cdf.to_csv(OUT / 'static_compression.csv', index=False)
    print(cdf.to_markdown(index=False)); print('median increase %', cdf['increase_%'].median())


if __name__ == '__main__':
    main()
