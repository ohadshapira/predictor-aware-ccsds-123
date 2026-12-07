"""Recovery on crops of the full scene width (the rows of the full-width overhead measurement of Section 3.6).

Same receiver, same codec, same error models as the main experiments (protected records, joint search, diagonal pass), but the
crop is 6 bands x 101 rows x (full width of the scene), so that recovery rates and metadata overhead refer to the same row length.

    python CEAS/tools/run_fullwidth.py [--workers 11] [--out results/E_F_fullwidth]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, experiment as X  # noqa: E402

WIDTH = {'indian_pines': 145, 'salinas': 217, 'botswana': 256, 'hyperion_cuprite': 256, 'casi_t0180': 405, 'ksc': 614,
         'yellowstone_sc00': 677}
TRIALS = {'single': 24, 'burst4': 16, 'burst8': 12, 'burst10_paper': 12}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=11)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--out', default='results/E_F_fullwidth')
    a = ap.parse_args()
    params = C.CodecParams(P=3, omega=4, vmin=6, vmax=9)
    pd_ = {k: getattr(params, k) for k in params.__dataclass_fields__}
    rkw = {'step6': True, 'tau': None, 'L2max': 6, 'Lsame': 2, 'diag': 'auto', '_protected_only': True}
    jobs = []
    for di, (ds, w) in enumerate(WIDTH.items()):
        for sc, n in TRIALS.items():
            for t in range(n):
                jobs.append((ds, di, t, a.seed, sc, (6, 101, w), 10, 1, pd_, rkw))
    # longest first: the burst scenarios on the widest scenes dominate the run time
    jobs.sort(key=lambda j: -(list(TRIALS).index(j[4]) * 1000 + j[5][2]))
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(X.run_trial, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            try:
                rows.extend(f.result())
            except Exception as e:                       # a crashed trial is reported, never silently dropped
                print('FAILED trial:', repr(e)[:200], flush=True)
            if (i + 1) % 10 == 0:
                print(f'{i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
                pd.DataFrame(rows).to_csv(out / 'trials_partial.csv', index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'trials.csv', index=False)
    X.summarize(df).to_csv(out / 'summary.csv', index=False)
    print('done', len(df), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
