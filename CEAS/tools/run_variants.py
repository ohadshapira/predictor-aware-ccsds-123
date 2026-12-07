"""Paired variants of the main experiments (same crops, same errors as E_A_s6 / E_Bstream_s6, protected records, joint search).

  confirm2   two confirmation rows instead of one (no extra metadata)         -> results/E_I_confirm2
  stride     a record only for every 2nd, 4th or 8th row (less metadata)     -> results/E_J_stride<k>

    python CEAS/tools/run_variants.py confirm2 [--workers 6]
    python CEAS/tools/run_variants.py stride   [--workers 6]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, experiment as X  # noqa: E402

DATASETS = ['indian_pines', 'salinas', 'ksc', 'pavia', 'cuprite', 'botswana']      # the first six scenes of the main runs (same ds_idx)
PARAMS = C.CodecParams(P=3, omega=4, vmin=6, vmax=9)
PD = {k: getattr(PARAMS, k) for k in PARAMS.__dataclass_fields__}
BASE = {'step6': True, 'tau': None, 'L2max': 6, 'Lsame': 2, 'diag': 'auto', '_protected_only': True}


def run(jobs, out, workers):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, rr in enumerate(ex.map(X.run_trial, jobs, chunksize=1)):
            rows.extend(rr)
            if (i + 1) % 50 == 0:
                print(f'{out.name}: {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    pd.DataFrame(rows).to_csv(out / 'trials.csv', index=False)
    print(out.name, 'done', len(rows), f'{time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=['confirm2', 'stride'])
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    if a.which == 'confirm2':
        jobs = [(ds, di, t, 1, sc, (6, 101, 101), 10, 2, PD, dict(BASE))
                for sc in ('burst10', 'burst10_paper', 'burst8') for di, ds in enumerate(DATASETS) for t in range(100)]
        jobs.sort(key=lambda j: j[4] != 'burst10')
        run(jobs, REPO / 'results/E_I_confirm2', a.workers)
    else:
        for k, plan in ((2, {'single': 50, 'burst4': 50, 'burst8': 20}), (4, {'single': 50, 'burst4': 50, 'burst8': 20}),
                        (8, {'single': 50, 'burst4': 50})):
            jobs = [(ds, di, t, 1, sc, (6, 101, 101), 10, 1, PD, dict(BASE, _stride=k))
                    for sc, n in plan.items() for di, ds in enumerate(DATASETS) for t in range(n)]
            jobs.sort(key=lambda j: j[4] != 'burst8')
            run(jobs, REPO / f'results/E_J_stride{k}', a.workers)


if __name__ == '__main__':
    main()
