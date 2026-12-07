"""Backtracking (edac_v2/backtrack.py) on the trials of the main experiments in which the receiver gave up ("unrecovered").

Backtracking changes only these trials (an exact, a miscorrected or a clean trial ends without a later failure, so the receiver
never withdraws a correction there), so only they are run again, with the same crop, the same errors and the same receiver
settings; the outcome of all other trials is taken over from the main run. Output: results/E_G_backtrack/trials.csv with one
record per re-run trial and results/analysis/backtrack.csv with the outcomes of all trials of the three runs.

    python CEAS/tools/run_backtrack.py [--workers 2] [--depth 2] [--limit N]
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, experiment as X  # noqa: E402

RES = REPO / 'results'
RUNS = ['E_A_s6', 'E_A2_s6', 'E_Bstream_s6']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='results/E_G_backtrack')
    a = ap.parse_args()
    jobs = []
    for run in RUNS:
        man = json.loads((RES / run / 'manifest.json').read_text())
        ar = man['args']
        df = pd.read_csv(RES / run / 'trials.csv')
        fail = df[df.outcome == 'unrecovered']
        params = C.CodecParams(P=ar['P'], omega=4, vmin=6, vmax=9)
        pdict = {k: getattr(params, k) for k in params.__dataclass_fields__}
        rkw = {'step6': True, 'tau': ar['tau'], 'L2max': ar['L2max'], 'Lsame': ar['Lsame'], 'diag': 'auto', '_protected_only': True,
               '_backtrack': a.depth}
        for _, r in fail.iterrows():
            jobs.append((r.dataset, ar['datasets'].index(r.dataset), int(r.trial), ar['seed'], r.scenario, tuple(ar['crop']),
                         ar['Lmax'], ar['confirm'], pdict, dict(rkw)))
    if a.limit:
        jobs = jobs[:a.limit]
    print(len(jobs), 'trials to re-run', flush=True)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, rr in enumerate(ex.map(X.run_trial, jobs, chunksize=1)):
            rows.extend(rr)
            if (i + 1) % 10 == 0:
                print(f'{i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    new = pd.DataFrame(rows)
    new.to_csv(out / 'trials.csv', index=False)
    print('done', len(new), f'{time.time() - t0:.0f}s')
    if not a.limit:
        old = pd.concat([pd.read_csv(RES / r / 'trials.csv') for r in RUNS], ignore_index=True)
        key = ['dataset', 'scenario', 'trial']
        m = old.merge(new[key + ['outcome', 'hypotheses_tested', 'recover_seconds']], on=key, how='left', suffixes=('', '_bt'))
        m['outcome_bt'] = m.outcome_bt.fillna(m.outcome)
        m[['dataset', 'scenario', 'trial', 'outcome', 'outcome_bt', 'hypotheses_tested', 'hypotheses_tested_bt', 'recover_seconds',
           'recover_seconds_bt']].to_csv(RES / 'analysis/backtrack.csv', index=False)


if __name__ == '__main__':
    main()
