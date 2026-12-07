"""Evaluation of the FINAL receiver with the second pass (edac_v2/backtrack.recover_two_pass) on NEW seeds, under a frozen protocol.

Receiver: 24+8 record, K = 2 confirmation rows, backtracking (budget 2*10^7 * 101 / width hypotheses), joint search with protected
records only, and, with protected records only, a second pass with a fallback to K = 1 if the first pass gives up.

  dev       OLD seeds only (31, 41): check of the second pass before the protocol is frozen; never reported as a final result
  freeze    writes results/E_N_protocol.json: settings, seeds, trial counts, rules and SHA-256 of the code. Refuses to overwrite.
  crop      seed 51: same scenes, scenarios and trial counts as the previous final run (13,400 result rows)
  full      seed 61: the same 12 scenes at full width; 50 trials per scene for each single-event scenario and 25 for each
            scenario with several errors, protected records (4,500 trials)
  ablation  seeds 51 and 61: one component of the receiver removed at a time, on the crops and errors of the final run

crop, full and ablation refuse to run if there is no frozen protocol or if the code or the job list differs from it. Results are
saved incrementally; a stopped run continues with the missing trials. A trial that crashes is repeated (same job), never dropped:
the run is complete only if every job has a result. Nothing is excluded after the results are known.

    python CEAS/tools/run_final2.py dev | freeze | crop | full | ablation   [--workers 9]
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'CEAS' / 'tools'))
from edac_v2 import codec as C, experiment as X  # noqa: E402
from run_final import ALL19, BENCH, FULL, RECORDS  # noqa: E402

RES = REPO / 'results'
PROTOCOL = RES / 'E_N_protocol.json'
SEED_CROP, SEED_FULL = 51, 61
USED_SEEDS = [1, 2, 3, 5, 7, 11, 21, 31, 41, 77]
PARAMS = C.CodecParams(P=3, omega=4, vmin=6, vmax=9, **RECORDS['24_8'])
PD = {k: getattr(PARAMS, k) for k in PARAMS.__dataclass_fields__}
CONFIRM = 2
BASE = {'step6': 'protected_only', 'tau': None, 'L2max': 6, 'Lsame': 2, 'diag': 'auto', '_backtrack': 2, '_bt_budget': 20_000_000,
        '_two_pass': True}
SINGLE_EVENT = ('single', 'burst4', 'burst8', 'burst10', 'burst10_paper')
SEVERAL = ('k2', 'k3', 'k5', 'mburst2_L8', 'mburst3_L8')
META = ('meta1', 'meta2', 'single+meta1', 'single+meta2')
CODE = ['edac_v2/codec.py', 'edac_v2/recover.py', 'edac_v2/backtrack.py', 'edac_v2/experiment.py', 'edac_v2/metadata.py',
        'edac_v2/stream.py', 'edac_v2/errors.py', 'edac_v2/data.py', 'edac_v2/metrics.py', 'CEAS/tools/run_final.py',
        'CEAS/tools/run_final2.py']
# one component removed at a time; "no second pass" needs no run (a trial with second_pass = 1 would have been unrecovered)
VARIANTS = {'no_diag': ({'diag': False}, CONFIRM), 'no_backtrack': ({'_backtrack': 0}, CONFIRM),
            'one_confirm': ({'_two_pass': False}, 1), 'no_joint': ({'step6': False}, CONFIRM)}


def job(ds, di, t, seed, sc, width, confirm=CONFIRM, both=False, **change):
    kw = dict(BASE, _bt_budget=int(BASE['_bt_budget'] * 101 / width), **{k: v for k, v in change.items() if k not in BASE})
    kw.update({k: v for k, v in change.items() if k in BASE})
    if not both:
        kw['_protected_only'] = True
    return (ds, di, t, seed, sc, (6, 101, width), 10, confirm, PD, kw)


def jobs_crop(seed=SEED_CROP):
    J = [job(ds, di, t, seed, sc, 101) for di, ds in enumerate(ALL19) for sc in ('single', 'burst10_paper') for t in range(100)]
    for ds in BENCH:
        di = ALL19.index(ds)
        J += [job(ds, di, t, seed, sc, 101) for sc in ('burst4', 'burst8', 'burst10') + SEVERAL for t in range(100)]
        J += [job(ds, di, t, seed, sc, 101, both=True) for sc in META for t in range(100)]
    return J


def jobs_full(seed=SEED_FULL):
    J = []
    for di, (ds, w) in enumerate(FULL.items()):
        J += [job(ds, di, t, seed, sc, w) for sc in SINGLE_EVENT for t in range(50)]
        J += [job(ds, di, t, seed, sc, w) for sc in SEVERAL for t in range(25)]
    return J


def jobs_ablation():
    out = {}
    for name, (change, confirm) in VARIANTS.items():
        out[f'ablation_crop_{name}'] = [job(ds, ALL19.index(ds), t, SEED_CROP, sc, 101, confirm, **change)
                                        for ds in BENCH for sc in ('burst10', 'k5', 'mburst2_L8', 'mburst3_L8') for t in range(100)]
        if name != 'no_joint':                                  # bursts of one cluster do not use the joint search
            out[f'ablation_full_{name}'] = [job(ds, di, t, SEED_FULL, 'burst10', w, confirm, **change)
                                            for di, (ds, w) in enumerate(FULL.items()) for t in range(25)]
    return out


def jobs_dev():
    """Old seeds: all crop trials with several errors (seed 31) and a small pilot with several errors at full width (seed 41)."""
    crop = [job(ds, ALL19.index(ds), t, 31, sc, 101) for ds in BENCH for sc in SEVERAL for t in range(100)]
    full = [job(ds, di, t, 41, sc, w) for di, (ds, w) in enumerate(FULL.items()) for sc in SEVERAL for t in range(2)]
    return {'dev_crop': crop, 'dev_full': full}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def job_digest(jobs):
    return hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()


def snapshot():
    parts = {'crop': jobs_crop(), 'full': jobs_full(), **jobs_ablation()}
    return {'code_sha256': {f: sha(REPO / f) for f in CODE},
            'jobs': {k: {'n': len(v), 'sha256': job_digest(v)} for k, v in parts.items()}}


def freeze():
    if PROTOCOL.exists():
        sys.exit(f'{PROTOCOL} exists already; a frozen protocol is not overwritten')
    if any(RES.glob('E_N_crop*')) or any(RES.glob('E_N_full*')):
        sys.exit('results of the final run exist already')
    assert not {SEED_CROP, SEED_FULL} & set(USED_SEEDS)
    doc = {'frozen_at': datetime.now().isoformat(timespec='seconds'), 'seeds': {'crop': SEED_CROP, 'full': SEED_FULL},
           'seeds_used_before': USED_SEEDS, 'receiver': BASE, 'confirm': CONFIRM, 'codec': PD, 'scenes_full': FULL,
           'variants': {k: {'change': c, 'confirm': n} for k, (c, n) in VARIANTS.items()},
           'rules': ['every job is run once; a crashed job is repeated with the same seed and reported',
                     'no change of the code, the settings or the job list after this file is written',
                     'no trial, scene or scenario is excluded; all scenarios are reported, also if they are worse than before',
                     'exact, silent (miscorrected) and detected (unrecovered) outcomes are reported separately with Wilson intervals',
                     'the 12 full-width scenes are those of the previous run (not chosen independently of its results)',
                     'the record (24+8) was chosen on old seeds; its choice is not revised on the new seeds'],
           **snapshot()}
    PROTOCOL.write_text(json.dumps(doc, indent=1), encoding='utf-8')
    print('frozen:', PROTOCOL, {k: v['n'] for k, v in doc['jobs'].items()})


def check_protocol(names):
    if not PROTOCOL.exists():
        sys.exit('no frozen protocol: run "freeze" first')
    doc, now = json.loads(PROTOCOL.read_text(encoding='utf-8')), snapshot()
    changed = [f for f in CODE if doc['code_sha256'].get(f) != now['code_sha256'][f]]
    if changed:
        sys.exit(f'the code differs from the frozen protocol: {changed}')
    for n in names:
        if doc['jobs'][n] != now['jobs'][n]:
            sys.exit(f'the job list of {n} differs from the frozen protocol')


KEY = ['dataset', 'scenario', 'trial']


def run(parts, workers):
    cost = {'single': 0, 'k2': 1, 'k3': 1, 'k5': 2, 'burst4': 2, 'meta1': 2, 'meta2': 2, 'single+meta1': 2, 'single+meta2': 2,
            'burst8': 4, 'mburst2_L8': 5, 'burst10_paper': 6, 'mburst3_L8': 7, 'burst10': 8}
    rows, todo = {}, []
    for name, J in parts.items():
        o = RES / f'E_N_{name}'
        o.mkdir(parents=True, exist_ok=True)
        f = o / 'trials_partial.csv'
        rows[name] = pd.read_csv(f).to_dict('records') if f.exists() else []
        done = {(r['dataset'], r['scenario'], int(r['trial'])) for r in rows[name]}
        todo += [(name, j) for j in J if (j[0], j[4], j[2]) not in done]
    todo.sort(key=lambda nj: -(cost[nj[1][4]] * 1000 + nj[1][5][2]))             # heavy jobs first
    t0, crashed = time.time(), []

    def save(names):
        for n in names:
            tmp = RES / f'E_N_{n}' / 'trials_partial.tmp'
            pd.DataFrame(rows[n]).to_csv(tmp, index=False)
            tmp.replace(RES / f'E_N_{n}' / 'trials_partial.csv')

    for attempt, w in enumerate((workers, 3, 1)):
        if not todo:
            break
        print(f'attempt {attempt + 1}: {len(todo)} jobs, {w} workers', flush=True)
        failed = []
        with ProcessPoolExecutor(max_workers=w) as ex:
            futs = {ex.submit(X.run_trial, j): (n, j) for n, j in todo}
            for i, fu in enumerate(as_completed(futs)):
                n, j = futs[fu]
                try:
                    rows[n].extend(fu.result())
                except Exception as e:                                                # noqa: BLE001  (e.g. MemoryError)
                    failed.append((n, j))
                    crashed.append((n, j[0], j[4], j[2], repr(e)[:150]))
                    print('CRASHED, will be repeated:', crashed[-1], flush=True)
                if (i + 1) % 50 == 0:
                    save(parts)
                    print(f'{i + 1}/{len(todo)} ({time.time() - t0:.0f}s)', flush=True)
        save(parts)
        todo = failed
    for n, J in parts.items():
        D = pd.DataFrame(rows[n])
        have = D[KEY].drop_duplicates()
        assert not D.duplicated(KEY + ['protected_metadata']).any()
        print(f'{n}: {len(have)} of {len(J)} trials, {len(D)} rows', flush=True)
        if len(have) == len(J):
            D.to_csv(RES / f'E_N_{n}' / 'trials.csv', index=False)
            X.summarize(D).to_csv(RES / f'E_N_{n}' / 'summary.csv', index=False)
        else:
            print(f'INCOMPLETE: {n}; trials.csv is not written', flush=True)
    print('crashed and repeated:', len(crashed), f'; finished in {time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['dev', 'freeze', 'crop', 'full', 'ablation'])
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    if a.part == 'freeze':
        return freeze()
    if a.part == 'dev':
        return run(jobs_dev(), a.workers)
    parts = {'crop': {'crop': jobs_crop()}, 'full': {'full': jobs_full()}, 'ablation': None}[a.part] or jobs_ablation()
    check_protocol(parts)
    return run(parts, a.workers)


if __name__ == '__main__':
    main()
