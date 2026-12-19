"""Supplementary experiment C under a second addendum to the protocol of the final run (results/E_N_protocol.json).

  C  errors outside the search space of the receiver. One burst of 12, 16 or 32 bits in the compressed stream, generated like
     the bursts of the final run (first and last bit flipped, every bit between them flipped with probability 1/2). The final
     receiver is not changed: it searches bursts of at most ten bits (Lmax = 10). Protected records, no error in the records.
       crop   crops of 6 x 101 x 101 samples of all 19 scenes, 25 trials per scene and length (1,425 trials)
                                                                                     ->  results/E_N_supp_C_crop
       full   crops of 6 bands x 101 rows x the full scene width of all 19 scenes, 10 trials per scene and length (570 trials)
                                                                                     ->  results/E_N_supp_C_full
     New seed (SEED_C).

  freeze   writes results/E_N_addendum2.json and results/E_N_addendum2.sha256 (date, statement, SHA-256 of the code, seed, the
           exact lists of trials, the analysis and reporting rules) and results/E_N_frozen_results2.sha256 (SHA-256 of every
           result file that existed before this addendum). Refuses to overwrite and refuses if results of C exist.
  run      runs both parts in one pool (9 workers, as the final run). Refuses to start if the first addendum, this addendum,
           the code, the job lists or a frozen result file differ from the frozen state. Results are saved every 10 trials; a
           stopped run continues with the missing trials. A crash STOPS the run: nothing new is started, the trials already
           running are completed and saved, the crash is written to results/E_N_supp2_CRASH.json, and the runner refuses to
           continue while that file exists (the authors decide). The log (results/E_N_supp2_run.log) shows counts and times
           only, no outcomes.
  check    the checks of 'run' without running anything.

    python CEAS/tools/run_addendum2.py freeze | check | run   [--workers 9]

The three types of error are added to the table of edac_v2/experiment.py at run time, after the existing ones and in a fixed
order (the position in the table enters the seed of the errors). No file of the final run or of the first addendum is changed.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_final2 as F  # noqa: E402
import run_addendum as A  # noqa: E402
from edac_v2 import errors, experiment as X  # noqa: E402

RES = F.RES
ADDENDUM = RES / 'E_N_addendum2.json'
ADDENDUM_SHA = RES / 'E_N_addendum2.sha256'
FROZEN = RES / 'E_N_frozen_results2.sha256'
CRASH = RES / 'E_N_supp2_CRASH.json'
LOG = RES / 'E_N_supp2_run.log'
PARTS = {'crop': 'supp_C_crop', 'full': 'supp_C_full'}                  # results/E_N_<name>
SEED_C = 81
SEEDS_BEFORE = sorted(set(A.SEEDS_BEFORE) | {A.SEED_A})                 # every seed used before this addendum
LENGTHS = (12, 16, 32)
N = {'crop': 25, 'full': 10}                                            # trials per scene and length
WIDTH = {**F.FULL, **A.WIDTH}                                           # full width of the 19 scenes
N_TABLE = 14                                                            # entries of X.SCENARIOS before the new ones
CODE = A.CODE + ['CEAS/tools/run_addendum2.py', 'CEAS/tools/analyze_addendum2.py']


def _burst(L):
    return lambda r, n: errors.burst(r, n, L, 'standard')


NEW = {f'burst{L}': (f'burst length {L} (first/last in error); longer than the search of the receiver', _burst(L), 0, 10)
       for L in LENGTHS}

RULES = [
    'Every outcome of the experiment is reported, whatever it is.',
    'The receiver code is not changed because of the outcomes. No setting is chosen again.',
    'No trial is dropped or repeated because of its outcome. No scene and no length is excluded.',
    'Partial outcomes are not looked at in order to change anything.',
    'If a trial crashes, the run stops. The crash is reported as a deviation from this addendum; nothing is patched or run again '
    'before the authors decide.',
    'The result files of the final run, of the first addendum, of the record comparison and of the development experiments are '
    'not changed or regenerated (results/E_N_frozen_results2.sha256).',
]
REPORT_C = [
    'Per length and per part (crops, full width), and in total: exact recoveries, silent failures and detected failures, each '
    'with a Wilson 95% interval; mean hypotheses; median and longest time.',
    'Silent failures are also given per scene.',
    'For every trial that is not restored exactly: the share of wrong samples and the PSNR of the image with and without the '
    'recovery, and the number of trials in which the recovery left more wrong samples than no recovery.',
    'The number of exact recoveries that used the joint search, the second pass or backtracking is stated.',
    'The manuscript states the result where it now says that longer bursts were not tested (abstract, Section 4.2, Conclusions). '
    'The totals of the final run and of the first addendum are not merged with this experiment.',
    'No test decides anything. The receiver is not changed.',
]


def register():
    """Adds the three types of error to the table of the experiment module (idempotent); the order is fixed."""
    for k, v in NEW.items():
        if k not in X.SCENARIOS:
            X.SCENARIOS[k] = v
    assert list(X.SCENARIOS)[N_TABLE:] == list(NEW) and len(X.SCENARIOS) == N_TABLE + len(NEW)


register()


def run_trial(job):
    """One trial, with the code of the final run (edac_v2.experiment.run_trial). The wrapper only makes sure that a worker
    process knows the three new types of error."""
    register()
    return X.run_trial(job)


def jobs_crop():
    return [F.job(ds, di, t, SEED_C, sc, 101) for di, ds in enumerate(F.ALL19) for sc in NEW for t in range(N['crop'])]


def jobs_full():
    return [F.job(ds, di, t, SEED_C, sc, WIDTH[ds]) for di, ds in enumerate(F.ALL19) for sc in NEW for t in range(N['full'])]


def checks():
    """Consistency of the job lists with the final run; raises if anything is wrong."""
    C, W = jobs_crop(), jobs_full()
    assert len(F.ALL19) == 19 and set(WIDTH) == set(F.ALL19) and list(NEW) == ['burst12', 'burst16', 'burst32']
    assert len(C) == 19 * 3 * 25 == 1425 and len(W) == 19 * 3 * 10 == 570
    assert SEED_C not in SEEDS_BEFORE and len(SEEDS_BEFORE) == 13
    assert all(j[5] == (6, 101, 101) for j in C) and all(j[5] == (6, 101, WIDTH[j[0]]) for j in W)
    for j in C + W:                                                     # the receiver of the final run, unchanged
        assert j[3] == SEED_C and j[6] == 10 and j[7] == F.CONFIRM and j[8] == F.PD
        assert j[9] == dict(F.BASE, _bt_budget=int(F.BASE['_bt_budget'] * 101 / j[5][2]), _protected_only=True)
    rng = np.random.default_rng(0)                                      # the generator of the errors, without any decoding
    for L, k in zip(LENGTHS, NEW):
        for _ in range(20):
            fl = np.sort(NEW[k][1](rng, 100_000))
            assert fl[-1] - fl[0] + 1 == L and len(fl) >= 2
    return {'crop': C, 'full': W}


def freeze():
    if ADDENDUM.exists() or FROZEN.exists():
        sys.exit('the second addendum exists already; it is not overwritten')
    if any((RES / f'E_N_{n}').exists() for n in PARTS.values()) or CRASH.exists() or LOG.exists():
        sys.exit('results of experiment C exist already')
    A.check_frozen()                                                    # first addendum, code, 227 result files: unchanged
    J = checks()
    FROZEN.write_text(A.frozen_list(), encoding='utf-8', newline='\n')
    now = datetime.now()
    doc = {
        'written_at': now.isoformat(timespec='seconds'),
        'statement': (f'This second addendum was written on {now.day} {now:%B %Y}, after the results of the final run '
                      '(results/E_N_protocol.json, results/E_N_amendment.json) and of the first addendum '
                      '(results/E_N_addendum.json) were known, and before any trial of Experiment C was run.'),
        'protocol': {'file': 'results/E_N_protocol.json', 'sha256': F.sha(F.PROTOCOL)},
        'amendment': {'file': 'results/E_N_amendment.json', 'sha256': F.sha(RES / 'E_N_amendment.json')},
        'first_addendum': {'file': 'results/E_N_addendum.json', 'sha256': F.sha(A.ADDENDUM)},
        'frozen_results': {'file': 'results/E_N_frozen_results2.sha256', 'n_files': len(FROZEN.read_text().splitlines()),
                           'sha256': F.sha(FROZEN)},
        'experiment_C': {
            'purpose': ('Every error of the final run and of the first addendum lies within the patterns that the receiver '
                        'searches. This run injects bursts that are longer than the longest burst of the search, to show whether '
                        'the receiver then restores the stream, reports a failure or accepts a wrong pattern.'),
            'receiver': ('the final receiver, unchanged, with protected records (run_final2.BASE, two confirmation rows, '
                         'Lmax = 10); no error in the records'),
            'errors': ('one burst of 12, 16 or 32 bits in the compressed stream: first and last bit flipped, every bit between '
                       'them flipped with probability 1/2 (edac_v2.errors.burst, style "standard", as for the bursts of 4, 8 and '
                       '10 bits of the final run)'),
            'design': ('crop: crops of 6 x 101 x 101 samples of all 19 scenes, 25 trials per scene and length, 1,425 in all; '
                       'full: crops of six bands and 101 rows of the full scene width of all 19 scenes, 10 trials per scene and '
                       'length, 570 in all'),
            'scenes': {ds: WIDTH[ds] for ds in F.ALL19},
            'seed': SEED_C,
            'seed_note': ('one seed for both parts; the index of a scene is its position in the list of the 19 scenes; the three '
                          'types of error take the positions 14, 15 and 16 of the table of types, which enter the seed of the '
                          'errors'),
            'parts': {k: {'output': f'results/E_N_{PARTS[k]}', 'n_trials': len(J[k]), 'jobs_sha256': F.job_digest(J[k]),
                          'job_list': A.ranges(J[k])} for k in PARTS},
            'reporting_rules': REPORT_C},
        'seeds_used_before': SEEDS_BEFORE,
        'test_before_freezing': ('The script was tested only with bursts of four bits (inside the search of the receiver) and with '
                                 'output outside results/: 16 trials with the seed 999, and three trials of the final run (seed '
                                 '61), which gave the rows of results/E_N_full again. The analysis script was applied to the '
                                 'bursts of ten bits of the final run (--dry-run). The generator of the errors was called for '
                                 'the three new lengths to check the length of the bursts. No burst of 12, 16 or 32 bits was '
                                 'decoded or recovered before this addendum was written.'),
        'running': 'run_addendum2.py run, both parts in one pool of 9 workers (as the final run); resumable; logged to files',
        'analysis': 'CEAS/tools/analyze_addendum2.py (written before the first trial; its SHA-256 is below)',
        'rules': RULES,
        'code_sha256': {f: F.sha(F.REPO / f) for f in CODE},
    }
    ADDENDUM.write_text(json.dumps(doc, indent=1), encoding='utf-8', newline='\n')
    ADDENDUM_SHA.write_text(f'{hashlib.sha256(ADDENDUM.read_bytes()).hexdigest()} *results/{ADDENDUM.name}\n', encoding='utf-8',
                            newline='\n')
    print('written:', ADDENDUM, ADDENDUM_SHA, FROZEN, {k: len(v) for k, v in J.items()})


def check_frozen():
    """Refuses to go on if an addendum, the code, the job lists or a frozen result file differ from the frozen state."""
    if not ADDENDUM.exists():
        sys.exit('no second addendum: run "freeze" first')
    if CRASH.exists():
        sys.exit(f'{CRASH} exists: a trial crashed and the authors have to decide; nothing is run')
    h = ADDENDUM_SHA.read_text().split()[0]
    if hashlib.sha256(ADDENDUM.read_bytes()).hexdigest() != h:
        sys.exit('the second addendum differs from its SHA-256')
    doc = json.loads(ADDENDUM.read_text(encoding='utf-8'))
    bad = [f for f in CODE if doc['code_sha256'].get(f) != F.sha(F.REPO / f)]
    if bad:
        sys.exit(f'the code differs from the second addendum: {bad}')
    A.check_frozen()
    J = checks()
    if any(F.job_digest(J[k]) != doc['experiment_C']['parts'][k]['jobs_sha256'] for k in PARTS):
        sys.exit('the job lists differ from the second addendum')
    if F.sha(FROZEN) != doc['frozen_results']['sha256']:
        sys.exit('the list of frozen result files differs from the second addendum')
    changed = []
    for line in FROZEN.read_text(encoding='utf-8').splitlines():
        hx, rel = line.split(' *', 1)
        p = F.REPO / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != hx:
            changed.append(rel)
    if changed:
        sys.exit(f'frozen result files changed: {changed[:10]}')
    return J


def execute(parts, workers, root, log_file, crash_file):
    """Runs the missing trials of every part and writes the results under root. parts: {folder name: list of jobs}."""

    def log(msg):
        line = f'{datetime.now().isoformat(timespec="seconds")}  {msg}'
        print(line, flush=True)
        with log_file.open('a', encoding='utf-8') as f:
            f.write(line + '\n')

    rows, todo = {}, []
    for name, jobs in parts.items():
        o = root / f'E_N_{name}'
        o.mkdir(parents=True, exist_ok=True)
        f = o / 'trials_partial.csv'
        rows[name] = pd.read_csv(f).to_dict('records') if f.exists() else []
        done = {(r['dataset'], r['scenario'], int(r['trial'])) for r in rows[name]}
        todo += [(name, j) for j in jobs if (j[0], j[4], j[2]) not in done]
    todo.sort(key=lambda nj: -(nj[1][5][2] * 100 + int(nj[1][4][5:])))             # wide rows and long bursts first
    log(f'start: {len(todo)} jobs to run ({ {n: len(v) for n, v in parts.items()} } in all), {workers} workers; '
        f'python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, {platform.platform()}')

    def save():
        for n in parts:
            if rows[n]:
                tmp = root / f'E_N_{n}' / 'trials_partial.tmp'
                pd.DataFrame(rows[n]).to_csv(tmp, index=False)
                tmp.replace(root / f'E_N_{n}' / 'trials_partial.csv')

    t0, crash = time.time(), None
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_trial, j): (n, j) for n, j in todo}
        for i, fu in enumerate(as_completed(futs)):
            n, j = futs[fu]
            if fu.cancelled():
                continue
            try:
                rows[n].extend(fu.result())
            except Exception as e:                                                    # noqa: BLE001
                if crash is None:
                    crash = {'at': datetime.now().isoformat(timespec='seconds'), 'part': n, 'dataset': j[0], 'scenario': j[4],
                             'trial': j[2], 'seed': j[3], 'error': repr(e)[:500]}
                    log(f'CRASH: {crash}; no new trial is started, the running trials are completed and saved')
                    for g in futs:
                        g.cancel()
                else:
                    log(f'further crash: {n} {j[0]} {j[4]} {j[2]} {repr(e)[:200]}')
            if (i + 1) % 10 == 0:
                save()
                log(f'{i + 1}/{len(todo)} jobs ended ({time.time() - t0:.0f}s)')
    save()
    if crash is not None:
        crash_file.write_text(json.dumps(crash, indent=1), encoding='utf-8')
        log(f'STOPPED after a crash; see {crash_file}. The run is incomplete.')
        sys.exit(2)
    complete = True
    for n, jobs in parts.items():
        D = pd.DataFrame(rows[n])
        have = D[F.KEY].drop_duplicates()
        assert not D.duplicated(F.KEY + ['protected_metadata']).any()
        log(f'{n}: {len(have)} of {len(jobs)} trials, {len(D)} rows')
        if len(have) == len(jobs):
            D.to_csv(root / f'E_N_{n}' / 'trials.csv', index=False)
            X.summarize(D).to_csv(root / f'E_N_{n}' / 'summary.csv', index=False)
        else:
            complete = False
            log(f'INCOMPLETE: {n}; trials.csv is not written')
    log(f'finished in {time.time() - t0:.0f}s; complete: {complete}')
    return complete


def run(workers):
    J = check_frozen()
    return execute({PARTS[k]: v for k, v in J.items()}, workers, RES, LOG, CRASH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['freeze', 'check', 'run'])
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    if a.step == 'freeze':
        return freeze()
    if a.step == 'check':
        J = check_frozen()
        return print('ok:', {k: len(v) for k, v in J.items()})
    return run(a.workers)


if __name__ == '__main__':
    main()
