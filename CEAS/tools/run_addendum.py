"""Two supplementary experiments under an addendum to the protocol of the final run (results/E_N_protocol.json).

  A  the seven of the 19 scenes that the final run did not run at the full width. Final receiver, protected records, the design
     of the full-width run: crops of 6 bands x 101 rows x the full scene width; per scene 50 trials each for single, burst4,
     burst8, burst10 and burst10_paper, 25 each for k2, k3, k5, mburst2_L8 and mburst3_L8 (375 per scene, 2,625 in all).
     New seed (SEED_A).                                                              ->  results/E_N_supp_A_full
  B  the variant 'one_confirm' of the comparison of the components (one confirmation row, without the second pass; the code
     of that comparison, run_final2.VARIANTS) on every full-width trial of the final run that this variant has not seen:
     seed 61, the same crops and errors. 1,500 trials with several errors and 2,700 with one cluster (4,200 in all); the 300
     bursts of ten bits of results/E_N_ablation_full_one_confirm are reused, not run again.
                                                                                     ->  results/E_N_supp_B_full_one_confirm

  freeze   writes results/E_N_addendum.json and results/E_N_addendum.sha256 (date, statement, SHA-256 of the code, seeds,
           the exact lists of trials, the analysis and reporting rules) and results/E_N_frozen_results.sha256 (SHA-256 of every
           result file that existed before the addendum). Refuses to overwrite and refuses if results of A or B exist.
  run      runs A and B in one pool (9 workers, as the final run). Refuses to start if the addendum, the code, the job lists
           or a frozen result file differ from the frozen state. Results are saved every 50 trials; a stopped run continues
           with the missing trials. A crash STOPS the run: nothing new is started, the trials already running are completed
           and saved, the crash is written to results/E_N_supp_CRASH.json, and the runner refuses to continue while that
           file exists (the authors decide). The log (results/E_N_supp_run.log) shows counts and times only, no outcomes.
  check    the checks of 'run' without running anything.

    python CEAS/tools/run_addendum.py freeze | check | run   [--workers 9]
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
from edac_v2 import data, experiment as X  # noqa: E402

RES = F.RES
ADDENDUM = RES / 'E_N_addendum.json'
ADDENDUM_SHA = RES / 'E_N_addendum.sha256'
FROZEN = RES / 'E_N_frozen_results.sha256'
CRASH = RES / 'E_N_supp_CRASH.json'
LOG = RES / 'E_N_supp_run.log'
PARTS = {'A': 'supp_A_full', 'B': 'supp_B_full_one_confirm'}           # results/E_N_<name>
SEED_A = 71
SEEDS_BEFORE = sorted(set(F.USED_SEEDS) | {F.SEED_CROP, F.SEED_FULL})   # every seed used before the addendum
SEVEN = [ds for ds in F.ALL19 if ds not in F.FULL]
N = {**{s: 50 for s in F.SINGLE_EVENT}, **{s: 25 for s in F.SEVERAL}}
VAR_CHANGE, VAR_CONFIRM = F.VARIANTS['one_confirm']
CODE = F.CODE + ['CEAS/tools/run_addendum.py', 'CEAS/tools/analyze_addendum.py', 'CEAS/tools/analyze_final2.py',
                 'CEAS/tools/posthoc_final2.py']

STATEMENT = ('This addendum was written on 2 December 2026, after the results of the final run (results/E_N_protocol.json, '
             'results/E_N_amendment.json) were known, and before any trial of Experiment A or Experiment B was run.')
RULES = [
    'Every outcome of the two experiments is reported, whatever it is.',
    'The receiver code is not changed because of the outcomes. No setting is chosen again.',
    'No trial is dropped or repeated because of its outcome. No scene and no type of error is excluded.',
    'Partial outcomes are not looked at in order to change anything.',
    'If a trial crashes, the run stops. The crash is reported as a deviation from this addendum; nothing is patched or run again '
    'before the authors decide.',
    'The result files of the final run, of the record comparison and of the development experiments are not changed or '
    'regenerated (results/E_N_frozen_results.sha256).',
]
REPORT_A = [
    'Per scene and in total: exact recoveries with Wilson 95% intervals, silent and detected failures, median overhead, mean '
    'hypotheses, median and longest time.',
    'The received streams of the single-flip trials are also decoded without the recovery, to count the flips that desynchronize '
    'the entropy decoder, as in Section 3.1.',
    'Every silent failure is analysed as in Section 3.9: whether the wrong indices are confined to the failing row; their position '
    'relative to the reference column; the number of wrong samples and rows; the number of admissible hypotheses of the shortest '
    'length; PSNR and share of wrong samples with and without recovery.',
    'The abstract, the conclusions and Table 10 will give the full-width totals over all 19 scenes. Section 3.6, Table 7 and the '
    'Online Resource keep the twelve scenes of the final run and the seven scenes of this run separate.',
]
REPORT_B = [
    'Primary outcome: exact recoveries, paired with the final receiver on identical trials. Report lost and gained recoveries, '
    'silent and detected failures and mean hypotheses, per type of error and for all 4,500 trials.',
    'The exact two-sided McNemar p value may be given, as in Table 8, because this variant was run again and can win or lose.',
    'The outcome of the two silent-failure trials under the variant is stated.',
    'No test decides anything. The receiver is not changed.',
]


def width(ds):
    """Full width of a scene of the test-image set (the last number of the file name: bands x lines x samples)."""
    return int(data.RAW[ds].split('-')[-1].split('.')[0].split('x')[2])


WIDTH = {ds: width(ds) for ds in SEVEN}


def jobs_A():
    return [F.job(ds, F.ALL19.index(ds), t, SEED_A, sc, WIDTH[ds]) for ds in SEVEN for sc in F.SINGLE_EVENT + F.SEVERAL
            for t in range(N[sc])]


def jobs_B():
    return [F.job(ds, di, t, F.SEED_FULL, sc, w, VAR_CONFIRM, **VAR_CHANGE) for di, (ds, w) in enumerate(F.FULL.items())
            for sc in F.SINGLE_EVENT + F.SEVERAL for t in range(N[sc]) if not (sc == 'burst10' and t < 25)]


def ranges(J):
    """Compact but exact form of a job list: one entry per scene and type of error with its trial numbers."""
    out = {}
    for j in J:
        ds, di, t, seed, sc, shape = j[:6]
        out.setdefault((ds, sc), {'dataset': ds, 'scenario': sc, 'seed': seed, 'ds_index': di, 'shape': list(shape),
                                  'confirm': j[7], 'trials': []})['trials'].append(t)
    for v in out.values():
        t = v['trials']
        assert t == list(range(t[0], t[-1] + 1))
        v['trials'] = f'{t[0]}-{t[-1]}'
    return list(out.values())


def checks():
    """Consistency of the job lists with the final run; raises if anything is wrong."""
    A, B = jobs_A(), jobs_B()
    reused = F.jobs_ablation()['ablation_full_one_confirm']
    full = F.jobs_full()
    assert len(SEVEN) == 7 and len(A) == 2625 and len(B) == 4200 and len(reused) == 300 and len(full) == 4500
    assert SEED_A not in SEEDS_BEFORE
    key = lambda j: (j[0], j[4], j[2])
    # B plus the reused trials are exactly the full-width trials of the final run, with the same crops and errors
    assert sorted(map(key, B + reused)) == sorted(map(key, full))
    fj = {key(j): j for j in full}
    for j in B + reused:
        f = fj[key(j)]
        assert j[:7] == f[:7] and j[8] == f[8], key(j)                      # scene, index, trial, seed, type, shape, Lmax, codec
        assert j[7] == VAR_CONFIRM and j[9] == dict(f[9], **VAR_CHANGE), key(j)   # only the variant differs
    # the reused trials are the variant exactly as generated for B
    gen = {key(j): j for j in (F.job(ds, di, t, F.SEED_FULL, 'burst10', w, VAR_CONFIRM, **VAR_CHANGE)
                               for di, (ds, w) in enumerate(F.FULL.items()) for t in range(25))}
    assert all(gen[key(j)] == j for j in reused)
    # A uses the receiver of the final run unchanged
    for j in A:
        assert j[7] == F.CONFIRM and j[9] == dict(F.BASE, _bt_budget=int(F.BASE['_bt_budget'] * 101 / j[5][2]), _protected_only=True)
    return {'A': A, 'B': B}


def frozen_list():
    files = sorted(p for p in RES.rglob('*') if p.is_file())
    return ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()} *{p.relative_to(F.REPO).as_posix()}\n' for p in files)


def freeze():
    if ADDENDUM.exists() or FROZEN.exists():
        sys.exit('the addendum exists already; it is not overwritten')
    if any((RES / f'E_N_{n}').exists() for n in PARTS.values()) or CRASH.exists():
        sys.exit('results of the supplementary experiments exist already')
    check_final_code()
    J = checks()
    FROZEN.write_text(frozen_list(), encoding='utf-8', newline='\n')
    doc = {
        'written_at': datetime.now().isoformat(timespec='seconds'),
        'statement': STATEMENT,
        'protocol': {'file': 'results/E_N_protocol.json', 'sha256': F.sha(F.PROTOCOL)},
        'amendment': {'file': 'results/E_N_amendment.json', 'sha256': F.sha(RES / 'E_N_amendment.json'),
                      'note': 'edac_v2/recover.py is the corrected file of the amendment (check for zero); no other change'},
        'frozen_results': {'file': 'results/E_N_frozen_results.sha256', 'n_files': len(FROZEN.read_text().splitlines()),
                           'sha256': F.sha(FROZEN)},
        'experiment_A': {
            'purpose': ('The twelve full-width scenes of the final run were chosen without a recorded criterion. The other seven of '
                        'the 19 scenes were never run at the full width. This run covers them.'),
            'receiver': 'the final receiver, unchanged, with protected records (run_final2.BASE, two confirmation rows)',
            'design': ('identical to the full-width run: crops of six bands and 101 rows of the full scene width; per scene 50 '
                       'trials each for one bit flip, bursts of 4, 8 and 10 bits and the burst of the submitted model; 25 trials '
                       'each for 2, 3 and 5 independent flips and for two and three bursts of 8 bits; 375 trials per scene, '
                       '2,625 in all'),
            'scenes': {ds: WIDTH[ds] for ds in SEVEN},
            'seed': SEED_A, 'output': f'results/E_N_{PARTS["A"]}',
            'n_trials': len(J['A']), 'jobs_sha256': F.job_digest(J['A']), 'job_list': ranges(J['A']),
            'reporting_rules': REPORT_A},
        'experiment_B': {
            'purpose': ('Section 3.7 says that the receiver with one confirmation row was not run on the trials with several errors '
                        'at the full width or on the two trials with silent failures. This run closes that gap.'),
            'variant': {'name': 'one_confirm', 'change': VAR_CHANGE, 'confirm': VAR_CONFIRM,
                        'description': 'One confirmation row, without the second pass, exactly as in Table 8 '
                                       '(run_final2.VARIANTS, the code of that comparison)'},
            'trials': ('all full-width trials of the final run that this variant has not seen, with the same crops and errors '
                       '(seed 61): Set A, the 1,500 trials with several errors; Set B, the 2,700 trials with one cluster (600 '
                       'single flips, 600 bursts of 4 bits, 600 bursts of 8 bits, the other 300 bursts of 10 bits (trials 25-49), '
                       '600 bursts of the submitted model)'),
            'reused': {'file': 'results/E_N_ablation_full_one_confirm/trials.csv', 'n_trials': 300,
                       'sha256': hashlib.sha256((RES / 'E_N_ablation_full_one_confirm' / 'trials.csv').read_bytes()).hexdigest(),
                       'note': 'the 300 bursts of 10 bits (trials 0-24 per scene) are reused and not run again'},
            'seed': F.SEED_FULL, 'seed_note': 'the seed of the full-width run of the final run, so that the trials are identical',
            'output': f'results/E_N_{PARTS["B"]}',
            'n_trials': len(J['B']), 'jobs_sha256': F.job_digest(J['B']), 'job_list': ranges(J['B']),
            'reporting_rules': REPORT_B},
        'seeds_used_before': SEEDS_BEFORE,
        'running': 'run_addendum.py run, A and B in one pool of 9 workers (as the final run); resumable; logged to files',
        'analysis': 'CEAS/tools/analyze_addendum.py (written before the first trial; its SHA-256 is below)',
        'rules': RULES,
        'code_sha256': {f: F.sha(F.REPO / f) for f in CODE},
    }
    ADDENDUM.write_text(json.dumps(doc, indent=1), encoding='utf-8', newline='\n')
    ADDENDUM_SHA.write_text(f'{hashlib.sha256(ADDENDUM.read_bytes()).hexdigest()} *results/{ADDENDUM.name}\n', encoding='utf-8', newline='\n')
    print('written:', ADDENDUM, ADDENDUM_SHA, FROZEN, {k: len(v) for k, v in J.items()})


def check_frozen():
    """Refuses to go on if the addendum, the code, the job lists or a frozen result file differ from the frozen state."""
    if not ADDENDUM.exists():
        sys.exit('no addendum: run "freeze" first')
    if CRASH.exists():
        sys.exit(f'{CRASH} exists: a trial crashed and the authors have to decide; nothing is run')
    h = ADDENDUM_SHA.read_text().split()[0]
    if hashlib.sha256(ADDENDUM.read_bytes()).hexdigest() != h:
        sys.exit('the addendum differs from its SHA-256')
    doc = json.loads(ADDENDUM.read_text(encoding='utf-8'))
    bad = [f for f in CODE if doc['code_sha256'].get(f) != F.sha(F.REPO / f)]
    if bad:
        sys.exit(f'the code differs from the addendum: {bad}')
    check_final_code()
    J = checks()
    if F.job_digest(J['A']) != doc['experiment_A']['jobs_sha256'] or F.job_digest(J['B']) != doc['experiment_B']['jobs_sha256']:
        sys.exit('the job lists differ from the addendum')
    if F.sha(FROZEN) != doc['frozen_results']['sha256']:
        sys.exit('the list of frozen result files differs from the addendum')
    changed = []
    for line in FROZEN.read_text(encoding='utf-8').splitlines():
        hx, rel = line.split(' *', 1)
        p = F.REPO / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != hx:
            changed.append(rel)
    if changed:
        sys.exit(f'frozen result files changed: {changed[:10]}')
    return J


def check_final_code():
    """The code of the final run is that of its protocol, apart from the file corrected under the amendment."""
    doc = json.loads(F.PROTOCOL.read_text(encoding='utf-8'))
    am = json.loads((RES / 'E_N_amendment.json').read_text(encoding='utf-8'))
    if am['protocol_sha256'] != F.sha(F.PROTOCOL):
        sys.exit('the protocol differs from the one of the amendment')
    want = dict(doc['code_sha256'], **{am['changed_file']: am['sha256_corrected']})
    now = {f: F.sha(F.REPO / f) for f in F.CODE}
    if want != now:
        sys.exit(f'the code of the final run differs from its protocol and amendment: {[f for f in now if now[f] != want.get(f)]}')
    snap = F.snapshot()['jobs']
    for n in ('full', 'ablation_full_one_confirm'):
        if snap[n] != doc['jobs'][n]:
            sys.exit(f'the job list {n} differs from the protocol of the final run')


def log(msg):
    line = f'{datetime.now().isoformat(timespec="seconds")}  {msg}'
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


COST = {'single': 0, 'k2': 1, 'k3': 1, 'k5': 2, 'burst4': 2, 'burst8': 4, 'mburst2_L8': 5, 'burst10_paper': 6, 'mburst3_L8': 7,
        'burst10': 8}


def run(workers):
    J = check_frozen()
    parts = {PARTS[k]: v for k, v in J.items()}
    rows, todo = {}, []
    for name, jobs in parts.items():
        o = RES / f'E_N_{name}'
        o.mkdir(parents=True, exist_ok=True)
        f = o / 'trials_partial.csv'
        rows[name] = pd.read_csv(f).to_dict('records') if f.exists() else []
        done = {(r['dataset'], r['scenario'], int(r['trial'])) for r in rows[name]}
        todo += [(name, j) for j in jobs if (j[0], j[4], j[2]) not in done]
    todo.sort(key=lambda nj: -(COST[nj[1][4]] * 1000 + nj[1][5][2]))             # heavy jobs first, as in the final run
    log(f'start: {len(todo)} jobs to run ({ {n: len(v) for n, v in parts.items()} } in all), {workers} workers; '
        f'python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, {platform.platform()}')

    def save():
        for n in parts:
            tmp = RES / f'E_N_{n}' / 'trials_partial.tmp'
            pd.DataFrame(rows[n]).to_csv(tmp, index=False)
            tmp.replace(RES / f'E_N_{n}' / 'trials_partial.csv')

    t0, crash = time.time(), None
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(X.run_trial, j): (n, j) for n, j in todo}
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
            if (i + 1) % 50 == 0:
                save()
                log(f'{i + 1}/{len(todo)} jobs ended ({time.time() - t0:.0f}s)')
    save()
    if crash is not None:
        CRASH.write_text(json.dumps(crash, indent=1), encoding='utf-8')
        log(f'STOPPED after a crash; see {CRASH}. The run is incomplete.')
        sys.exit(2)
    complete = True
    for n, jobs in parts.items():
        D = pd.DataFrame(rows[n])
        have = D[F.KEY].drop_duplicates()
        assert not D.duplicated(F.KEY + ['protected_metadata']).any()
        log(f'{n}: {len(have)} of {len(jobs)} trials, {len(D)} rows')
        if len(have) == len(jobs):
            D.to_csv(RES / f'E_N_{n}' / 'trials.csv', index=False)
            X.summarize(D).to_csv(RES / f'E_N_{n}' / 'summary.csv', index=False)
        else:
            complete = False
            log(f'INCOMPLETE: {n}; trials.csv is not written')
    log(f'finished in {time.time() - t0:.0f}s; complete: {complete}')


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
