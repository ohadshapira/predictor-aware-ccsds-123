"""Supplementary experiment D under a third addendum to the protocol of the final run (results/E_N_protocol.json).

  D  complete scenes. The final receiver is not changed. Protected records, no error in the records. The trial is the trial of
     the final run (edac_v2.experiment.run_trial); the only difference is the size of the image: all bands, all lines and the
     full width of the scene instead of six bands and 101 rows.
       16 of the 19 scenes, each complete. The three Hyperion scenes with more than 3,000 lines (about 200 million samples
       each) do not fit into the memory of the computer of the run and are not part of the experiment.
       Five types of error of the final run: one bit flip, one burst of ten bits, one burst of random length, three bit flips,
       two bursts of eight bits. 10 trials per scene and type (800 trials)             ->  results/E_N_supp_D
     New seed (SEED_D).

  freeze   writes results/E_N_addendum3.json and results/E_N_addendum3.sha256 (date, statement, SHA-256 of the code, seed, the
           exact list of trials, the analysis and reporting rules) and results/E_N_frozen_results3.sha256 (SHA-256 of every
           result file that existed before this addendum). Refuses to overwrite and refuses if results of D exist.
  run      runs the trials one after the other, each in a new process (one complete scene needs up to 8 GB of memory). Refuses
           to start if an addendum, the code, the job list or a frozen result file differ from the frozen state, or if less
           than MIN_FREE_GB of memory are available. Results are saved after every trial; a stopped run continues with the
           missing trials. A crash STOPS the run: the waiting trials are cancelled (one trial that was already handed to the
           worker may still end and is saved), the crash is written to results/E_N_supp3_CRASH.json, and the runner refuses
           to continue while that file exists (the authors decide). The log (results/E_N_supp3_run.log) shows counts and
           times only, no outcomes.
  check    the checks of 'run' without running anything.

    python CEAS/tools/run_addendum3.py freeze | check | run

No file of the final run or of the earlier addenda is changed.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_final2 as F  # noqa: E402
import run_addendum as A  # noqa: E402
import run_addendum2 as RC  # noqa: E402
from edac_v2 import data, experiment as X  # noqa: E402

RES = F.RES
ADDENDUM = RES / 'E_N_addendum3.json'
ADDENDUM_SHA = RES / 'E_N_addendum3.sha256'
FROZEN = RES / 'E_N_frozen_results3.sha256'
CRASH = RES / 'E_N_supp3_CRASH.json'
LOG = RES / 'E_N_supp3_run.log'
PARTS = {'scene': 'supp_D'}                                             # results/E_N_<name>
SEED_D = 91
SEEDS_BEFORE = sorted(set(RC.SEEDS_BEFORE) | {RC.SEED_C})               # every seed used before this addendum
TEST_SEEDS = (999, 9001)                                                # used only for tests of the scripts, in no experiment
TYPES = ('single', 'burst10', 'burst10_paper', 'k3', 'mburst2_L8')      # types of error of the final run
N = 10                                                                  # trials per scene and type
MAX_SAMPLES = 100_000_000                                               # larger scenes do not fit into the memory
MIN_FREE_GB = 8                                                         # the largest scene needed 7.8 GB in the test
SCENE = {                                                               # bands, lines, samples per line of the 19 scenes
    'indian_pines': (220, 145, 145), 'salinas': (224, 512, 217), 'ksc': (176, 512, 614), 'pavia': (102, 1096, 715),
    'cuprite': (224, 512, 614), 'botswana': (145, 1476, 256), 'yellowstone_sc00': (224, 512, 677),
    'yellowstone_sc03': (224, 512, 680), 'yellowstone_sc10': (224, 512, 677), 'yellowstone_sc11': (224, 512, 677),
    'yellowstone_sc18': (224, 512, 677), 'hawaii': (224, 512, 614), 'maine': (224, 512, 680), 'casi_t0180': (72, 2852, 405),
    'casi_t0477': (72, 1225, 406), 'hyperion_cuprite': (242, 1024, 256), 'hyperion_ertaale': (242, 3187, 256),
    'hyperion_lakemonona': (242, 3176, 256), 'hyperion_mtsthelens': (242, 3242, 256)}
LONG = [ds for ds, (nz, ny, nx) in SCENE.items() if nz * ny * nx > MAX_SAMPLES]              # not part of the experiment
SCENES = [ds for ds in SCENE if ds not in LONG]                                                 # the 16 scenes of the experiment
SHAPE = {ds: SCENE[ds] for ds in SCENES}                                                        # the image of a trial
CODE = RC.CODE + ['CEAS/tools/run_addendum3.py', 'CEAS/tools/analyze_addendum3.py']

RULES = [
    'Every outcome of the experiment is reported, whatever it is.',
    'The receiver code is not changed because of the outcomes. No setting is chosen again.',
    'No trial is dropped or repeated because of its outcome. None of the 16 scenes and no type of error is excluded.',
    'Partial outcomes are not looked at in order to change anything.',
    'If a trial crashes, the run stops. The crash is reported as a deviation from this addendum; nothing is patched or run again '
    'before the authors decide.',
    'The result files of the final run, of the first and the second addendum, of the record comparison and of the development '
    'experiments are not changed or regenerated (results/E_N_frozen_results3.sha256).',
]
REPORT_D = [
    'Per type of error and in total: exact recoveries, silent failures and detected failures, each with a Wilson 95% interval; '
    'mean hypotheses; median and longest time of the recovery.',
    'Per scene: the size of the image and of the compressed stream, the share of the records, and the same counts. Silent '
    'failures are also given per scene and type.',
    'For every trial that is not restored exactly: the share of wrong samples and the PSNR of the image with and without the '
    'recovery, and the number of trials in which the recovery left more wrong samples than no recovery.',
    'The number of exact recoveries that used the joint search, the second pass or backtracking is stated.',
    'The manuscript states the result where it now says that full scenes were not processed (Section 4.2, Conclusions), and '
    'states that three scenes were not processed, with the reason. The totals of the final run and of the earlier addenda are '
    'not merged with this experiment.',
    'No test decides anything. The receiver is not changed.',
]
TESTS = ('Before this addendum was written, the time and the memory of a complete scene were measured with the test seed 9001, '
         'which is used in no experiment, with errors of types of this experiment and with output outside results/: 13 '
         'recoveries with the receiver called directly (Indian Pines complete: three single flips, three bursts of ten bits, one '
         'trial with three flips; Cuprite complete: three single flips, two bursts of ten bits, one trial with three flips), and '
         '14 trials with the trial code of the final run (Cuprite and casi_t0180 complete: one single flip each; a block of 1,024 '
         'lines of hyperion_ertaale, a scene that is not part of this experiment: one single flip and one trial with two bursts '
         'of eight bits; Indian Pines complete, through this script: two trials of each of the five types). All of them were '
         'restored exactly. None of the three scenes that are not part of the experiment was processed complete. '
         'Three trials of the final run (seed 61) were run again with this script and gave the rows of results/E_N_full again '
         '(every column but the time). The analysis script was applied to the ten test trials on Indian Pines and to the trials '
         'of the five types of the final run at the full width (--dry-run). '
         'No trial with the seed of this experiment was run before this addendum was written.')


def run_trial(job):
    """One trial, with the code of the final run (edac_v2.experiment.run_trial), unchanged."""
    return X.run_trial(job)


def jobs():
    out = []
    for di, ds in enumerate(F.ALL19):                                   # di: the position in the list of the 19 scenes
        if ds in LONG:
            continue
        kw = dict(F.BASE, _bt_budget=int(F.BASE['_bt_budget'] * 101 / SHAPE[ds][2]), _protected_only=True)
        out += [(ds, di, t, SEED_D, sc, SHAPE[ds], 10, F.CONFIRM, F.PD, dict(kw)) for sc in TYPES for t in range(N)]
    return out


def checks():
    """Consistency of the job list with the final run and with the scenes on the disk; raises if anything is wrong."""
    J = jobs()
    assert len(F.ALL19) == 19 and list(SCENE) == list(F.ALL19) and len(SCENES) == 16
    assert len(J) == 16 * len(TYPES) * N == 800 and [j[0] for j in J[::len(TYPES) * N]] == SCENES
    assert SEED_D not in SEEDS_BEFORE and SEED_D not in TEST_SEEDS and len(SEEDS_BEFORE) == 14
    assert LONG == ['hyperion_ertaale', 'hyperion_lakemonona', 'hyperion_mtsthelens']
    table = list(X.SCENARIOS)
    for sc in TYPES:                                                    # types of the final run: a stream error, no record error
        assert table.index(sc) < RC.N_TABLE and X.SCENARIOS[sc][1] is not None and X.SCENARIOS[sc][2] == 0
        assert sc in F.SINGLE_EVENT + F.SEVERAL
    for ds in F.ALL19:                                                  # the scenes on the disk have the stated size
        assert tuple(int(v) for v in data.load_scene(ds)[0].shape) == SCENE[ds], ds
        assert SCENE[ds][2] == RC.WIDTH[ds] and (ds in SHAPE) == (ds not in LONG)
        assert ds in LONG or (SHAPE[ds] == SCENE[ds] and int(np.prod(SHAPE[ds])) <= MAX_SAMPLES)
    data._cache.clear()
    for j in J:                                                         # the receiver of the final run at this width, unchanged
        ref = F.job(j[0], j[1], j[2], SEED_D, j[4], j[5][2])
        assert j[:5] == ref[:5] and j[6:] == ref[6:] and j[5] == SHAPE[j[0]] and F.ALL19[j[1]] == j[0]
        assert j[3] == SEED_D and j[6] == 10 and j[7] == F.CONFIRM and j[8] == F.PD
    return {'scene': J}


def freeze():
    if 'TESTS_PENDING' in TESTS:
        sys.exit('the description of the tests is not complete; nothing is written')
    if ADDENDUM.exists() or FROZEN.exists():
        sys.exit('the third addendum exists already; it is not overwritten')
    if any((RES / f'E_N_{n}').exists() for n in PARTS.values()) or CRASH.exists() or LOG.exists():
        sys.exit('results of experiment D exist already')
    RC.check_frozen()                                                   # earlier addenda, code and result files: unchanged
    J = checks()
    FROZEN.write_text(A.frozen_list(), encoding='utf-8', newline='\n')
    now = datetime.now()
    doc = {
        'written_at': now.isoformat(timespec='seconds'),
        'statement': (f'This third addendum was written on {now.day} {now:%B %Y}, after the results of the final run '
                      '(results/E_N_protocol.json, results/E_N_amendment.json), of the first addendum '
                      '(results/E_N_addendum.json) and of the second addendum (results/E_N_addendum2.json) were known, and '
                      'before any trial of Experiment D was run.'),
        'protocol': {'file': 'results/E_N_protocol.json', 'sha256': F.sha(F.PROTOCOL)},
        'amendment': {'file': 'results/E_N_amendment.json', 'sha256': F.sha(RES / 'E_N_amendment.json')},
        'first_addendum': {'file': 'results/E_N_addendum.json', 'sha256': F.sha(A.ADDENDUM)},
        'second_addendum': {'file': 'results/E_N_addendum2.json', 'sha256': F.sha(RC.ADDENDUM)},
        'frozen_results': {'file': 'results/E_N_frozen_results3.sha256', 'n_files': len(FROZEN.read_text().splitlines()),
                           'sha256': F.sha(FROZEN)},
        'experiment_D': {
            'purpose': ('Every trial of the final run and of the first two addenda uses an image of six bands and 101 rows. This '
                        'run applies the unchanged receiver to complete scenes, to show the outcomes, the time and the share of '
                        'the records at the size of a scene.'),
            'receiver': ('the final receiver, unchanged, with protected records (run_final2.BASE, two confirmation rows, '
                         'Lmax = 10; the limit of backtracking as at the full width in the final run); no error in the records'),
            'trial': ('edac_v2.experiment.run_trial, the code of the final run; the image is the complete scene (all bands, all '
                      'lines, the full width) instead of a crop'),
            'errors': ('the types single, burst10, burst10_paper, k3 and mburst2_L8 of the final run: one bit flip, one burst of '
                       'ten bits, one burst of random length, three bit flips, two bursts of eight bits'),
            'design': (f'{N} trials per scene and type, {len(J["scene"])} in all; 16 of the 19 scenes, each complete; the three '
                       f'scenes with more than {MAX_SAMPLES:,} samples are not part of the experiment'),
            'scenes_not_processed': {
                'scenes': {ds: list(SCENE[ds]) for ds in LONG},
                'reason': ('A trial on the complete Cuprite scene (70.4 million samples) needed 6.8 GB of memory and one on the '
                           'largest scene of the experiment (casi_t0180, 83.2 million samples) 7.8 GB; the computer has 15.7 GB. '
                           'The three long Hyperion scenes have 197 to 201 million samples; at the same memory per sample a trial '
                           'would need about 19 GB (an estimate; none of them was tried complete). The decision was taken '
                           'before any trial of the experiment.')},
            'scenes': {ds: list(SHAPE[ds]) for ds in SCENES},
            'seed': SEED_D,
            'seed_note': ('the index of a scene is its position in the list of all 19 scenes; the types of error keep their '
                          'positions in the table of types of the final run, which enter the seed of the errors'),
            'parts': {k: {'output': f'results/E_N_{PARTS[k]}', 'n_trials': len(J[k]), 'jobs_sha256': F.job_digest(J[k]),
                          'job_list': A.ranges(J[k])} for k in PARTS},
            'reporting_rules': REPORT_D},
        'seeds_used_before': SEEDS_BEFORE,
        'test_before_freezing': TESTS,
        'running': ('run_addendum3.py run, one trial at a time, each in a new process (memory); resumable; logged to files. The '
                    'times are therefore not comparable with the times of the final run, which used nine processes at once.'),
        'analysis': 'CEAS/tools/analyze_addendum3.py (written before the first trial; its SHA-256 is below)',
        'rules': RULES,
        'code_sha256': {f: F.sha(F.REPO / f) for f in CODE},
    }
    ADDENDUM.write_text(json.dumps(doc, indent=1), encoding='utf-8', newline='\n')
    ADDENDUM_SHA.write_text(f'{hashlib.sha256(ADDENDUM.read_bytes()).hexdigest()} *results/{ADDENDUM.name}\n', encoding='utf-8',
                            newline='\n')
    print('written:', ADDENDUM, ADDENDUM_SHA, FROZEN, {k: len(v) for k, v in J.items()})


def check_frozen():
    """Refuses to go on if an addendum, the code, the job list or a frozen result file differ from the frozen state."""
    if not ADDENDUM.exists():
        sys.exit('no third addendum: run "freeze" first')
    if CRASH.exists():
        sys.exit(f'{CRASH} exists: a trial crashed and the authors have to decide; nothing is run')
    h = ADDENDUM_SHA.read_text().split()[0]
    if hashlib.sha256(ADDENDUM.read_bytes()).hexdigest() != h:
        sys.exit('the third addendum differs from its SHA-256')
    doc = json.loads(ADDENDUM.read_text(encoding='utf-8'))
    bad = [f for f in CODE if doc['code_sha256'].get(f) != F.sha(F.REPO / f)]
    if bad:
        sys.exit(f'the code differs from the third addendum: {bad}')
    RC.check_frozen()
    J = checks()
    if any(F.job_digest(J[k]) != doc['experiment_D']['parts'][k]['jobs_sha256'] for k in PARTS):
        sys.exit('the job list differs from the third addendum')
    if F.sha(FROZEN) != doc['frozen_results']['sha256']:
        sys.exit('the list of frozen result files differs from the third addendum')
    changed = []
    for line in FROZEN.read_text(encoding='utf-8').splitlines():
        hx, rel = line.split(' *', 1)
        p = F.REPO / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != hx:
            changed.append(rel)
    if changed:
        sys.exit(f'frozen result files changed: {changed[:10]}')
    return J


def execute(parts, root, log_file, crash_file):
    """Runs the missing trials of every part, one at a time, and writes the results under root. parts: {folder name: jobs}."""

    def log(msg):
        line = f'{datetime.now().isoformat(timespec="seconds")}  {msg}'
        print(line, flush=True)
        with log_file.open('a', encoding='utf-8') as f:
            f.write(line + '\n')

    rows, todo = {}, []
    for name, jobs_ in parts.items():
        o = root / f'E_N_{name}'
        o.mkdir(parents=True, exist_ok=True)
        f = o / 'trials_partial.csv'
        rows[name] = pd.read_csv(f).to_dict('records') if f.exists() else []
        done = {(r['dataset'], r['scenario'], int(r['trial'])) for r in rows[name]}
        todo += [(name, j) for j in jobs_ if (j[0], j[4], j[2]) not in done]
    log(f'start: {len(todo)} jobs to run ({ {n: len(v) for n, v in parts.items()} } in all), one at a time; '
        f'python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, {platform.platform()}')

    def save():
        for n in parts:
            if rows[n]:
                tmp = root / f'E_N_{n}' / 'trials_partial.tmp'
                pd.DataFrame(rows[n]).to_csv(tmp, index=False)
                tmp.replace(root / f'E_N_{n}' / 'trials_partial.csv')

    t0, crash = time.time(), None
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as ex:           # a new process for every trial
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
                    log(f'CRASH: {crash}; the waiting trials are cancelled')
                    for g in futs:
                        g.cancel()
                elif not isinstance(e, BrokenProcessPool):                            # a broken pool fails every waiting trial
                    log(f'further crash: {n} {j[0]} {j[4]} {j[2]} {repr(e)[:200]}')
            save()
            if (i + 1) % 5 == 0:
                log(f'{i + 1}/{len(todo)} jobs ended ({time.time() - t0:.0f}s)')
    save()
    if crash is not None:
        crash_file.write_text(json.dumps(crash, indent=1), encoding='utf-8')
        log(f'STOPPED after a crash; see {crash_file}. The run is incomplete.')
        sys.exit(2)
    complete = True
    for n, jobs_ in parts.items():
        D = pd.DataFrame(rows[n])
        have = D[F.KEY].drop_duplicates()
        assert not D.duplicated(F.KEY + ['protected_metadata']).any()
        log(f'{n}: {len(have)} of {len(jobs_)} trials, {len(D)} rows')
        if len(have) == len(jobs_):
            D.to_csv(root / f'E_N_{n}' / 'trials.csv', index=False)
            X.summarize(D).to_csv(root / f'E_N_{n}' / 'summary.csv', index=False)
        else:
            complete = False
            log(f'INCOMPLETE: {n}; trials.csv is not written')
    log(f'finished in {time.time() - t0:.0f}s; complete: {complete}')
    return complete


def run():
    J = check_frozen()
    import psutil
    free = psutil.virtual_memory().available / 2 ** 30
    if free < MIN_FREE_GB:
        sys.exit(f'only {free:.1f} GB of memory are available; the run needs {MIN_FREE_GB} GB. Close other programs. '
                 'Nothing was run.')
    return execute({PARTS[k]: v for k, v in J.items()}, RES, LOG, CRASH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['freeze', 'check', 'run'])
    a = ap.parse_args()
    if a.step == 'freeze':
        return freeze()
    if a.step == 'check':
        J = check_frozen()
        return print('ok:', {k: len(v) for k, v in J.items()})
    return run()


if __name__ == '__main__':
    main()
