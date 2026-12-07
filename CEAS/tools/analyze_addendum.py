"""Pre-specified analysis of the two supplementary experiments (results/E_N_addendum.json, CEAS/tools/run_addendum.py).

Written before the first trial of the two experiments; its SHA-256 is in the addendum. Nothing is excluded, and nothing in it
decides anything about the receiver.

  A   results/E_N_supp_A_full (seven scenes), with the twelve scenes of results/E_N_full and all 19 scenes:
        per scene and in total: exact recoveries with Wilson 95% intervals, silent and detected failures, median overhead,
        mean hypotheses, median and longest time                                          -> E_N_supp_A_scenes.csv
        the same by type of error (rows of Table 7 and the full-width half of Table 3)    -> E_N_supp_A_types.csv
        the single flips decoded without the recovery: flips that desynchronize the entropy decoder, as in Section 3.1
        (posthoc_final2.desync)                                                            -> E_N_supp_A_desync.csv
        every silent failure as in Section 3.9 (posthoc_final2.silent, which repeats the recovery and checks that it is the
        same), with PSNR and share of wrong samples with and without recovery              -> E_N_supp_A_silent.csv
  B   the variant 'one_confirm' on all 4,500 full-width trials (results/E_N_supp_B_full_one_confirm and the 300 reused trials of
      results/E_N_ablation_full_one_confirm), paired with the final receiver (results/E_N_full) on identical trials:
        per type of error, for one cluster, for several errors and for all 4,500 trials: exact recoveries, lost and gained,
        exact two-sided McNemar p, silent and detected failures, mean hypotheses           -> E_N_supp_B_paired.csv
        the outcome under the variant of the two trials with silent failures of the final run, and every trial in which either
        receiver failed silently                                                           -> E_N_supp_B_silent.csv

  --dry-run   applies the same code to the final run only (A: the twelve scenes of E_N_full in place of the seven; B: the 300
              reused trials), to check the code before the first trial. Writes only to --out, never to results/.

    python CEAS/tools/analyze_addendum.py A | B | all  [--dry-run --out DIR]  [--workers 6]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_final2 as A2  # noqa: E402
import posthoc_final2 as PH  # noqa: E402
import run_addendum as RA  # noqa: E402
import run_final2 as F  # noqa: E402
from edac_v2.experiment import wilson  # noqa: E402

TYPES = list(F.SINGLE_EVENT) + list(F.SEVERAL)
LINES = []


def say(*a):
    s = ' '.join(str(x) for x in a)
    LINES.append(s)
    print(s, flush=True)


def load(name, complete=True):
    p = F.RES / name / 'trials.csv'
    if not p.exists():
        sys.exit(f'{p} does not exist: the run is not complete, and partial outcomes are not analysed')
    D = pd.read_csv(p)
    assert (D.protected_metadata == 1).all()
    return D


def summary(label, g):
    c = A2.counts(g)
    assert c['correct'] == int((g.outcome == 'exact').sum()) and c['damaged'] == 0      # every trial has a stream error
    return {'group': label, 'width': ' '.join(str(w) for w in sorted(set(g.nx))), 'n': c['n'], 'exact': c['correct'],
            'exact_pct': c['correct_pct'], 'ci_lo': c['ci_lo'], 'ci_hi': c['ci_hi'], 'silent': c['silent'],
            'silent_ci_hi': c['silent_ci_hi'], 'detected': c['detected'], 'budget': c['budget'],
            'reported_but_correct': c['reported_but_correct'],
            'overhead_median_pct': g.metadata_overhead_pct.median(),
            'overhead_median_of_scene_medians_pct': g.groupby('dataset').metadata_overhead_pct.median().median(),
            'hyp_mean': g.hypotheses_tested.mean(), 'time_median_s': g.recover_seconds.median(),
            'time_max_s': g.recover_seconds.max(), 'second_pass': int(g.second_pass.sum()), 'backtracked': int(g.backtracked.sum())}


def analyse_A(new, old, out, workers):
    """new: the trials of the seven scenes (or, in the dry run, of the twelve); old: the twelve scenes of the final run."""
    both = pd.concat([old, new])
    lab = {'new': 'seven scenes (supplementary run)', 'old': 'twelve scenes (final run)', 'all': 'all 19 scenes'}
    rows = []
    for ds, g in sorted(new.groupby('dataset'), key=lambda kv: (int(kv[1].nx.iloc[0]), kv[0])):
        rows.append(dict(summary(ds, g), part='per scene'))
    for k, g in (('new', new), ('old', old), ('all', both)):
        rows.append(dict(summary(lab[k], g), part='total'))
        rows.append(dict(summary(lab[k], g[g.scenario.isin(F.SINGLE_EVENT)]), part='total, one cluster'))
        rows.append(dict(summary(lab[k], g[g.scenario.isin(F.SEVERAL)]), part='total, several errors'))
    S = pd.DataFrame(rows)
    S.to_csv(out / 'E_N_supp_A_scenes.csv', index=False)
    say('=== A: per scene and in total (exact = exact recoveries; silent / detected failures)\n', S.round(3).to_string(index=False))

    rows = []
    for k, g in (('new', new), ('old', old), ('all', both)):
        for sc in TYPES:
            d = g[g.scenario == sc]
            rows.append(dict(summary(lab[k], d), scenario=sc))
        for ds, d0 in g.groupby('dataset'):
            for sc in TYPES:
                d = d0[d0.scenario == sc]
                rows.append({'group': lab[k], 'dataset': ds, 'scenario': sc, 'n': len(d), 'exact': int((d.outcome == 'exact').sum()),
                             'exact_pct': 100 * (d.outcome == 'exact').mean(), 'silent': int((d.outcome == 'miscorrected').sum()),
                             'detected': int((d.outcome == 'unrecovered').sum())})
    T = pd.DataFrame(rows)
    T.to_csv(out / 'E_N_supp_A_types.csv', index=False)
    say('\n=== A: by type of error\n', T[T.dataset.isna()].drop(columns='dataset').round(3).to_string(index=False))

    jobs = [('supp_A', g.to_dict('records')) for _, g in new[new.scenario == 'single'].groupby('dataset')]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        DS = pd.DataFrame([r for rr in ex.map(PH.desync, jobs) for r in rr])
    DS.to_csv(out / 'E_N_supp_A_desync.csv', index=False)
    old_ds = pd.read_csv(F.RES / 'E_N_posthoc' / 'desync.csv')
    old_ds = old_ds[old_ds.part == 'full']
    per = DS.groupby('dataset').agg(n=('trial', 'size'), desync=('desync', 'sum'), last_row=('last_row', 'sum'),
                                    exact=('outcome', lambda s: int((s == 'exact').sum())))
    per['desync_and_exact'] = DS[DS.desync == 1].groupby('dataset').outcome.apply(lambda s: int((s == 'exact').sum()))
    per = per.fillna(0)
    say('\n=== A: single flips decoded without the recovery (desync = the indices of the next row are wrong)\n', per.to_string())
    for k, d in (('new', DS), ('old (E_N_posthoc/desync.csv, full)', old_ds), ('all', pd.concat([old_ds, DS]))):
        say(f'{k}: {len(d)} single flips, {int(d.desync.sum())} desynchronizing ({100 * d.desync.mean():.1f} %), '
            f'{int(d[d.desync == 1].outcome.eq("exact").sum())} of them restored exactly; {int(d.last_row.sum())} in the last row')

    M = new[new.outcome == 'miscorrected']
    say(f'\n=== A: silent failures: {len(M)}')
    if len(M):
        with ProcessPoolExecutor(max_workers=min(workers, len(M))) as ex:
            Q = pd.DataFrame(list(ex.map(PH.silent, M.to_dict('records'))))
        Q = Q.merge(M[F.KEY + ['rec_psnr_db', 'base_psnr_db', 'rec_frac_wrong', 'base_frac_wrong', 'second_pass', 'backtracked',
                               'hypotheses_tested']], on=F.KEY, validate='one_to_one')
        Q['wrong_indices_confined_to_failing_row'] = (Q.rows_with_wrong_indices == 1) & (Q.first_wrong_row == Q.g_fail)
        Q['first_wrong_col_minus_ref_col'] = Q.first_wrong_col - Q.ref_col
        Q['worse_than_without_recovery'] = Q.rec_frac_wrong > Q.base_frac_wrong
        Q.to_csv(out / 'E_N_supp_A_silent.csv', index=False)
        say(Q.T.to_string())
        for ds, g in new.groupby('dataset'):
            k = int((g.outcome == 'miscorrected').sum())
            if k:
                b = g[g.scenario.isin(F.SINGLE_EVENT[1:])]
                kb = int((b.outcome == 'miscorrected').sum())
                lo, hi = wilson(kb, len(b))
                say(f'{ds}: {k} silent failures; {kb} of {len(b)} bursts ({100 * kb / len(b):.1f} %, interval '
                    f'{100 * lo:.1f}-{100 * hi:.1f} %)')


def analyse_B(base, var, out):
    groups = {**{s: [s] for s in TYPES}, 'one cluster': list(F.SINGLE_EVENT), 'several errors': list(F.SEVERAL), 'all': TYPES}
    groups = {k: v for k, v in groups.items() if base.scenario.isin(v).any()}
    P = pd.DataFrame(A2.paired('one_confirm', base, var, groups))
    P.to_csv(out / 'E_N_supp_B_paired.csv', index=False)
    say('=== B: final receiver vs one confirmation row without the second pass (paired; final_only = lost, variant_only = gained)\n',
        P.round(4).to_string(index=False))
    M = base.merge(var, on=F.KEY, suffixes=('', '_v'), validate='one_to_one')
    S = M[(M.outcome == 'miscorrected') | (M.outcome_v == 'miscorrected')]
    cols = F.KEY + ['outcome', 'outcome_v', 'receiver_status', 'receiver_status_v', 'hypotheses_tested', 'hypotheses_tested_v',
                    'rec_psnr_db', 'rec_psnr_db_v', 'base_psnr_db', 'rec_frac_wrong', 'rec_frac_wrong_v', 'base_frac_wrong']
    S = S[cols]
    S.to_csv(out / 'E_N_supp_B_silent.csv', index=False)
    say('\n=== B: every trial in which either receiver failed silently\n', S.round(4).to_string(index=False))
    two = base[base.outcome == 'miscorrected']
    say(f'the {len(two)} silent failures of the final run under the variant:',
        M[M.outcome == 'miscorrected'][F.KEY + ['outcome_v']].to_dict('records'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['A', 'B', 'all'])
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 500)
    if a.dry_run:
        if not a.out:
            sys.exit('--dry-run needs --out (a folder outside results/)')
        out = Path(a.out).resolve()
        assert F.RES.resolve() not in out.parents and out != F.RES.resolve()
    else:
        out = F.RES / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    full = load('E_N_full')
    if a.part in ('A', 'all'):
        new = full if a.dry_run else load(f'E_N_{RA.PARTS["A"]}')
        if not a.dry_run:
            assert set(new.dataset) == set(RA.SEVEN) and len(new) == 2625
        analyse_A(new, full, out, a.workers)
    if a.part in ('B', 'all'):
        reused = load('E_N_ablation_full_one_confirm')
        if a.dry_run:
            base, var = full[(full.scenario == 'burst10') & (full.trial < 25)], reused
        else:
            var = pd.concat([reused, load(f'E_N_{RA.PARTS["B"]}')], ignore_index=True)
            base = full
            assert len(var) == len(base) == 4500
        analyse_B(base, var, out)
    (out / f'E_N_supp_analysis_{a.part}{"_dry_run" if a.dry_run else ""}.log').write_text('\n'.join(LINES) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
