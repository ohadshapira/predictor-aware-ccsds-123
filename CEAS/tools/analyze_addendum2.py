"""Pre-specified analysis of supplementary experiment C (results/E_N_addendum2.json, CEAS/tools/run_addendum2.py).

Written before the first trial of the experiment; its SHA-256 is in the second addendum. Nothing is excluded, and nothing in it
decides anything about the receiver.

  C   results/E_N_supp_C_crop and results/E_N_supp_C_full: one burst of 12, 16 or 32 bits, longer than the search of the receiver
        per part (crops, full width) and length, per part, per length and in total: exact recoveries, silent failures and
        detected failures, each with a Wilson 95% interval; mean hypotheses; median and longest time; exact recoveries that used
        the joint search, the second pass or backtracking                                  -> E_N_supp_C_summary.csv
        the same counts per scene, part and length                                         -> E_N_supp_C_scenes.csv
        every trial that is not restored exactly, with the share of wrong samples and the PSNR with and without the recovery
                                                                                           -> E_N_supp_C_failures.csv
        the text of this analysis                                                          -> E_N_supp_C_analysis.log

  --dry-run   applies the same code to the bursts of 10 bits of the final run (results/E_N_crop, results/E_N_full), to check the
              code before the first trial. Writes only to --out, never to results/.

    python CEAS/tools/analyze_addendum2.py  [--dry-run --out DIR]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_final2 as A2  # noqa: E402
import run_addendum2 as RC  # noqa: E402
import run_final2 as F  # noqa: E402
from edac_v2.experiment import wilson  # noqa: E402

LINES = []
PART = {'crop': 'crops (101 columns)', 'full': 'full width'}


def say(*a):
    s = ' '.join(str(x) for x in a)
    LINES.append(s)
    print(s, flush=True)


def load(name):
    p = F.RES / name / 'trials.csv'
    if not p.exists():
        sys.exit(f'{p} does not exist: the run is not complete, and partial outcomes are not analysed')
    return pd.read_csv(p)


def summary(g):
    c = A2.counts(g)
    assert c['correct'] == int((g.outcome == 'exact').sum()) and c['damaged'] == 0      # every trial has a stream error
    assert c['silent'] == int((g.outcome == 'miscorrected').sum()) and c['correct'] + c['silent'] + c['detected'] == c['n']
    dlo, dhi = wilson(c['detected'], c['n'])
    slo, _ = wilson(c['silent'], c['n'])
    e = g[g.outcome == 'exact']
    return {'n': c['n'], 'exact': c['correct'], 'exact_pct': c['correct_pct'], 'exact_ci_lo': c['ci_lo'], 'exact_ci_hi': c['ci_hi'],
            'silent': c['silent'], 'silent_pct': 100 * c['silent'] / c['n'], 'silent_ci_lo': 100 * slo,
            'silent_ci_hi': c['silent_ci_hi'],
            'detected': c['detected'], 'detected_pct': 100 * c['detected'] / c['n'], 'detected_ci_lo': 100 * dlo,
            'detected_ci_hi': 100 * dhi, 'budget': c['budget'], 'reported_but_correct': c['reported_but_correct'],
            'flipped_bits_mean': g.n_stream_flips.mean(), 'hyp_mean': g.hypotheses_tested.mean(),
            'time_median_s': g.recover_seconds.median(), 'time_max_s': g.recover_seconds.max(),
            'exact_with_joint_search': int((e.n_joint_events > 0).sum()), 'exact_with_second_pass': int((e.second_pass == 1).sum()),
            'exact_with_backtracking': int((e.backtracked == 1).sum()), 'exact_with_one_correction': int((e.n_corrections == 1).sum())}


def analyse(D, types, out):
    """D: all trials with a column 'part' (crop, full); types: the types of error in the order of the report."""
    rows = []
    for p in PART:
        for sc in types:
            rows.append({'part': PART[p], 'scenario': sc, **summary(D[(D.part == p) & (D.scenario == sc)])})
        rows.append({'part': PART[p], 'scenario': 'all lengths', **summary(D[D.part == p])})
    for sc in types:
        rows.append({'part': 'both', 'scenario': sc, **summary(D[D.scenario == sc])})
    rows.append({'part': 'both', 'scenario': 'all lengths', **summary(D)})
    S = pd.DataFrame(rows)
    S.to_csv(out / 'E_N_supp_C_summary.csv', index=False)
    say('=== C: per part and length (exact = exact recoveries; silent / detected failures; intervals: Wilson 95 %)\n',
        S.round(3).T.to_string(header=False))

    rows = []
    for (p, ds, sc), g in D.groupby(['part', 'dataset', 'scenario']):
        rows.append({'part': PART[p], 'dataset': ds, 'width': int(g.nx.iloc[0]), 'scenario': sc, 'n': len(g),
                     'exact': int((g.outcome == 'exact').sum()), 'silent': int((g.outcome == 'miscorrected').sum()),
                     'detected': int((g.outcome == 'unrecovered').sum()), 'hyp_mean': g.hypotheses_tested.mean(),
                     'time_median_s': g.recover_seconds.median()})
    T = pd.DataFrame(rows)
    T.to_csv(out / 'E_N_supp_C_scenes.csv', index=False)
    per = T.groupby(['part', 'dataset', 'width'])[['n', 'exact', 'silent', 'detected']].sum().reset_index()
    say('\n=== C: per scene and part, all lengths\n', per.sort_values(['part', 'width', 'dataset']).to_string(index=False))
    say('\n=== C: silent failures per scene, part and length\n',
        T[T.silent > 0][['part', 'dataset', 'width', 'scenario', 'n', 'silent']].to_string(index=False) if (T.silent > 0).any()
        else 'none')

    Q = D[D.outcome != 'exact'].copy()
    Q['worse_than_without_recovery'] = (Q.rec_frac_wrong > Q.base_frac_wrong).astype(int)
    cols = ['part'] + F.KEY + ['nx', 'n_stream_flips', 'outcome', 'receiver_status', 'first_status', 'second_pass', 'backtracked',
                               'n_corrections', 'n_joint_events', 'hypotheses_tested', 'recover_seconds', 'rec_frac_wrong',
                               'base_frac_wrong', 'rec_psnr_db', 'base_psnr_db', 'rec_ssim', 'base_ssim', 'rec_sam_deg',
                               'base_sam_deg', 'worse_than_without_recovery']
    Q[cols].to_csv(out / 'E_N_supp_C_failures.csv', index=False)
    say(f'\n=== C: trials that are not restored exactly: {len(Q)} of {len(D)}')
    for (p, o), g in Q.groupby(['part', 'outcome']):
        say(f'{PART[p]}, {"silent" if o == "miscorrected" else "detected"}: {len(g)} trials; share of wrong samples with the '
            f'recovery: median {100 * g.rec_frac_wrong.median():.2f} %, without: median {100 * g.base_frac_wrong.median():.2f} %; '
            f'PSNR with the recovery: median {g.rec_psnr_db.median():.1f} dB, without: median {g.base_psnr_db.median():.1f} dB; '
            f'more wrong samples with the recovery than without in {int(g.worse_than_without_recovery.sum())} trials, '
            f'fewer in {int((g.rec_frac_wrong < g.base_frac_wrong).sum())}, the same in '
            f'{int((g.rec_frac_wrong == g.base_frac_wrong).sum())}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 500)
    if a.dry_run:
        if not a.out:
            sys.exit('--dry-run needs --out (a folder outside results/)')
        out = Path(a.out).resolve()
        assert F.RES.resolve() not in out.parents and out != F.RES.resolve()
        types = ['burst10']
        parts = {p: load(n)[lambda d: (d.scenario == 'burst10') & (d.protected_metadata == 1)]
                 for p, n in (('crop', 'E_N_crop'), ('full', 'E_N_full'))}
    else:
        out = F.RES / 'analysis'
        types = list(RC.NEW)
        parts = {p: load(f'E_N_{RC.PARTS[p]}') for p in PART}
        for p, d in parts.items():
            assert len(d) == 19 * len(types) * RC.N[p] and set(d.dataset) == set(F.ALL19) and set(d.scenario) == set(types)
            assert (d.seed == RC.SEED_C).all() and (d.groupby(['dataset', 'scenario']).size() == RC.N[p]).all()
    out.mkdir(parents=True, exist_ok=True)
    D = pd.concat([d.assign(part=p) for p, d in parts.items()], ignore_index=True)
    assert (D.protected_metadata == 1).all() and (D.n_meta_flips == 0).all()
    analyse(D, types, out)
    (out / 'E_N_supp_C_analysis.log').write_text('\n'.join(LINES) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
