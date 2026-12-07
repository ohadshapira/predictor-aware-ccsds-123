"""Analysis of the final run (results/E_N_*): every scenario, every variant, nothing excluded. Needs the complete trials.csv of all parts.

    python CEAS/tools/analyze_final2.py   ->  results/analysis/E_N_{outcomes,scenes_full,gaps,ablation,failures}.csv and the text output
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_final2 as F  # noqa: E402
from edac_v2 import data, stream  # noqa: E402
from edac_v2.experiment import wilson  # noqa: E402

OUT = F.RES / 'analysis'
ORDER = ['single', 'burst4', 'burst8', 'burst10', 'burst10_paper', 'k2', 'k3', 'k5', 'mburst2_L8', 'mburst3_L8', 'single+meta1',
         'single+meta2', 'meta1', 'meta2']
FAIL = ('miscorrected', 'unrecovered', 'damaged')


def load(run):
    return pd.read_csv(F.RES / run / 'trials.csv')


def counts(g):
    n, good = len(g), int(g.outcome.isin(['exact', 'intact_ok']).sum())
    lo, hi = wilson(good, n)
    gave_up = g.receiver_status.isin(['unrecovered', 'budget', 'max_errors'])       # the receiver reports a failure
    wrong = ~g.outcome.isin(['exact', 'intact_ok'])
    s = int((wrong & ~gave_up).sum())                             # wrong stream, no failure reported (a damaged stream can be either)
    slo, shi = wilson(s, n)
    return {'n': n, 'correct': good, 'correct_pct': 100 * good / n, 'ci_lo': 100 * lo, 'ci_hi': 100 * hi, 'silent': s,
            'silent_ci_hi': 100 * shi, 'detected': int((wrong & gave_up).sum()),
            'damaged': int((g.outcome == 'damaged').sum()), 'reported_but_correct': int((~wrong & gave_up).sum()), 'budget': int((g.receiver_status == 'budget').sum())}


def outcomes(run):
    D, rows = load(run), []
    for (p, sc), g in D.groupby(['protected_metadata', 'scenario']):
        rows.append({'run': run, 'protected': p, 'scenario': sc, **counts(g)})
    return pd.DataFrame(rows)


def gaps(run):
    D = load(run)
    S = D[(D.protected_metadata == 1) & D.scenario.isin(F.SEVERAL)]
    rows = []
    for ds, G in S.groupby('dataset'):
        scene, _ = data.load_scene(ds)
        for _, r in G.iterrows():
            z0, y0, x0 = int(r.crop_z0), int(r.crop_y0), int(r.crop_x0)
            cube = np.ascontiguousarray(scene[z0:z0 + int(r.nz), y0:y0 + int(r.ny), x0:x0 + int(r.nx)]).astype(np.int64)
            s = stream.encode(cube, F.PARAMS)
            assert s.nbits == int(r.stream_bits)
            fl = sorted(int(v) for v in str(r.stream_flips).split())
            st = [fl[0]] + ([b for a, b in zip(fl[:-1], fl[1:]) if b - a > 10] if r.scenario.startswith('mb') else fl[1:])
            d = np.diff(np.sort(np.searchsorted(s.row_start, st, side='right') - 1))
            rows.append({'run': run, 'dataset': ds, 'scenario': r.scenario, 'trial': int(r.trial), 'outcome': r.outcome,
                         'second_pass': r.second_pass, 'min_gap': int(d.min()) if len(d) else 999, 'gaps': ' '.join(map(str, d))})
    return pd.DataFrame(rows)


def paired(name, B, V, groups):
    """B, V: trials of the final receiver and of the variant, same jobs. Asserts identical crops and errors."""
    M = B.merge(V, on=F.KEY, suffixes=('', '_v'), validate='one_to_one')
    assert len(M) == len(V) == len(B)
    assert (M.stream_flips.astype(str) == M.stream_flips_v.astype(str)).all() and (M.stream_bits == M.stream_bits_v).all()
    rows = []
    for lab, scs in groups.items():
        g = M[M.scenario.isin(scs)]
        if not len(g):
            continue
        b, v = g.outcome == 'exact', g.outcome_v == 'exact'
        only_b, only_v = int((b & ~v).sum()), int((v & ~b).sum())
        rows.append({'variant': name, 'scenario': lab, 'n': len(g), 'final_exact': int(b.sum()), 'variant_exact': int(v.sum()),
                     'final_only': only_b, 'variant_only': only_v,
                     'p_mcnemar': binomtest(only_b, only_b + only_v).pvalue if only_b + only_v else 1.0,
                     'final_silent': int((g.outcome == 'miscorrected').sum()), 'variant_silent': int((g.outcome_v == 'miscorrected').sum()),
                     'final_detected': int((g.outcome == 'unrecovered').sum()), 'variant_detected': int((g.outcome_v == 'unrecovered').sum()),
                     'variant_budget': int((g.receiver_status_v == 'budget').sum()),
                     'final_hyp_median': g.hypotheses_tested.median(), 'variant_hyp_median': g.hypotheses_tested_v.median(),
                     'final_hyp_mean': g.hypotheses_tested.mean(), 'variant_hyp_mean': g.hypotheses_tested_v.mean()})
    return rows


def ablation():
    crop, full = load('E_N_crop'), load('E_N_full')
    crop, full = crop[crop.protected_metadata == 1], full[full.protected_metadata == 1]
    cs = ('burst10', 'k5', 'mburst2_L8', 'mburst3_L8')
    C0 = crop[crop.dataset.isin(F.BENCH) & crop.scenario.isin(cs)]
    F0 = full[(full.scenario == 'burst10') & (full.trial < 25)]
    gc, rows = {**{s: [s] for s in cs}, 'all': list(cs)}, []
    for name in F.VARIANTS:
        rows += [dict(r, part='crop') for r in paired(name, C0, load(f'E_N_ablation_crop_{name}'), gc)]
        if name != 'no_joint':
            rows += [dict(r, part='full') for r in paired(name, F0, load(f'E_N_ablation_full_{name}'), {'burst10': ['burst10']})]
    sev = {**{s: [s] for s in F.SEVERAL}, 'all several': list(F.SEVERAL)}
    for part, B, g in (('crop', C0, gc), ('full', F0, {'burst10': ['burst10']}), ('full several (all 1,500)', full[full.scenario.isin(F.SEVERAL)], sev)):
        V = B.copy()                                                    # derived: without the second pass, pass 1's failure is reported
        m = V.second_pass == 1
        V.loc[m, 'outcome'] = 'unrecovered'
        V.loc[m, 'receiver_status'] = V.loc[m, 'first_status']
        V['hypotheses_tested'] = np.nan                                 # not recorded separately for pass 1
        rows += [dict(r, part=part) for r in paired('no_second_pass (derived)', B, V, g)]
    return pd.DataFrame(rows)


def main():
    pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 500)
    new = pd.concat([outcomes('E_N_crop'), outcomes('E_N_full')])
    old = pd.concat([outcomes('E_M_final24_crop'), outcomes('E_M_final24_full')])
    key = lambda s: s.map({k: i for i, k in enumerate(ORDER)}) if s.name == 'scenario' else s
    new = new.sort_values(['run', 'protected', 'scenario'], key=key)
    new.to_csv(OUT / 'E_N_outcomes.csv', index=False)
    print('=== final run, all scenarios (correct = exact, or intact for metadata-only errors)\n', new.round(2).to_string(index=False))
    print('\n=== previous run (old seeds, for comparison only)\n',
          old.sort_values(['run', 'protected', 'scenario'], key=key).round(2).to_string(index=False))

    A = []
    for run in ('E_N_crop', 'E_N_full'):
        D = load(run)
        P = D[D.protected_metadata == 1]
        print(f'\n=== {run}: second pass used (protected): {int(P.second_pass.sum())}; outcomes:', P[P.second_pass == 1].outcome.value_counts().to_dict(),
              '| by scenario:', P[P.second_pass == 1].scenario.value_counts().to_dict())
        print('backtracking used (protected):', int(P.backtracked.sum()), P[P.backtracked == 1].outcome.value_counts().to_dict())
        A.append(D[D.outcome.isin(FAIL)].assign(run=run))
    A = pd.concat(A)
    A = A[['run', 'protected_metadata', 'dataset', 'scenario', 'trial', 'outcome', 'receiver_status', 'first_status', 'second_pass',
           'n_corrections', 'n_joint_events', 'backtracked', 'hypotheses_tested', 'rec_psnr_db', 'base_psnr_db']]
    A.to_csv(OUT / 'E_N_failures.csv', index=False)
    print('\n=== every failure with protected records\n', A[A.protected_metadata == 1].drop(columns='protected_metadata').round(2).to_string(index=False))

    full = load('E_N_full')
    S = full.assign(g=np.where(full.scenario.isin(F.SEVERAL), 'several', 'single event')).groupby(['dataset', 'g']).outcome.value_counts()
    S = S.unstack(fill_value=0).reset_index()
    S.to_csv(OUT / 'E_N_scenes_full.csv', index=False)
    print('\n=== full width by scene\n', S.to_string(index=False))
    print('overhead % full: median of scene medians', round(full.groupby('dataset').metadata_overhead_pct.median().median(), 3),
          '| crops:', round(load('E_N_crop').query('protected_metadata == 1').groupby('dataset').metadata_overhead_pct.median().median(), 3))

    G = pd.concat([gaps('E_N_crop'), gaps('E_N_full')])
    G.to_csv(OUT / 'E_N_gaps.csv', index=False)
    G['gap'] = pd.cut(G.min_gap, [-1, 0, 1, 2, 10 ** 6], labels=['0', '1', '2', '>=3'])
    G['kind'] = np.where(G.scenario.str.startswith('mb'), 'bursts', 'flips')
    G['fail'] = G.outcome != 'exact'
    G['silent'] = G.outcome == 'miscorrected'
    T = G.groupby(['run', 'kind', 'gap'], observed=False).agg(failed=('fail', 'sum'), silent=('silent', 'sum'), second_pass=('second_pass', 'sum'),
                                                              trials=('fail', 'size'))
    print('\n=== failures by the smallest row distance between two errors\n', T.to_string())

    R = ablation()
    R.to_csv(OUT / 'E_N_ablation.csv', index=False)
    print('\n=== components (paired: same crops and errors; McNemar exact p)\n',
          R[['part'] + [c for c in R.columns if c != 'part']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
