"""Pre-specified analysis of supplementary experiment D (results/E_N_addendum3.json, CEAS/tools/run_addendum3.py).

Written before the first trial of the experiment; its SHA-256 is in the third addendum. Nothing is excluded, and nothing in it
decides anything about the receiver.

  D   results/E_N_supp_D: 16 complete scenes (the three long Hyperion scenes are not part of it), five types of error of the
      final run
        per type of error and in total: exact recoveries, silent failures and detected failures, each with a Wilson 95%
        interval; mean hypotheses; median and longest time; exact recoveries that used the joint search, the second pass or
        backtracking                                                                       -> E_N_supp_D_summary.csv
        per scene: the size of the image and of the stream, the share of the records, the same counts and the times; and the
        counts per scene and type                                                          -> E_N_supp_D_scenes.csv
        every trial that is not restored exactly, with the share of wrong samples and the PSNR with and without the recovery
                                                                                           -> E_N_supp_D_failures.csv
        the text of this analysis                                                          -> E_N_supp_D_analysis.log

  --dry-run   applies the same code to the trials of the five types of the final run at the full width (results/E_N_full), to
              check the code before the first trial. Writes only to --out, never to results/.

    python CEAS/tools/analyze_addendum3.py  [--dry-run --out DIR]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_addendum2 as AC  # noqa: E402  (summary(): the counts and intervals of the second addendum)
import run_addendum3 as RD  # noqa: E402
import run_final2 as F  # noqa: E402

say = AC.say


def analyse(D, types, out):
    """D: all trials; types: the types of error in the order of the report."""
    rows = [{'scenario': sc, **AC.summary(D[D.scenario == sc])} for sc in types]
    rows.append({'scenario': 'all types', **AC.summary(D)})
    S = pd.DataFrame(rows)
    S.to_csv(out / 'E_N_supp_D_summary.csv', index=False)
    say('=== D: per type of error (exact = exact recoveries; silent / detected failures; intervals: Wilson 95 %)\n',
        S.round(3).T.to_string(header=False))

    def counts(g):
        return {'n': len(g), 'exact': int((g.outcome == 'exact').sum()), 'silent': int((g.outcome == 'miscorrected').sum()),
                'detected': int((g.outcome == 'unrecovered').sum()), 'hyp_mean': g.hypotheses_tested.mean(),
                'time_median_s': g.recover_seconds.median(), 'time_max_s': g.recover_seconds.max()}

    rows = []
    for ds, g in D.groupby('dataset', sort=False):
        assert g.nz.nunique() == g.ny.nunique() == g.nx.nunique() == 1
        nz, ny, nx = int(g.nz.iloc[0]), int(g.ny.iloc[0]), int(g.nx.iloc[0])
        size = {'dataset': ds, 'bands': nz, 'lines': ny, 'width': nx, 'samples': nz * ny * nx, 'rows': nz * ny,
                'stream_mbit_mean': g.stream_bits.mean() / 1e6, 'bits_per_sample_mean': g.stream_bits.mean() / (nz * ny * nx),
                'records_pct_mean': g.metadata_overhead_pct.mean()}
        rows.append({**size, 'scenario': 'all types', **counts(g)})
        rows += [{**size, 'scenario': sc, **counts(g[g.scenario == sc])} for sc in types]
    T = pd.DataFrame(rows)
    T.to_csv(out / 'E_N_supp_D_scenes.csv', index=False)
    per = T[T.scenario == 'all types'].drop(columns='scenario')
    say('\n=== D: per scene, all types\n', per.round(3).to_string(index=False))
    one = T[(T.scenario != 'all types') & (T.silent > 0)]
    say('\n=== D: silent failures per scene and type\n',
        one[['dataset', 'width', 'scenario', 'n', 'silent']].to_string(index=False) if len(one) else 'none')
    one = T[(T.scenario != 'all types') & (T.detected > 0)]
    say('\n=== D: detected failures per scene and type\n',
        one[['dataset', 'width', 'scenario', 'n', 'detected']].to_string(index=False) if len(one) else 'none')

    Q = D[D.outcome != 'exact'].copy()
    Q['worse_than_without_recovery'] = (Q.rec_frac_wrong > Q.base_frac_wrong).astype(int)
    cols = F.KEY + ['nz', 'ny', 'nx', 'crop_y0', 'n_stream_flips', 'outcome', 'receiver_status', 'first_status', 'second_pass',
                    'backtracked', 'n_corrections', 'n_joint_events', 'hypotheses_tested', 'recover_seconds', 'rec_frac_wrong',
                    'base_frac_wrong', 'rec_psnr_db', 'base_psnr_db', 'rec_ssim', 'base_ssim', 'rec_sam_deg', 'base_sam_deg',
                    'worse_than_without_recovery']
    Q[cols].to_csv(out / 'E_N_supp_D_failures.csv', index=False)
    say(f'\n=== D: trials that are not restored exactly: {len(Q)} of {len(D)}')
    for o, g in Q.groupby('outcome'):
        say(f'{"silent" if o == "miscorrected" else "detected"}: {len(g)} trials; share of wrong samples with the '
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
    types = list(RD.TYPES)
    if a.dry_run:
        if not a.out:
            sys.exit('--dry-run needs --out (a folder outside results/)')
        out = Path(a.out).resolve()
        assert F.RES.resolve() not in out.parents and out != F.RES.resolve()
        D = AC.load('E_N_full')[lambda d: d.scenario.isin(types) & (d.protected_metadata == 1)].reset_index(drop=True)
    else:
        out = F.RES / 'analysis'
        D = AC.load(f'E_N_{RD.PARTS["scene"]}')
        assert len(D) == 16 * len(types) * RD.N and set(D.dataset) == set(RD.SCENES)
        D = D.assign(_ds=D.dataset.map(RD.SCENES.index), _sc=D.scenario.map(types.index))        # the order of the addendum
        D = D.sort_values(['_ds', '_sc', 'trial']).drop(columns=['_ds', '_sc']).reset_index(drop=True)
        assert set(D.scenario) == set(types) and (D.seed == RD.SEED_D).all()
        assert (D.groupby(['dataset', 'scenario']).size() == RD.N).all()
        for ds, g in D.groupby('dataset'):                              # the image of every trial has the size of the addendum
            assert set(zip(g.nz, g.ny, g.nx)) == {RD.SHAPE[ds]} and (g[['crop_z0', 'crop_y0', 'crop_x0']] == 0).all().all()
    out.mkdir(parents=True, exist_ok=True)
    assert (D.protected_metadata == 1).all() and (D.n_meta_flips == 0).all()
    analyse(D, types, out)
    (out / 'E_N_supp_D_analysis.log').write_text('\n'.join(AC.LINES) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
