"""Seeded experiment runner.

    python -m edac_v2.experiment --datasets indian_pines salinas --scenarios single burst10_paper mburst2_L8 meta1 \
        --trials 200 --seed 1 --out results/run1

Every trial yields exactly ONE record (no exception swallowing: a crash aborts the run). For each trial the same crop, the same
stream error and the same metadata error are evaluated with PLAIN and PROTECTED metadata (paired comparison).

Outcome classes (per record)
  exact              stream errors injected, corrected stream == original stream (bit-exact)
  miscorrected       stream errors injected, receiver declared success but the corrected stream differs from the original
  unrecovered        stream errors injected, receiver gave up (no validating hypothesis / budget / too many errors)
  intact_ok          no stream error injected (clean or metadata-only error), final stream == original (false alarms are fine)
  damaged            no stream error injected but the receiver changed the stream (false correction)
Quality metrics (PSNR / SSIM / SAM) are reported for the recovered image and for the uncorrected received stream.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import codec as C, data, errors, metadata, metrics, recover, stream

SCENARIOS = {
    # name: (description, stream_error_fn(rng, nbits) -> flips or None, n_metadata_flips, Lmax needed)
    'single': ('1 random bit flip in the stream', lambda r, n: errors.single(r, n), 0, 10),
    'k2': ('2 independent random bit flips', lambda r, n: errors.k_flips(r, n, 2), 0, 10),
    'k3': ('3 independent random bit flips', lambda r, n: errors.k_flips(r, n, 3), 0, 10),
    'k5': ('5 independent random bit flips', lambda r, n: errors.k_flips(r, n, 5), 0, 10),
    'burst10_paper': ('burst of the submitted manuscript: first bit + Bernoulli(0.5) over 9 bits',
                      lambda r, n: errors.burst(r, n, 10, 'paper'), 0, 10),
    'burst4': ('burst length 4 (first/last in error)', lambda r, n: errors.burst(r, n, 4, 'standard'), 0, 10),
    'burst8': ('burst length 8', lambda r, n: errors.burst(r, n, 8, 'standard'), 0, 10),
    'burst10': ('burst length 10', lambda r, n: errors.burst(r, n, 10, 'standard'), 0, 10),
    'mburst2_L8': ('2 separated bursts of length 8', lambda r, n: errors.multi_burst(r, n, 2, 8), 0, 10),
    'mburst3_L8': ('3 separated bursts of length 8', lambda r, n: errors.multi_burst(r, n, 3, 8), 0, 10),
    'meta1': ('1 bit flip in the metadata only', None, 1, 10),
    'meta2': ('2 bit flips in the metadata only', None, 2, 10),
    'single+meta1': ('1 stream flip + 1 metadata flip', lambda r, n: errors.single(r, n), 1, 10),
    'single+meta2': ('1 stream flip + 2 metadata flips', lambda r, n: errors.single(r, n), 2, 10),
}


def classify(n_stream_flips, exact, status):
    if n_stream_flips == 0:
        return 'intact_ok' if exact else 'damaged'
    if exact:
        return 'exact'
    return 'unrecovered' if status in ('unrecovered', 'budget', 'max_errors') else 'miscorrected'


def run_trial(args):
    dataset, ds_idx, trial, seed, scen, crop_shape, Lmax, confirm, params_dict, rkw = args
    rkw = dict(rkw)
    only_protected = rkw.pop('_protected_only', False)
    bt_depth = rkw.pop('_backtrack', 0)           # >0: recover with backtracking (edac_v2/backtrack.py)
    bt_budget = rkw.pop('_bt_budget', None)       # hypotheses that backtracking may spend per call (None = unlimited)
    two_pass = rkw.pop('_two_pass', False)       # True: second pass with one confirmation row if the first pass gives up
    stride = rkw.pop('_stride', 1)               # >1: only every stride-th row has a record (the others are unchecked)
    desc, stream_fn, n_meta, _ = SCENARIOS[scen]
    sc_idx = list(SCENARIOS).index(scen)
    params = C.CodecParams(**params_dict)
    nz, ny, nx = crop_shape
    rng_crop = np.random.default_rng(np.random.SeedSequence([seed, ds_idx, trial, 0]))
    rng_err = np.random.default_rng(np.random.SeedSequence([seed, ds_idx, trial, 1, sc_idx]))
    cube, origin = data.random_crop(rng_crop, dataset, ny, nx, nz)
    s = stream.encode(cube, params)
    flips = stream_fn(rng_err, s.nbits) if stream_fn else np.zeros(0, np.int64)
    rx = errors.apply(s.bits, flips) if len(flips) else s.bits.copy()
    base_rec, _, _ = stream.decode_full(rx, s.shape, params)
    base_q = metrics.quality(cube, base_rec, params.D)
    rows = []
    mflips_plain = mflips_prot = None
    for protected in ((True,) if only_protected else (False, True)):
        meta0, mbits = metadata.build(s, protected)
        mflips = np.sort(rng_err.choice(mbits.size, size=n_meta, replace=False)) if n_meta else np.zeros(0, np.int64)
        meta_rx = metadata.parse(errors.apply(mbits, mflips), len(s.row_crc), protected, params.D, params.crc_width) if n_meta else meta0
        keep = (np.arange(len(s.row_crc)) % stride == 0) | (np.arange(len(s.row_crc)) == len(s.row_crc) - 1)    # the last row always has a record
        if stride > 1:
            meta_rx = metadata.Metadata(meta_rx.tref, meta_rx.crc, np.where(keep, meta_rx.valid, 0).astype(np.uint8), meta_rx.protected, meta_rx.D)
        t0 = time.time()
        if two_pass:
            from . import backtrack
            r = backtrack.recover_two_pass(rx, s.shape, params, meta_rx, s.ref_cols, depth=bt_depth, Lmax=Lmax, confirm=confirm,
                                           bt_budget=bt_budget, **rkw)
        elif bt_depth:
            from . import backtrack
            r = backtrack.recover_bt(rx, s.shape, params, meta_rx, s.ref_cols, depth=bt_depth, Lmax=Lmax, confirm=confirm, bt_budget=bt_budget, **rkw)
        else:
            r = recover.recover(rx, s.shape, params, meta_rx, s.ref_cols, Lmax=Lmax, confirm=confirm, **rkw)
        dt = time.time() - t0
        exact = bool(np.array_equal(r['bits'], s.bits))
        rec, _, _ = stream.decode_full(r['bits'], s.shape, params)
        q = metrics.quality(cube, rec, params.D)
        dg = r['diag'][0] if r.get('diag') else None
        loc_ok = float('nan')
        lo_ok = float('nan')
        if dg is not None and dg['applied'] and len(flips):               # localization is scored against a true stream error
            d0 = np.zeros(s.shape, np.int64); d1 = np.zeros(s.shape, np.int64)
            n0 = C.entropy_decode(s.bits, s.nbits, s.par, d0, np.zeros(cube.size + 1, np.int64))
            n1 = C.entropy_decode(rx, rx.shape[0], s.par, d1, np.zeros(cube.size + 1, np.int64))
            wrong = np.nonzero((d1 != d0).ravel()[:min(n0, n1)])[0]
            first = int(wrong[0]) if len(wrong) else -1
            loc_ok = float(first >= 0 and first // nx == dg['g_fail'] and first % nx <= dg['c_max'] and int(flips[0]) <= dg['p_hi2'])
            lo_ok = float(dg['c_lo'] <= first % nx and dg['p_lo2'] <= int(flips[0]))
        rows.append({
            'dataset': dataset, 'scenario': scen, 'trial': trial, 'seed': seed, 'protected_metadata': int(protected),
            'crop_z0': origin[0], 'crop_y0': origin[1], 'crop_x0': origin[2], 'nz': nz, 'ny': ny, 'nx': nx,
            'stream_bits': s.nbits, 'metadata_bits': int(mbits.size) if stride == 1 else int(keep.sum()) * (mbits.size // len(s.row_crc)), 'metadata_overhead_pct': 100.0 * (mbits.size if stride == 1 else int(keep.sum()) * (mbits.size // len(s.row_crc))) / s.nbits, 'record_stride': stride,
            'n_stream_flips': int(len(flips)), 'n_meta_flips': int(n_meta),
            'stream_flips': ' '.join(map(str, flips.tolist())), 'meta_flips': ' '.join(map(str, mflips.tolist())),
            'receiver_status': r['status'], 'detected': int(r['status'] != 'clean'), 'n_corrections': len(r['events']),
            'n_joint_events': sum(1 for e in r['events'] if e.get('kind')),
            'joint_ratio': max([e['ratio'] for e in r['events'] if e.get('ratio') is not None], default=float('nan')),
            'diag_used': int(dg is not None), 'diag_aligned': float('nan') if dg is None or dg['aligned'] is None else float(dg['aligned']),
            'diag_applied': float('nan') if dg is None else float(dg['applied']),
            'diag_S_cols': float('nan') if dg is None else dg['S_cols'],
            'diag_span_full': float('nan') if dg is None else dg['span_full'],
            'diag_span_narrow': float('nan') if dg is None else dg['span_narrow'],
            'diag_fallback': float('nan') if dg is None else float(dg['fallback']), 'diag_loc_ok': loc_ok, 'diag_lo_ok': lo_ok,
            'diag_fallback_lower': float('nan') if dg is None else float(dg['fallback_lower']),
            'ambiguous': int(any(e['n_pass'] > 1 for e in r['events'])), 'n_false_alarm_rows': len(r['false_alarms']),
            'second_pass': int(r.get('second_pass', False)), 'first_status': r.get('first_status', r['status']),
            'backtracked': int(bool(r.get('backtracked', False))),
            'hypotheses_tested': r['tested'], 'recover_seconds': dt, 'exact': int(exact),
            'outcome': classify(len(flips), exact, r['status']),
            'rec_psnr_db': q['psnr_db'], 'rec_ssim': q['ssim'], 'rec_sam_deg': q['sam_deg'], 'rec_frac_wrong': q['frac_wrong'],
            'base_psnr_db': base_q['psnr_db'], 'base_ssim': base_q['ssim'], 'base_sam_deg': base_q['sam_deg'],
            'base_frac_wrong': base_q['frac_wrong'],
        })
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(df):
    import pandas as pd
    out = []
    for (ds, sc, prot), g in df.groupby(['dataset', 'scenario', 'protected_metadata']):
        n = len(g)
        row = {'dataset': ds, 'scenario': sc, 'protected': prot, 'n': n,
               'overhead_pct': g.metadata_overhead_pct.mean()}
        for o in ('exact', 'miscorrected', 'unrecovered', 'intact_ok', 'damaged'):
            k = int((g.outcome == o).sum())
            if k or o in ('exact', 'intact_ok'):
                lo, hi = wilson(k, n)
                row[o] = k / n
                row[o + '_ci'] = f'[{lo:.3f},{hi:.3f}]'
        fin = lambda c: g[c].replace([np.inf], np.nan)
        row['rec_psnr_median'] = float(np.nanmedian(fin('rec_psnr_db'))) if np.isfinite(g.rec_psnr_db).any() else float('inf')
        row['base_psnr_median'] = float(np.nanmedian(fin('base_psnr_db'))) if np.isfinite(g.base_psnr_db).any() else float('inf')
        row['rec_ssim_mean'] = g.rec_ssim.mean(); row['base_ssim_mean'] = g.base_ssim.mean()
        row['rec_sam_mean'] = g.rec_sam_deg.mean(); row['base_sam_mean'] = g.base_sam_deg.mean()
        row['hyp_mean'] = g.hypotheses_tested.mean(); row['sec_mean'] = g.recover_seconds.mean()
        out.append(row)
    return pd.DataFrame(out)


def git_info():
    try:
        h = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'edac_v2'], capture_output=True, text=True,
                                    cwd=Path(__file__).parent).stdout.strip())
        return {'commit': h, 'edac_v2_uncommitted_changes': dirty}
    except Exception:
        return {'commit': None}


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', nargs='+', default=['indian_pines'])
    ap.add_argument('--scenarios', nargs='+', default=['single'], choices=list(SCENARIOS))
    ap.add_argument('--trials', type=int, default=100, help='trials per dataset and scenario')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--crop', type=int, nargs=3, default=[6, 101, 101], metavar=('NZ', 'NY', 'NX'))
    ap.add_argument('--Lmax', type=int, default=10)
    ap.add_argument('--confirm', type=int, default=1)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default='results/run')
    ap.add_argument('--P', type=int, default=3)
    ap.add_argument('--step6', action='store_true', help='enable the joint two-error search + energy selection (Step 6)')
    ap.add_argument('--tau', type=float, default=None, help='Step 6: reject candidates whose residual cost exceeds (1+tau) x reference')
    ap.add_argument('--L2max', type=int, default=6)
    ap.add_argument('--adaptive', action='store_true', help='NOT used in the paper: adaptive weights (omega=13, nu in [-1,3]); the diagonal pass is then impossible')
    ap.add_argument('--no-diag', action='store_true', help='switch the diagonal pass off (it runs by default whenever the weights are static)')
    ap.add_argument('--protected-only', action='store_true', help='skip the plain-metadata run of every trial')
    ap.add_argument('--Lsame', type=int, default=2)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    params = C.CodecParams(P=a.P) if a.adaptive else C.CodecParams(P=a.P, omega=4, vmin=6, vmax=9)   # static weights by default
    params_dict = {k: getattr(params, k) for k in params.__dataclass_fields__}
    rkw = {'step6': True, 'tau': a.tau, 'L2max': a.L2max, 'Lsame': a.Lsame} if a.step6 else {}
    rkw['diag'] = False if a.no_diag else 'auto'
    if a.protected_only:
        rkw['_protected_only'] = True
    jobs = [(d, di, t, a.seed, sc, tuple(a.crop), a.Lmax, a.confirm, params_dict, rkw)
            for di, d in enumerate(a.datasets) for sc in a.scenarios for t in range(a.trials)]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, rr in enumerate(ex.map(run_trial, jobs, chunksize=4)):
            rows.extend(rr)
            if (i + 1) % max(1, len(jobs) // 10) == 0:
                print(f'  {i + 1}/{len(jobs)} trials  ({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'trials.csv', index=False)
    summ = summarize(df)
    summ.to_csv(out / 'summary.csv', index=False)
    manifest = {'args': vars(a), 'codec_params': params_dict, 'seconds': time.time() - t0, 'python': sys.version,
                'platform': platform.platform(), 'numpy': np.__version__, 'git': git_info(),
                'scenarios': {k: v[0] for k, v in SCENARIOS.items() if k in a.scenarios}, 'n_records': len(df)}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=str), encoding='utf-8')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(summ.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print(f'wrote {out}/trials.csv, summary.csv, manifest.json  ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
