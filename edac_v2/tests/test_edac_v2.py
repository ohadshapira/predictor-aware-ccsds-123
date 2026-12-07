"""Unit / integration tests for edac_v2.  Run:  python -m pytest edac_v2/tests -q"""
import itertools

import numpy as np
import pytest

from edac_v2 import backtrack, codec as C, data, errors, metadata, metrics, recover, stream
from edac_v2.tests.reference_codec import encode_reference


def smooth_cube(rng, nz, ny, nx, base=2000, noise=6):
    y, x = np.mgrid[0:ny, 0:nx]
    img = base + 300 * np.sin(x / 7.0) + 200 * np.cos(y / 5.0)
    cube = np.stack([img * (1 + 0.03 * z) + rng.normal(0, noise, img.shape) for z in range(nz)])
    return np.clip(np.rint(cube), 0, 65535).astype(np.int64)


# ------------------------------------------------------------------ codec
@pytest.mark.parametrize('shape', [(1, 5, 7), (3, 9, 11), (5, 12, 8), (6, 20, 20)])
@pytest.mark.parametrize('P', [0, 1, 3])
def test_roundtrip_lossless(shape, P):
    rng = np.random.default_rng(shape[0] * 100 + P)
    cube = smooth_cube(rng, *shape)
    s = stream.encode(cube, C.CodecParams(P=P))
    rec, done, inv = stream.decode_full(s.bits, s.shape, s.params)
    assert np.array_equal(rec, cube) and done == shape[0] * shape[1] and inv == 0
    assert s.row_start[0] == 0 and s.row_start[-1] == s.nbits and np.all(np.diff(s.row_start) > 0)


def test_roundtrip_extreme_values_and_noise():
    rng = np.random.default_rng(3)
    for cube in (rng.integers(0, 65536, (3, 10, 10)).astype(np.int64),       # white noise: exercises the escape code
                 np.zeros((2, 6, 6), np.int64), np.full((2, 6, 6), 65535, np.int64),
                 np.tile(np.array([0, 65535]), 18).reshape(1, 6, 6).astype(np.int64)):
        s = stream.encode(cube)
        rec, _, inv = stream.decode_full(s.bits, s.shape, s.params)
        assert np.array_equal(rec, cube) and inv == 0


@pytest.mark.parametrize('P', [0, 2, 3])
def test_matches_independent_reference_bit_for_bit(P):
    rng = np.random.default_rng(10 + P)
    cube = smooth_cube(rng, 4, 14, 13, noise=40)
    cube[1, 3, 3] = 0; cube[2, 5, 5] = 65535                                   # force large residuals / clipping
    ref = encode_reference(cube.tolist(), P=P)
    s = stream.encode(cube, C.CodecParams(P=P))
    assert s.bits.tolist() == ref


def test_weight_adaptation_is_active_at_D16():
    """Regression for tracker E-03: with D=16 the weights must actually adapt (they were inert at D=32 in the legacy code)."""
    rng = np.random.default_rng(5)
    cube = smooth_cube(rng, 2, 16, 16)
    p16 = stream.encode(cube, C.CodecParams(vmin=-6, vmax=-6, omega=8)).nbits        # strong adaptation
    p_slow = stream.encode(cube, C.CodecParams(vmin=9, vmax=9, omega=8)).nbits       # almost frozen weights
    assert p16 != p_slow


def test_decoder_is_tolerant_to_truncation_and_garbage():
    rng = np.random.default_rng(1)
    cube = smooth_cube(rng, 3, 10, 10)
    s = stream.encode(cube)
    rec, done, _ = stream.decode_full(s.bits[: s.nbits // 2], s.shape, s.params)
    assert 0 < done < 30
    junk = rng.integers(0, 2, s.nbits).astype(np.uint8)
    stream.decode_full(junk, s.shape, s.params)                                   # must not crash


# ------------------------------------------------------------------ CRC / metadata
def test_crc16_ccitt_false_check_value():
    crc = 0xFFFF
    for b in b'123456789':
        crc = C.crc_update(crc, b, 8, 16, 0x1021)
    assert crc == 0x29B1


def test_crc8_check_value():
    assert metadata._crc8(b'123456789') == 0xF4


def test_metadata_roundtrip_and_overhead():
    rng = np.random.default_rng(2)
    s = stream.encode(smooth_cube(rng, 3, 12, 12))
    for prot in (False, True):
        m, bits = metadata.build(s, prot)
        assert bits.size == len(s.row_crc) * m.record_bits and m.valid.all()
        assert np.array_equal(m.tref, s.row_tref) and np.array_equal(m.crc, s.row_crc)


def test_protected_record_detects_every_1_and_2_bit_error():
    m0, bits0 = metadata.serialize(np.array([0xABCD]), np.array([0x1234]), True), None
    base = metadata.serialize(np.array([0xABCD]), np.array([0x1234]), True)
    n = base.size
    for k in (1, 2):
        for pos in itertools.combinations(range(n), k):
            b = base.copy(); b[list(pos)] ^= 1
            assert metadata.parse(b, 1, True).valid[0] == 0, pos


# ------------------------------------------------------------------ error models and metrics
def test_error_models():
    rng = np.random.default_rng(0)
    b = errors.burst(rng, 1000, 10, 'standard')
    assert b.min() >= 0 and b.max() < 1000 and b[-1] - b[0] == 9 and len(b) >= 2
    mb = errors.multi_burst(rng, 5000, 3, 8)
    assert len(errors.multi_burst(np.random.default_rng(1), 5000, 3, 8)) >= 6 and len(mb) >= 6
    k = errors.k_flips(rng, 100, 5)
    assert len(set(k.tolist())) == 5
    assert np.array_equal(errors.single(np.random.default_rng(9), 100), errors.single(np.random.default_rng(9), 100))
    assert errors.apply(np.zeros(5, np.uint8), np.array([1, 3])).tolist() == [0, 1, 0, 1, 0]


def test_metrics_known_values():
    a = np.full((2, 8, 8), 100, np.int64)
    assert metrics.quality(a, a, 16) == {'psnr_db': float('inf'), 'ssim': 1.0, 'sam_deg': 0.0, 'pixels_wrong': 0, 'frac_wrong': 0.0}
    assert metrics.psnr(a, a + 1, 255) == pytest.approx(10 * np.log10(255 ** 2), abs=1e-9)
    v = np.stack([np.arange(1, 6), np.arange(1, 6)]).astype(np.int64).reshape(5, 1, 2)
    assert metrics.sam_degrees(v, 3 * v) == pytest.approx(0.0, abs=1e-6)               # scaling does not change the angle
    o1 = np.zeros((2, 1, 1), np.int64); o1[0] = 5
    o2 = np.zeros((2, 1, 1), np.int64); o2[1] = 5
    assert metrics.sam_degrees(o1, o2) == pytest.approx(90.0)


# ------------------------------------------------------------------ recovery
@pytest.fixture(scope='module')
def setup():
    rng = np.random.default_rng(42)
    cube = smooth_cube(rng, 4, 30, 30, noise=25)
    s = stream.encode(cube)
    return cube, s, metadata.build(s, False)[0], metadata.serialize(s.row_tref, s.row_crc, False)


def run(s, meta, rx, **kw):
    return recover.recover(rx, s.shape, s.params, meta, s.ref_cols, **kw)


def test_no_error_is_clean(setup):
    cube, s, meta, _ = setup
    r = run(s, meta, s.bits)
    assert r['status'] == 'clean' and not r['events'] and np.array_equal(r['bits'], s.bits)


def test_single_bit_errors_recovered_exactly(setup):
    cube, s, meta, _ = setup
    rng = np.random.default_rng(7)
    for _ in range(60):
        f = errors.single(rng, s.nbits)
        r = run(s, meta, errors.apply(s.bits, f))
        assert r['status'] == 'recovered' and np.array_equal(r['bits'], s.bits), f


def test_every_bit_of_a_row_can_be_recovered(setup):
    """exhaustive over all bit positions of one row (including the first/last bits and a band start)."""
    cube, s, meta, _ = setup
    for g in (0, 7, 31):
        for p in range(int(s.row_start[g]), int(s.row_start[g + 1])):
            r = run(s, meta, errors.apply(s.bits, np.array([p])))
            assert np.array_equal(r['bits'], s.bits), (g, p)


def test_two_separated_single_flips_sequential(setup):
    cube, s, meta, _ = setup
    rng = np.random.default_rng(8)
    ok = 0
    for _ in range(30):
        f = errors.k_flips(rng, s.nbits, 2)
        r = run(s, meta, errors.apply(s.bits, f))
        ok += np.array_equal(r['bits'], s.bits)
    assert ok >= 28


def test_burst_recovery_up_to_L8(setup):
    cube, s, meta, _ = setup
    rng = np.random.default_rng(9)
    ok = 0
    for _ in range(20):
        f = errors.burst(rng, s.nbits, 8, 'standard')
        r = run(s, meta, errors.apply(s.bits, f), Lmax=8)
        ok += np.array_equal(r['bits'], s.bits)
    assert ok >= 19


def test_corrupted_plain_metadata_never_damages_an_intact_stream(setup):
    cube, s, meta, mbits = setup
    rng = np.random.default_rng(11)
    for _ in range(25):
        mb = errors.apply(mbits, errors.single(rng, mbits.size))
        m = metadata.parse(mb, len(s.row_crc), False)
        r = run(s, m, s.bits)
        assert np.array_equal(r['bits'], s.bits) or r['status'] in ('recovered',)     # corrected only if a hypothesis validates
        # a miscorrection would require a 32-bit collision; it must not be observed here
        assert np.array_equal(r['bits'], s.bits)


def test_protected_metadata_erases_corrupted_record_and_still_recovers():
    rng = np.random.default_rng(12)
    cube = smooth_cube(rng, 3, 30, 30, noise=25)
    s = stream.encode(cube)
    meta, mbits = metadata.build(s, True)
    for _ in range(10):
        mb = errors.apply(mbits, errors.single(rng, mbits.size))
        m = metadata.parse(mb, len(s.row_crc), True)
        assert m.valid.sum() == len(s.row_crc) - 1
        f = errors.single(rng, s.nbits)
        r = run(s, m, errors.apply(s.bits, f))
        assert np.array_equal(r['bits'], s.bits)


def test_quality_xyz_matches_quality_on_transposed_cubes():
    rng = np.random.default_rng(4)
    a = rng.integers(0, 3000, (4, 12, 9)).astype(np.int64)                   # (z, y, x)
    b = a + rng.integers(-5, 6, a.shape)
    q1 = metrics.quality(a, b, 16)
    q2 = metrics.quality_xyz(np.transpose(a, (2, 1, 0)), np.transpose(b, (2, 1, 0)), 16)
    assert q1 == q2


def test_ssim_and_sam_react_to_damage():
    rng = np.random.default_rng(6)
    a = smooth_cube(rng, 3, 24, 24, noise=3)
    small = a + rng.integers(-2, 3, a.shape)
    big = a + rng.integers(-800, 801, a.shape)
    qs, qb = metrics.quality(a, small, 16), metrics.quality(a, big, 16)
    assert qs['psnr_db'] > qb['psnr_db'] and qs['ssim'] > qb['ssim'] and qs['sam_deg'] < qb['sam_deg']
    assert 0.0 <= qb['ssim'] <= 1.0 and qb['sam_deg'] > 0
    huge = a.copy(); huge[0, 0, 0] = 10 ** 9                                   # legacy decoders can produce overflow values: clipped
    assert np.isfinite(metrics.quality(a, huge, 16)['psnr_db'])


# ------------------------------------------------------------------ Step 6: joint two-error search
@pytest.fixture(scope='module')
def step6_case():
    rng = np.random.default_rng(31)
    cube = smooth_cube(rng, 3, 40, 40)
    s = stream.encode(cube, C.CodecParams())
    m, _ = metadata.build(s, True)
    return s, m


def _run(s, m, flips, **kw):
    rx = errors.apply(s.bits, np.array(sorted(flips)))
    return recover.recover(rx, s.shape, s.params, m, s.ref_cols, **kw)


@pytest.mark.parametrize('offsets', [(20, 120), (10, 60), (30, 200), (40, 100), (5, 150), (50, 90)])
def test_two_errors_same_row_fail_without_step6_and_recover_with_it(step6_case, offsets):
    s, m = step6_case
    g = 60
    flips = [s.row_start[g] + offsets[0], s.row_start[g] + offsets[1]]
    assert not np.array_equal(_run(s, m, flips)['bits'], s.bits)               # structural limit of the single-cluster search
    r = _run(s, m, flips, step6=True)
    assert np.array_equal(r['bits'], s.bits) and r['events'][0]['kind'] == 'same-row'


@pytest.mark.xfail(strict=True, reason='known limitation: the single-burst search accepts a spurious 4-flip burst (CRC-16 '
                   'collision among ~2e5 hypotheses), so the joint search is never reached; needs stronger check bits')
def test_known_limitation_spurious_single_burst_masks_joint_search(step6_case):
    s, m = step6_case
    g = 70
    flips = [s.row_start[g] + 20, s.row_start[g] + 120]
    assert np.array_equal(_run(s, m, flips, step6=True)['bits'], s.bits)


def test_two_errors_in_adjacent_rows_recover_with_step6(step6_case):
    s, m = step6_case
    g = 70
    flips = [s.row_start[g] + 30, s.row_start[g + 1] + 60]
    assert not np.array_equal(_run(s, m, flips)['bits'], s.bits)
    r = _run(s, m, flips, step6=True)
    assert np.array_equal(r['bits'], s.bits) and r['events'][0]['kind'] == 'adjacent'


def test_step6_does_not_change_single_cluster_or_clean_behaviour(step6_case):
    s, m = step6_case
    clean = recover.recover(s.bits.copy(), s.shape, s.params, m, s.ref_cols, step6=True)
    assert clean['status'] == 'clean' and np.array_equal(clean['bits'], s.bits)
    f = [s.row_start[50] + 77]
    a, b = _run(s, m, f), _run(s, m, f, step6=True)
    assert np.array_equal(a['bits'], b['bits']) and np.array_equal(b['bits'], s.bits) and a['events'] and not b['events'][0].get('kind')


def test_row_cost_output_matches_mapped_index_bit_lengths(step6_case):
    s, m = step6_case
    st = np.zeros(3, np.int64); W = np.zeros(3 + s.params.P, np.int64)
    recon = np.zeros(s.shape, np.int64); dcen = np.zeros(s.shape, np.int64); out = np.zeros(5, np.int64)
    C.row_kernel(1, 0, 0, np.zeros((1, 1, 1), np.int64), recon, dcen, W, st, s.bits, s.nbits, s.par, -1, -1, out)
    assert out[3] > 0 and st[0] == s.row_start[1]


# ------------------------------------------------------------------ diagonal-major pass (static weights)
STATIC = dict(omega=4, vmin=6, vmax=9)


def _delta(s, bits):
    nz, ny, nx = s.shape
    d = np.zeros(s.shape, np.int64); pos = np.zeros(nz * ny * nx + 1, np.int64)
    n = C.entropy_decode(bits, bits.shape[0], s.par, d, pos)
    return d, pos, n


@pytest.mark.parametrize('P', [0, 1, 3])
def test_diagonal_reconstruction_equals_raster_for_static_weights(P):
    rng = np.random.default_rng(10 + P)
    cube = smooth_cube(rng, 4, 17, 13)
    params = C.CodecParams(P=P, **STATIC)
    assert params.static_weights
    s = stream.encode(cube, params)
    assert C.weight_activity(s.bits, s.nbits, s.par) == 0
    d, pos, n = _delta(s, s.bits)
    assert n == cube.size and pos[n] == s.nbits
    rec = np.zeros(s.shape, np.int64); dc = np.zeros(s.shape, np.int64)
    for z in range(s.shape[0]):
        C.diag_band(z, d, rec, dc, s.par)
    assert np.array_equal(rec, cube)


def test_static_weights_hold_for_extreme_data():
    rng = np.random.default_rng(12)
    cube = rng.integers(0, 65536, (3, 12, 12)).astype(np.int64)                     # worst case: full-range noise
    cube[:, ::2, ::3] = 65535; cube[:, 1::2, 1::3] = 0
    s = stream.encode(cube, C.CodecParams(**STATIC))
    assert C.weight_activity(s.bits, s.nbits, s.par) == 0


def test_diagonal_reconstruction_is_wrong_for_adaptive_weights_and_refused_by_receiver():
    rng = np.random.default_rng(13)
    cube = smooth_cube(rng, 3, 20, 20)
    params = C.CodecParams()
    assert not params.static_weights
    s = stream.encode(cube, params)
    assert C.weight_activity(s.bits, s.nbits, s.par) > 0
    d, _, _ = _delta(s, s.bits)
    rec = np.zeros(s.shape, np.int64); dc = np.zeros(s.shape, np.int64)
    for z in range(s.shape[0]):
        C.diag_band(z, d, rec, dc, s.par)
    assert not np.array_equal(rec, cube)
    m, _ = metadata.build(s, True)
    with pytest.raises(ValueError):
        recover.recover(s.bits.copy(), s.shape, params, m, s.ref_cols, diag=True)


def test_diagonal_localization_is_sound_and_recovery_exact():
    rng = np.random.default_rng(14)
    cube = smooth_cube(rng, 3, 30, 30)
    params = C.CodecParams(**STATIC)
    s = stream.encode(cube, params)
    m, _ = metadata.build(s, True)
    d0, _, _ = _delta(s, s.bits)
    applied = 0
    for k in range(40):
        fl = errors.single(rng, s.nbits)
        rx = errors.apply(s.bits, fl)
        r = recover.recover(rx, s.shape, params, m, s.ref_cols, diag=True)
        assert np.array_equal(r['bits'], s.bits)
        info = r['diag'][0]
        if info['applied']:
            applied += 1
            d1, _, n = _delta(s, rx)
            wrong = np.nonzero((d1 != d0).ravel()[:n])[0]
            first = int(wrong[0])
            nz, ny, nx = s.shape
            assert first // nx == info['g_fail'], 'first wrong sample must be in the first failing row'
            assert first % nx <= info['c_max'], 'first wrong sample must not be after the last suspect column (sound bound)'
            assert int(fl[0]) <= info['p_hi2'], 'first corrupted bit must not be after the narrowed span (sound bound)'
            assert info['span_narrow'] <= info['span_full']
    assert applied >= 5


def test_diagonal_pass_runs_automatically_on_every_failure_with_static_weights_only():
    rng = np.random.default_rng(15)
    cube = smooth_cube(rng, 3, 30, 30)
    for params, expect_diag in ((C.CodecParams(**STATIC), True), (C.CodecParams(), False)):
        s = stream.encode(cube, params)
        m, _ = metadata.build(s, True)
        ran, aligned_seen, misaligned_seen = 0, False, False
        for k in range(30):
            rx = errors.apply(s.bits, errors.single(rng, s.nbits))
            r = recover.recover(rx, s.shape, params, m, s.ref_cols)            # default: diag='auto'
            assert np.array_equal(r['bits'], s.bits)
            if r['diag']:
                ran += 1
                aligned_seen |= bool(r['diag'][0]['aligned']); misaligned_seen |= not r['diag'][0]['aligned']
                assert r['diag'][0]['ran'] or r['diag'][0]['aligned'] is None
        assert (ran > 0) == expect_diag
        if expect_diag:
            assert aligned_seen and misaligned_seen                             # it also runs when the decoder lost synchronization
    clean = recover.recover(s.bits.copy(), s.shape, params, m, s.ref_cols)
    assert clean['diag'] == []                                                  # no failure, no diagonal pass


# ------------------------------------------------------------------------- second pass (K = 2, then K = 1 if the receiver gives up)
REC24 = dict(crc_width=24, crc_poly=0x864CFB, ref_bits=8)
FINAL_KW = dict(step6='protected_only', L2max=6, Lsame=2, diag='auto')


def _two_flips(s, rng, gap):
    """One flipped bit in row g and one in row g + gap."""
    nrows = len(s.row_start) - 1
    g = int(rng.integers(2, nrows - gap - 4))
    return np.array([int(rng.integers(s.row_start[r], s.row_start[r + 1])) for r in (g, g + gap)])


@pytest.fixture(scope='module')
def gap_case():
    rng = np.random.default_rng(90)
    params = C.CodecParams(**STATIC, **REC24)
    s = stream.encode(smooth_cube(rng, 2, 30, 30), params)
    return s, params


def test_second_pass_recovers_errors_two_rows_apart(gap_case):
    s, params = gap_case
    m, _ = metadata.build(s, True)
    rng = np.random.default_rng(91)
    one_pass_failed = 0
    for _ in range(25):
        rx = errors.apply(s.bits, _two_flips(s, rng, 2))
        r1 = backtrack.recover_bt(rx, s.shape, params, m, s.ref_cols, confirm=2, bt_budget=200_000, **FINAL_KW)
        r2 = backtrack.recover_two_pass(rx, s.shape, params, m, s.ref_cols, confirm=2, bt_budget=200_000, **FINAL_KW)
        if r1['status'] in ('unrecovered', 'budget'):
            one_pass_failed += 1
            assert r2['second_pass'] and r2['first_status'] == r1['status']
            assert np.array_equal(r2['bits'], s.bits)
        else:
            assert not r2['second_pass'] and np.array_equal(r1['bits'], r2['bits'])
    assert one_pass_failed >= 3              # the defect is real: two confirmation rows alone do not handle this distance


def test_second_pass_never_changes_a_result_that_the_first_pass_reports_as_success(gap_case):
    s, params = gap_case
    m, _ = metadata.build(s, True)
    rng = np.random.default_rng(92)
    cases = [s.bits.copy()] + [errors.apply(s.bits, _two_flips(s, rng, gap)) for gap in (0, 1, 3, 6) for _ in range(4)]
    for rx in cases:
        r1 = backtrack.recover_bt(rx, s.shape, params, m, s.ref_cols, confirm=2, bt_budget=200_000, **FINAL_KW)
        r2 = backtrack.recover_two_pass(rx, s.shape, params, m, s.ref_cols, confirm=2, bt_budget=200_000, **FINAL_KW)
        if r1['status'] not in ('unrecovered', 'budget'):
            assert not r2['second_pass'] and r2['status'] == r1['status'] and np.array_equal(r1['bits'], r2['bits'])


def test_second_pass_is_not_used_with_plain_records(gap_case):
    s, params = gap_case
    m, _ = metadata.build(s, False)
    rng = np.random.default_rng(93)
    for _ in range(12):
        rx = errors.apply(s.bits, _two_flips(s, rng, 2))
        r1 = backtrack.recover_bt(rx, s.shape, params, m, s.ref_cols, confirm=2, bt_budget=200_000, **FINAL_KW)
        r2 = backtrack.recover_two_pass(rx, s.shape, params, m, s.ref_cols, confirm=2, bt_budget=200_000, **FINAL_KW)
        assert not r2['second_pass'] and r1['status'] == r2['status'] and np.array_equal(r1['bits'], r2['bits'])
