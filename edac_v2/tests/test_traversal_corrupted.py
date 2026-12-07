"""The row-major and the diagonal-major reconstruction agree also for a corrupted stream.

For the codec parameters of the experiments (omega=4, nu in [6, 9]) the reconstruction is a function of the array of mapped
indices alone, whatever the order in which the samples are visited. A flipped bit changes that array (and, if the entropy
decoder loses synchronization, every index after it), but both orders still reconstruct the same samples from it.
"""
import numpy as np
import pytest

from edac_v2 import codec as C, stream

EXPERIMENT = dict(omega=4, vmin=6, vmax=9)          # codec parameters of the experiments (Section 2.7)


def smooth_cube(rng, nz, ny, nx, base=2000, noise=6):
    y, x = np.mgrid[0:ny, 0:nx]
    img = base + 300 * np.sin(x / 7.0) + 200 * np.cos(y / 5.0)
    cube = np.stack([img * (1 + 0.03 * z) + rng.normal(0, noise, img.shape) for z in range(nz)])
    return np.clip(np.rint(cube), 0, 65535).astype(np.int64)


@pytest.mark.parametrize('P', [0, 3])
def test_both_orders_reconstruct_the_same_samples_from_a_corrupted_stream(P):
    rng = np.random.default_rng(40 + P)
    cube = smooth_cube(rng, 4, 17, 13)
    s = stream.encode(cube, C.CodecParams(P=P, **EXPERIMENT))
    nz, ny, nx = s.shape
    compared = corrupted = 0
    for p in rng.choice(s.nbits, size=40, replace=False):
        bits = s.bits.copy()
        bits[p] ^= 1
        # row-major: entropy decoding and reconstruction row by row, as the receiver decodes
        raster = np.zeros(s.shape, np.int64)
        rows, _ = C.decode_all(bits, bits.shape[0], s.par, raster)
        # diagonal-major: the same stream parsed once into mapped indices, then reconstructed band by band by anti-diagonals
        delta = np.zeros(s.shape, np.int64)
        pos = np.zeros(nz * ny * nx + 1, np.int64)
        n = C.entropy_decode(bits, bits.shape[0], s.par, delta, pos)
        if rows < nz * ny or n < cube.size:             # the corrupted stream ran out of bits: no complete array to compare
            continue
        diag = np.zeros(s.shape, np.int64)
        dcen = np.zeros(s.shape, np.int64)
        for z in range(nz):
            C.diag_band(z, delta, diag, dcen, s.par)
        assert np.array_equal(raster, diag), f'flip at bit {p}'
        compared += 1
        corrupted += int(not np.array_equal(raster, cube))
    assert compared >= 20 and corrupted >= 10          # the comparison covers many streams with wrong samples
