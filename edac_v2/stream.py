"""Python-level API around the numba codec: encode a cube into a Stream, decode a (possibly corrupted) bit array."""
from dataclasses import dataclass

import numpy as np

from . import codec as C


@dataclass
class Stream:
    bits: np.ndarray          # uint8 0/1 array of the compressed body (length nbits)
    row_start: np.ndarray     # bit position of the start of every (band,row) = global row g = z*NY + y  (len NZ*NY+1)
    row_crc: np.ndarray       # CRC-16 over the row's mapped indices (the receiver recomputes it)
    row_tref: np.ndarray      # reconstructed reference sample of the row (at ref_cols[g])
    ref_cols: np.ndarray      # reference column of each global row
    shape: tuple              # (NZ, NY, NX)
    params: C.CodecParams

    @property
    def nbits(self):
        return int(self.bits.shape[0])

    @property
    def par(self):
        return self.params.array(*self.shape)


def reference_columns(nz, ny, nx, stride=10):
    """Staggered reference column per global row: the column moves by `stride` columns per row (cyclically)."""
    ys = np.arange(ny)
    cols = (nx - 1 - (stride * ys) % nx).astype(np.int64)
    return np.tile(cols, nz)


def encode(cube, params=None, ref_stride=10):
    """cube: integer array (NZ, NY, NX) with values in [0, 2^D - 1]."""
    params = params or C.CodecParams()
    cube = np.ascontiguousarray(cube, dtype=np.int64)
    nz, ny, nx = cube.shape
    assert cube.min() >= 0 and cube.max() < (1 << params.D), 'samples out of range for D'
    par = params.array(nz, ny, nx)
    cap = nz * ny * nx * (params.umax + params.D) + 64
    bits = np.zeros(cap, dtype=np.uint8)
    row_start = np.zeros(nz * ny + 1, dtype=np.int64)
    row_crc = np.zeros(nz * ny, dtype=np.int64)
    row_tref = np.zeros(nz * ny, dtype=np.int64)
    ref_cols = reference_columns(nz, ny, nx, ref_stride)
    nbits = C.encode_cube(cube, par, bits, row_start, row_crc, row_tref, ref_cols)
    return Stream(bits[:nbits].copy(), row_start, row_crc, row_tref, ref_cols, (nz, ny, nx), params)


def decode_full(bits, shape, params):
    """Tolerant decode of a (possibly corrupted) bit array. Returns (recon int64 cube, rows_decoded, invalid_samples)."""
    nz, ny, nx = shape
    recon = np.zeros(shape, dtype=np.int64)
    bits = np.ascontiguousarray(bits, dtype=np.uint8)
    done, invalid = C.decode_all(bits, int(bits.shape[0]), params.array(nz, ny, nx), recon)
    return recon, int(done), int(invalid)
