"""Fixed-length validation metadata: one record per (band, row) = global row g.

record = T_ref (D bits: the reconstructed reference sample of the row) | CRC-16 over the row's mapped indices | [CRC-8 record check]

Fixed-length records mean that a flipped metadata bit corrupts at most ONE record (no desynchronisation, unlike the
variable-length coding of the legacy pipeline). With `protected=True` each record carries an 8-bit check (CRC-8, poly 0x07,
Hamming distance >= 3 for these lengths: all 1- and 2-bit errors inside a record are detected); a record whose check fails is
declared *invalid* (erased) and is not used for validation.
"""
from dataclasses import dataclass

import numpy as np

_CRC8_POLY = 0x07


def _crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ _CRC8_POLY) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


@dataclass
class Metadata:
    tref: np.ndarray          # int64 per global row
    crc: np.ndarray           # int64 per global row (CRC of crc_width bits)
    valid: np.ndarray         # uint8 per global row (1 = usable)
    protected: bool
    D: int = 16

    @property
    def record_bits(self):
        return 32 + (8 if self.protected else 0)

    def copy(self):
        return Metadata(self.tref.copy(), self.crc.copy(), self.valid.copy(), self.protected, self.D)


def serialize(tref, crc, protected, D=16, crc_width=16):
    """-> uint8 bit array (MSB first), one record after another. The 32 data bits of a record are the reference-sample bits
    followed by the CRC: value = (tref << crc_width) | crc (for crc_width = 16: 16-bit sample, then CRC-16)."""
    assert D == 16, 'byte-aligned layout implemented for D = 16'
    n = len(tref)
    rec_bytes = 5 if protected else 4
    v = (np.asarray(tref, dtype=np.int64) << crc_width) | np.asarray(crc, dtype=np.int64)
    buf = np.zeros((n, rec_bytes), dtype=np.uint8)
    for k in range(4):
        buf[:, k] = (v >> (24 - 8 * k)) & 0xFF
    if protected:
        for g in range(n):
            buf[g, 4] = _crc8(bytes(buf[g, :4].tolist()))
    return np.unpackbits(buf.reshape(-1))


def parse(bits, n_rows, protected, D=16, crc_width=16):
    """Inverse of serialize for a (possibly corrupted) bit array -> Metadata."""
    rec_bytes = 5 if protected else 4
    buf = np.packbits(bits.astype(np.uint8)).reshape(n_rows, rec_bytes)
    v = np.zeros(n_rows, dtype=np.int64)
    for k in range(4):
        v = (v << 8) | buf[:, k].astype(np.int64)
    crc = v & ((1 << crc_width) - 1) if crc_width < 32 else v
    tref = v >> crc_width if crc_width < 32 else np.zeros(n_rows, dtype=np.int64)
    valid = np.ones(n_rows, dtype=np.uint8)
    if protected:
        for g in range(n_rows):
            if _crc8(bytes(buf[g, :4].tolist())) != buf[g, 4]:
                valid[g] = 0
    return Metadata(tref, crc, valid, protected, D)


def build(stream, protected):
    """Metadata of a stream: (Metadata (error-free), serialized bit array)."""
    cw = stream.params.crc_width
    assert cw + stream.params.ref_bits == 32, 'records of 32 data bits'
    bits = serialize(stream.row_tref, stream.row_crc, protected, stream.params.D, cw)
    return parse(bits, len(stream.row_crc), protected, stream.params.D, cw), bits
