"""Scene loading and seeded random cropping. Crops are returned as int64 arrays (NZ, NY, NX) with values in [0, 2^16 - 1]; scenes are stored as uint16.

Signed scenes get a per-scene constant offset (-min) so that the unsigned codec can be used; the offset does not change
any statistic relevant to error recovery. Scenes live under Data/ (see README); nothing is downloaded here.
"""
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1] / 'Data'

MAT = {
    'indian_pines': ('AVIRIS/Indian_pines/Indian_pines.mat', 'indian_pines'),
    'salinas': ('AVIRIS/Salinas/Salinas.mat', 'salinas'),
    'ksc': ('AVIRIS/KSC/KSC.mat', 'KSC'),
    'pavia': ('AVIRIS/Pavia/Pavia.mat', 'pavia'),
    'cuprite': ('AVIRIS/Cuprite/Cuprite_f970619t01p02_r02_sc03.a.rfl.mat', 'X'),
    'botswana': ('AVIRIS/Botswana/Botswana.mat', 'Botswana'),
}
# CCSDS 123 test images: raw big-endian, layout (bands, lines, samples) as encoded in the file name
RAW = {
    'yellowstone_sc00': 'aviris_yellowstone_f060925t01p00r12_sc00.cal-s16be-224x512x677.raw',
    'yellowstone_sc10': 'aviris_yellowstone_f060925t01p00r12_sc10.cal-s16be-224x512x677.raw',
    'yellowstone_sc11': 'aviris_yellowstone_f060925t01p00r12_sc11.cal-s16be-224x512x677.raw',
    'yellowstone_sc18': 'aviris_yellowstone_f060925t01p00r12_sc18.cal-s16be-224x512x677.raw',
    'yellowstone_sc03': 'aviris_yellowstone_f060925t01p00r12_sc03.uncal-u16be-224x512x680.raw',
    'hawaii': 'aviris_hawaii_f011020t01p03r05_sc01.uncal-u16be-224x512x614.raw',
    'maine': 'aviris_maine_f030828t01p00r05_sc10.uncal-u16be-224x512x680.raw',
    # other instruments of the same test-image set (unsigned, memory-mapped, see load_scene)
    'casi_t0180': 'CASI/casi_t0180f07-raw-u16be-72x2852x405.raw',
    'casi_t0477': 'CASI/casi_t0477f06-raw-u16be-72x1225x406.raw',
    'hyperion_cuprite': 'Hyperion/Hyperion_Cuprite-level0-u16be-242x1024x256.raw',
    'hyperion_ertaale': 'Hyperion/Hyperion_ErtaAle-EO1H1680502010057110KF-level0-u16be-242x3187x256.raw',
    'hyperion_lakemonona': 'Hyperion/Hyperion_LakeMonona-EO1H0240302009166110PF-level0-u16be-242x3176x256.raw',
    'hyperion_mtsthelens': 'Hyperion/Hyperion_MtStHelens-EO1H0460282009231110KF-level0-u16be-242x3242x256.raw',
}


def _raw_path(fn):
    return ROOT / 'Ccsds123_testdata' / (fn if '/' in fn else 'AVIRIS/' + fn)
_cache = {}


def available():
    names = [n for n, (p, _) in MAT.items() if (ROOT / p).exists()]
    names += [n for n, f in RAW.items() if _raw_path(f).exists()]
    return names


def load_scene(name):
    """-> (scene as int64 array (NZ, NY, NX), offset applied)."""
    if name in _cache:
        return _cache[name]
    if name in MAT:
        rel, key = MAT[name]
        arr = sio.loadmat(str(ROOT / rel))[key]                       # (Y, X, Z)
        cube = np.transpose(arr, (2, 0, 1)).astype(np.int32)
    elif name in RAW:
        fn = RAW[name]
        nb, ny, nx = (int(v) for v in fn.split('-')[-1].split('.')[0].split('x'))
        if 's16be' not in fn:
            # unsigned 16-bit big-endian: memory-map, crops are converted on demand (scenes up to 400 MB)
            mm = np.memmap(_raw_path(fn), dtype='>u2', mode='r', shape=(nb, ny, nx))
            _cache.clear()
            _cache[name] = (mm, 0)
            return _cache[name]
        cube = np.fromfile(_raw_path(fn), dtype='>i2').reshape(nb, ny, nx).astype(np.int32)
    else:
        raise KeyError(name)
    offset = int(max(0, -cube.min()))
    cube = (cube + offset).astype(np.uint16)          # uint16 storage: big scenes stay small in memory
    assert cube.max() < (1 << 16)
    _cache.clear()                                    # keep at most ONE scene per process (workers handle one dataset at a time)
    _cache[name] = (cube, offset)
    return _cache[name]


def random_crop(rng, name, ny=101, nx=101, nz=6):
    """Seeded random (NZ, NY, NX) crop (contiguous bands). Returns (cube, (z0, y0, x0))."""
    scene, _ = load_scene(name)
    sz, sy, sx = scene.shape
    z0 = int(rng.integers(0, sz - nz + 1))
    y0 = int(rng.integers(0, sy - ny + 1))
    x0 = int(rng.integers(0, sx - nx + 1))
    return np.ascontiguousarray(scene[z0:z0 + nz, y0:y0 + ny, x0:x0 + nx]).astype(np.int64), (z0, y0, x0)
