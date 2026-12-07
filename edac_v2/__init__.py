"""edac_v2 - reproducible bit-level error localisation / correction study for CCSDS 123.0-B-2 streams.

Modules: codec (numba CCSDS-123 lossless codec with row checkpoints), metadata (fixed-length validation records),
errors (seeded error models), recover (receiver: validation + hypothesis testing), metrics, data, experiment (CLI).
"""
