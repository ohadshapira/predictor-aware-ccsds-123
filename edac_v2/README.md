# edac_v2 - codec, records and receiver

Code of the experiments of the paper "Robust Ground-Side Error Localization and Correction for CCSDS 123.0-B-2 Hyperspectral
Small-Satellite Downlinks" (revised version). The scripts that ran and analysed the experiments are in `CEAS/tools/`; the root
`README.md` says which script and which result files belong to each table.

```
edac_v2/
  codec.py        CCSDS 123.0-B-2 lossless codec (sample-adaptive entropy coder, BSQ order, full prediction, wide
                  neighbour-oriented local sums), written from the Blue Book with numba; a checkpoint of the decoder state
                  per row; row checks; reconstruction in row-major and in diagonal-major order; the hypothesis searches
  stream.py       encode(cube) -> Stream ; decode_full(bits)   (tolerant to a corrupted stream)
  metadata.py     fixed-length records, one per row of a band: bits of the reference sample, row check (CRC),
                  and an optional 8-bit check of the record ("protected" record)
  errors.py       seeded error models: one flip, several independent flips, bursts, separated bursts
  recover.py      receiver: check of every row, diagonal pass, bit-level search with confirmation rows, joint search for
                  two error clusters, sequential recovery of several errors
  backtrack.py    backtracking (recover_bt) and the receiver with a second pass (recover_two_pass)
  metrics.py      bit-exactness, PSNR, SSIM, SAM
  data.py         loading of the 19 scenes and seeded random crops (the files are expected under Data/, see the root README)
  experiment.py   seeded runner -> trials.csv, summary.csv, manifest.json
  tools_roles.py  role of every bit of a stream in its codeword (used by the analysis scripts)
  tests/          pytest suite, with an independent literal reference encoder (bit-for-bit comparison)
```

## Tests

```powershell
pip install -r edac_v2/requirements.txt
python -m pytest edac_v2/tests -q
```

55 tests, about 40 s after the first compilation by numba: 54 pass and one is an expected failure (`xfail`). The expected
failure documents a known limit of the 16-bit row check of the earlier record. The tests need no data files.

## Parameters of the paper

The defaults of `codec.CodecParams` are **not** the parameters of the paper. The runs of the paper set them explicitly
(`CEAS/tools/run_final.py`, lines 31-44, used by `run_final2.py` and the `run_addendum*.py` scripts), and the protocol file
`results/E_N_protocol.json` records them:

| | Value |
|---|---|
| Codec (Section 2.7 of the paper) | `D=16, P=3, omega=4, vmin=6, vmax=9, tinc_log2=6, R=40, gamma0=1, gamma_star=6, kpp=3, umax=18` |
| Record of the paper (24+8) | `crc_width=24, crc_poly=0x864CFB, ref_bits=8`, protected by the 8-bit record check |
| Earlier record (16+16), development experiments | `crc_width=16, crc_poly=0x1021, ref_bits=16` (the class defaults) |
| Final receiver | `backtrack.recover_two_pass`: two confirmation rows, backtracking, joint search and second pass with protected records, diagonal pass (`FINAL` and `CONFIRM` in `run_final.py`) |

## Running an experiment

```powershell
python -m edac_v2.experiment --datasets indian_pines --scenarios single burst10_paper meta1 --trials 100 --seed 1 --out results/demo
```

`--scenarios`: `single k2 k3 k5 burst4 burst8 burst10 burst10_paper mburst2_L8 mburst3_L8 meta1 meta2 single+meta1 single+meta2`
(`burst10_paper` is the burst of random length of the paper). Every trial is run with plain and with protected records on the
same errors. All randomness derives from `--seed` (crop, stream errors, metadata errors); the manifest records the parameters,
the versions of the packages and the git commit.

This command line uses the codec parameters of the paper, but the 16+16 record, one confirmation row and no backtracking: it
is the runner of the development experiments. The final run and the follow-up experiments A to D of the paper were made with
`CEAS/tools/run_final2.py`, `run_addendum.py`, `run_addendum2.py` and `run_addendum3.py`, which call the same code with the
record and the receiver of the table above.

## What the code covers

* The bitstream of the codec is compared, bit for bit, with an independent literal encoder in the tests, and it was compared
  with an independently developed high-level model of the standard (Section 2.7 of the paper). The log of the
  comparison on one crop of each of the 19 scenes, with the codec parameters of the paper, is
  `results/analysis/hlm_crossvalidation_upstream.log`. The codec was not checked against official reference bitstreams.
* Only the image body is produced. The image header is not written: the records are computed, but they are not packed into
  the supplementary information tables of the header (Section 2.3 of the paper).
* Not implemented: the hybrid and the block-adaptive entropy coders, the band-interleaved orders and near-lossless compression.
* The overhead of the records is their length (32 bits per row, 40 bits for a protected record) divided by the length of the
  compressed rows.

Dependencies: numpy, scipy, numba, pandas, scikit-image, pytest (`requirements.txt` in this folder).
