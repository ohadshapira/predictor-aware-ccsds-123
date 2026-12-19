# Robust Ground-Side Error Localization and Correction for CCSDS 123.0-B-2 Hyperspectral Small-Satellite Downlinks

Code and result files of the paper of the same title (CEAS Space Journal, revised version).

## What the code does

CCSDS 123.0-B-2 compresses hyperspectral images on board. One flipped bit in the compressed stream can desynchronize the
entropy decoder and corrupt the rest of the image. The method of the paper sends one fixed-length record for every row of every
band: a 24-bit CRC of the mapped quantizer indices of the row, 8 bits of a reference sample, and an optional 8-bit check of the
record. On the ground, the receiver

1. decodes the stream once and checks every row against its record,
2. reconstructs the samples a second time in diagonal order, for the codec configuration of the paper, to bound the position
   of the first corrupted sample,
3. tests hypotheses about the flipped bits of the stream (single flips and bursts of up to ten bits), decodes again from a
   stored checkpoint, and accepts a hypothesis only if the failing row and the following rows validate,
4. withdraws a correction that leads to a dead end (backtracking), searches two error clusters in nearby rows together
   (joint search), and makes a second pass with one confirmation row.

The paper reports exact recoveries, silent failures and detected failures separately, and it states the limits of the method.
The method complements channel coding and retransmission; it does not replace them.

## Layout

```
edac_v2/        codec, records, receiver, experiment runner and tests (see edac_v2/README.md)
CEAS/tools/     scripts that ran the experiments of the paper and analysed their results
results/        result files of the paper (one folder per run, with trials.csv; results/analysis/ holds the derived tables)
```

The scripts that write the numbers into the text of the paper are not part of the repository. The table below names, for the
tables and sections of the paper, the result files and the scripts that wrote them.

## Installation and tests

Python 3.12 was used.

```powershell
pip install -r edac_v2/requirements.txt
python -m pytest edac_v2/tests -q
```

The tests need no data files: 54 pass and one is an expected failure. They include the bit-for-bit comparison of the codec with
an independent literal encoder, and the comparison of the row-major with the diagonal-major reconstruction, on error-free and on
corrupted streams, for the codec parameters of the paper. `CEAS/tools/make_fig45.py` also needs `matplotlib`.

## Data

The scenes are not part of the repository. The paper (Data Availability Statement) gives the two sources: the Hyperspectral
Remote Sensing Scenes collection and the CCSDS 123.0-B test images. `edac_v2/data.py` expects them under `Data/`:

```
Data/AVIRIS/<Scene>/*.mat                        Indian_pines, Salinas, KSC, Pavia, Cuprite, Botswana
Data/Ccsds123_testdata/AVIRIS/*.raw              Yellowstone (sc00, sc03, sc10, sc11, sc18), Hawaii, Maine
Data/Ccsds123_testdata/CASI/*.raw                t0180, t0477
Data/Ccsds123_testdata/Hyperion/*.raw            Cuprite, ErtaAle, LakeMonona, MtStHelens
```

Table S2 of Online Resource 1 lists the scenes, and `edac_v2/data.py` names their files.

## From the result files to the tables of the paper

Every run writes `trials.csv` with one line per trial and kind of record (scene, type of error, seed, crop, flipped bits,
outcome, number of hypotheses, time, overhead and image quality). The outcomes are named `exact`, `miscorrected` (a silent
failure in the paper) and `unrecovered` (a detected failure). The scripts are run from the root of the repository, for example
`python CEAS/tools/analyze_final2.py`. The analysis scripts read the scenes as well as the result files, so the scenes must be
in place (see Data). With the scenes in place and the arguments given in the table, the analysis scripts of `results/analysis/`
write their derived files again without a change.

| In the paper | Run script and result folder | Analysis script and derived file |
|---|---|---|
| Tables 1-3 (crops) | `run_final2.py crop` -> `results/E_N_crop` | `analyze_final2.py` -> `results/analysis/E_N_outcomes.csv`, `E_N_gaps.csv`, `E_N_failures.csv`; `check_meta_failures_final.py` -> `meta_failures_check_E_N_crop.csv` |
| Table 1 (full width, twelve scenes) and Online Resource 1, Table S5 (per scene) | `run_final2.py full` -> `results/E_N_full` | `analyze_final2.py` -> `E_N_outcomes.csv`, `E_N_scenes_full.csv` |
| Section 3.6 (seven further scenes) and Online Resource 1, Table S5 | `run_addendum.py run`, experiment A -> `results/E_N_supp_A_full` | `analyze_addendum.py all` -> `E_N_supp_A_scenes.csv`, `E_N_supp_A_types.csv`, `E_N_supp_A_desync.csv` |
| Section 3.6 and Online Resource 1, Section S5 (complete scenes) | `run_addendum3.py run`, experiment D -> `results/E_N_supp_D` | `analyze_addendum3.py` -> `E_N_supp_D_summary.csv`, `E_N_supp_D_scenes.csv`, `E_N_supp_D_failures.csv` |
| Section 3.9 and Online Resource 1, Table S6 (bursts longer than the search) | `run_addendum2.py run`, experiment C -> `results/E_N_supp_C_crop`, `E_N_supp_C_full` | `analyze_addendum2.py` -> `E_N_supp_C_summary.csv`, `E_N_supp_C_scenes.csv`, `E_N_supp_C_failures.csv` |
| Section 3.1 (flips that desynchronize the entropy decoder) | `results/E_N_crop`, `E_N_full`, `E_N_supp_A_full` | `posthoc_final2.py desync` -> `results/E_N_posthoc/desync.csv`; `analyze_addendum.py all` -> `E_N_supp_A_desync.csv` |
| Table 4 (components) | `run_final2.py ablation` -> `results/E_N_ablation_*`; `run_addendum.py run`, experiment B -> `results/E_N_supp_B_full_one_confirm` | `analyze_final2.py` -> `E_N_ablation.csv`; `analyze_addendum.py all` -> `E_N_supp_B_paired.csv`, `E_N_supp_B_silent.csv`; `posthoc_final2.py nobacktrack` -> `results/E_N_posthoc/no_backtracking.csv` |
| Section 3.9 and Online Resource 1, Table S7 (record comparison) | `run_final.py --record 16_16` -> `results/E_K_final_crop`, `E_K_final_full`; `run_final.py --record 24_8` -> `results/E_M_final24_crop`, `E_M_final24_full`; `run_checks.py` -> `results/E_L_check_32_0` | `compute_positions.py E_K_final_crop` -> `positions_E_K_final_crop.csv` |
| Section 3.9 (silent failures) | - | `diag_silent.py` -> `results/analysis/silent_failures.csv`; `posthoc_final2.py silent` -> `results/E_N_posthoc/silent_failures.csv` |
| Section 3.6 and Online Resource 1, Table S2 (overhead per scene) | - | `overhead_full_width.py` -> `overhead_full_width.csv` |
| Section 3.7 (later run with other crop sizes and anchor steps) | `exp_diag_scaling.py long --trials 150` -> `results/E_X_diagscale_long` | `analyze_diag_scaling.py long` -> `results/E_X_diagscale_long/summary.csv` |
| Section 3.7 (cost of the codec configuration) | - | `analyze_static.py` -> `static_compression.csv` |
| Section 3.9 and Online Resource 1, Section S6 (development experiments with the 16+16 record) | `python -m edac_v2.experiment` -> `results/E_D0_rowonly`, `E_D1_diag`, `E_A_s6`, `E_A2_s6`, `E_Bstream_s6`; `run_backtrack.py` -> `results/E_G_backtrack`; `run_variants.py` -> `results/E_I_confirm2` | - |
| Figs. 4 and 5 | `make_fig45.py` (needs the Indian Pines scene) | - |
| Online Resource 1, Section S1 (calibration) | - | `calibrate_step6.py` -> `step6_calibration.csv` |
| Online Resource 1, Section S3 (joint search with plain records) | `python -m edac_v2.experiment` -> `results/E_C2_meta_step6`, `E_C3_meta_nostep6` | - |

Derived files without a folder are in `results/analysis/`. The folders, derived files and scripts that the table does not name belong to
earlier development runs (for example `E_F_fullwidth`, `E_H_erasure` and `E_N_dev_*`). The paper gives no results from them.

Two items are in the repository in addition to the results of the paper:

* `results/E_X_diagscale_long_burst`: the later run of Section 3.7 with one burst of ten bits instead of one flipped bit
  (`exp_diag_scaling.py long_burst --trials 25`; 900 streams, four anchor steps, each with and without the diagonal pass). 899 of
  the streams were restored exactly in all variants. One (Yellowstone sc00, crop of 101 x 307) was restored at three of the four
  steps and ended as a silent failure at the step of 5 columns, with and without the diagonal pass.
* `results/analysis/hlm_crossvalidation_upstream.log`: a comparison of the codec with the high-level model of the standard that
  Section 2.7 cites, on one crop of 6 x 101 x 101 samples of each of the 19 scenes, with the codec parameters of the paper. The
  bitstreams are identical, apart from zero padding at the end of the model's output.

## Protocols

`results/E_N_protocol.json` was written before the first trial of the final run (`run_final2.py freeze`). It holds the settings
of the receiver, the codec parameters, the seeds, the numbers of trials, the rules for reporting and the SHA-256 values of the
code files. `results/E_N_amendment.json` documents the one deviation (Online Resource 1, Section S2).

The three follow-up protocols of the paper were written after the results of all earlier runs were known, each before the first
trial of its own experiments:

| Follow-up protocol | Experiments | File | Run script |
|---|---|---|---|
| First | A (seven further scenes), B (one confirmation row, no second pass) | `results/E_N_addendum.json` | `run_addendum.py` |
| Second | C (bursts of 12, 16 and 32 bits) | `results/E_N_addendum2.json` | `run_addendum2.py` |
| Third | D (complete scenes) | `results/E_N_addendum3.json` | `run_addendum3.py` |

Each of them also holds the SHA-256 values of the code and, in a list of its own (`results/E_N_frozen_results.sha256`,
`E_N_frozen_results2.sha256`, `E_N_frozen_results3.sha256`), of the result files that existed before it. The lists also name
eight files of development analyses (`results/analysis/baseline_rs*` and `fec_*`) which the paper does not use and which are
not part of this repository. The step `check` of the three run scripts (for example `python CEAS/tools/run_addendum3.py check`) compares the code
and the result files with the protocol. In a copy of this repository it stops and reports the eight files and no other.

The later run of Section 3.7 (`exp_diag_scaling.py long`) and the analyses marked "post hoc" are not part of a protocol.

The run scripts of the protocols refuse to start if the code or the lists of trials differ from the protocol. They write to
`results/`; the result files of this repository are the ones the paper reports and should not be overwritten.

## Acknowledgment

Parts of this project were informed by the [`utat-ss/CCSDS_Compression`](https://github.com/utat-ss/CCSDS_Compression)
repository, which provides an image compression implementation based on the CCSDS 123 standard.
