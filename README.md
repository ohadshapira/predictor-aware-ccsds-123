# Predictor-Aware Error Localization and Correction in CCSDS 123.0-B-2

Code and experiments for **predictor-aware error localization and correction** in CCSDS 123.0-B-2 compressed hyperspectral imagery.

This repository accompanies the paper:

> **Predictor-Aware Error Localization and Correction in CCSDS 123.0-B-2**

## Overview

CCSDS 123.0-B-2 is a low-complexity standard for lossless and near-lossless hyperspectral image compression, but it is highly sensitive to transmission errors. A single corrupted bit can desynchronize predictor updates and create error propagation across multiple rows during reconstruction.

This project implements a **fully ground-based, CCSDS-compliant** framework that:

- localizes corruption using **two causally valid decompression traversals**,
- narrows the suspect region through **consensus between row-major and diagonal-major decoding**,
- repairs corrupted residuals using **predictor-aware probabilistic correction**, and
- requires only lightweight auxiliary metadata with **low compression overhead**.

The method is designed for **resource-constrained small-satellite and CubeSat missions**, where onboard complexity must remain minimal.

## Key idea

Instead of treating the compressed stream as an unstructured bit sequence, this work exploits the internal structure of the CCSDS predictor.

In error-free decoding, both of the following traversals reconstruct the same output:

- **row-major decoding**
- **diagonal-major decoding**

When a transmission error corrupts a residual, the two traversals diverge differently because predictor-state desynchronization propagates along different causal paths. Their disagreement provides a strong localization signal. The final suspect region is defined by the intersection of the failure regions from both traversals, after which correction is performed only inside this bounded region.

## Main contributions

- **Dual-axis error localization** using row-major and diagonal-major decompression
- **Predictor-aware correction** based on feasibility-constrained residual candidate evaluation
- **Standards compliance** with CCSDS 123.0-B-2
- **Ground-only operation**, with no required onboard decoder changes
- **Low metadata overhead**, reported at under 2.5%

## Repository structure

The repository contains CCSDS-related code, detection utilities, tests, and several experimental pipelines.

```text
hsi/
├── Ccsds_123_b/                 # CCSDS 123-related implementation
├── Detect/                      # error detection / localization utilities
├── Dump/                        # generated outputs / dumps
├── Test/                        # evaluation scripts or test assets
├── Utils/                       # shared helper functions
├── config.py
├── edac_pipeline.py             # main error detection and correction workflow
├── requirements.txt
└── README.md
```
Before running the pipelines, make sure to update the data path in `config.py` to match the local path of this repository on your machine.

## Method summary

The proposed framework consists of four main stages:

### 1. Auxiliary integrity metadata

Two compact metadata tables are transmitted alongside the CCSDS-compressed product:

- **Reference Pixel Table**: one deterministic reference pixel per row and band
- **Row Validation Table**: row-level checksum or validation code over residuals

These metadata tables are used only for validation and localization and do not require changing the CCSDS bitstream itself.

### 2. Row-major localization

The compressed image is decoded in standard row-major order. The first failed reference/checksum indicates the earliest row in which desynchronization becomes observable.

### 3. Diagonal-major localization

The same product is decoded in a second valid traversal order: diagonal-major. The earliest diagonal inconsistency gives an additional causal bound on the corruption location.

### 4. Localized probabilistic correction

The intersection of both suspect regions defines a small candidate set. The method then evaluates feasible candidate residual corrections under:

- CCSDS dynamic range constraints
- entropy-decoding feasibility
- near-lossless mode limits
- predictor consistency and downstream validation behavior

The selected correction minimizes a local probabilistic energy while restoring predictor synchronization.

## Experimental results

The manuscript reports strong performance across both Earth-observation datasets and CCSDS test datasets.

### Random single-bit corruption

Reported averages over random single-bit errors show:

- **high localization precision** across datasets
- **strong correction accuracy** across both Earth-observation and CCSDS test data
- **compression ratio overhead below 2.5%**

Examples reported in the paper include:

- **Pavia**: 96.17% localization precision, 94.08% correction accuracy
- **Cuprite**: 96.02% localization precision, 94.12% correction accuracy
- **yellowstone_sc03**: 95.78% localization precision, 93.84% correction accuracy
- **maine**: 89.41% localization precision, 85.39% correction accuracy

### Burst errors

For burst corruption experiments, the paper reports:

- high error detection performance
- burst correction accuracy ranging from about **72% to 90%**
- low compression-ratio change

These results support the claim that dual-traversal localization remains effective even under clustered corruption.

## Installation

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running experiments

The repository includes multiple pipeline scripts. The most relevant script for the paper appears to be:

```bash
python edac_pipeline.py
```

Depending on your local setup, datasets, and configuration, you may also use:

```bash
python pipeline.py
python global_predictor_pipeline.py
python dictionary_predictor_pipeline.py
```

You will likely need to adjust dataset paths and runtime settings in `config.py` and/or inside the pipeline scripts.

> Note: exact CLI arguments and dataset preparation details may depend on your local setup and the script configuration.

## Datasets

The paper evaluates the method on two categories of data:

### Earth observation datasets

- Indian Pines
- Salinas
- KSC
- Pavia
- Cuprite
- Botswana

Downloaded from: https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes

### CCSDS test datasets

- yellowstone_sc10
- hawaii
- yellowstone_sc03
- maine
- yellowstone_sc00
- yellowstone_sc11
- yellowstone_sc18

The CCSDS test data is available from the official CCSDS information page:

<https://cwe.ccsds.org/sls/docs/Forms/AllItems.aspx?RootFolder=%2fsls%2fdocs%2fsls%2ddc%2f123%2e0%2dB%2dInfo%2fTestData&FolderCTID=0x012000439B56FF51847E41B5728F9730D7B55F>

After downloading, place the files under:

```text
Data/Ccsds123_testdata/
```

and organize them into subfolders according to the sensor / dataset name, for example:

```text
Data/
└── Ccsds123_testdata/
    ├── hawaii/
    ├── maine/
    ├── yellowstone_sc00/
    ├── yellowstone_sc03/
    ├── yellowstone_sc10/
    ├── yellowstone_sc11/
    └── yellowstone_sc18/
```

Please make sure you have the rights and correct directory structure for any dataset you use locally.

## Use case: CubeSat downlink robustness

This repository targets a practical operating scenario for hyperspectral small satellites:

- hyperspectral payload data are compressed onboard with CCSDS 123.0-B-2,
- only lightweight integrity metadata are added,
- the ground station performs dual decoding, localization, and correction,
- retransmission is requested only if correction is infeasible.

This design shifts complexity to the ground segment while preserving onboard simplicity.

## Status

This repository is a research codebase accompanying an academic paper. It may contain experiment-specific scripts and paths that require adaptation for a new environment.

## Acknowledgments

* This work focuses on robust hyperspectral compression and recovery for resource-constrained space systems, especially CubeSat-class missions operating under limited bandwidth, processing, and link reliability conditions.

* Parts of this project were informed by the [`utat-ss/CCSDS_Compression`](https://github.com/utat-ss/CCSDS_Compression) repository, which provides an image compression implementation based on the CCSDS 123 standard.