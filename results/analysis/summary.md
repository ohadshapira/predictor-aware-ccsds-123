### S1 stream-error scenarios, pooled (exact / miscorrected / unrecovered, Wilson 95 % CI)

| scenario      |    n |   datasets | exact_%             | miscorrected_%   | unrecovered_%     |   hyp_mean |   sec_median |
|:--------------|-----:|-----------:|:--------------------|:-----------------|:------------------|-----------:|-------------:|
| single        | 1900 |         19 | 99.9 [99.7, 100.0]  | 0.0 [0.0, 0.2]   | 0.1 [0.0, 0.3]    |       1089 |        0.019 |
| burst4        |  600 |          6 | 99.0 [97.8, 99.5]   | 0.2 [0.0, 0.9]   | 0.8 [0.4, 1.9]    |      23298 |        0.053 |
| burst8        |  600 |          6 | 88.7 [85.9, 91.0]   | 1.5 [0.8, 2.8]   | 9.8 [7.7, 12.5]   |     317786 |        0.567 |
| burst10       |  600 |          6 | 79.3 [75.9, 82.4]   | 1.2 [0.6, 2.4]   | 19.5 [16.5, 22.9] |     738101 |        2.556 |
| burst10_paper | 1900 |         19 | 85.2 [83.5, 86.7]   | 1.6 [1.2, 2.3]   | 13.2 [11.7, 14.8] |     428083 |        1.232 |
| k2            |  600 |          6 | 100.0 [99.4, 100.0] | 0.0 [0.0, 0.6]   | 0.0 [0.0, 0.6]    |       3972 |        0.03  |
| k3            |  600 |          6 | 100.0 [99.4, 100.0] | 0.0 [0.0, 0.6]   | 0.0 [0.0, 0.6]    |      11134 |        0.041 |
| k5            |  600 |          6 | 98.3 [97.0, 99.1]   | 0.2 [0.0, 0.9]   | 1.5 [0.8, 2.8]    |      91677 |        0.064 |
| mburst2_L8    |  600 |          6 | 83.7 [80.5, 86.4]   | 0.2 [0.0, 0.9]   | 16.2 [13.4, 19.3] |     515789 |        1.206 |
| mburst3_L8    |  600 |          6 | 72.7 [69.0, 76.1]   | 1.3 [0.7, 2.6]   | 26.0 [22.7, 29.7] |     793046 |        1.934 |

### S2 per dataset, headline scenarios (n = 100 each)

| dataset             |   single_exact_% |   burst10_paper_exact_% |
|:--------------------|-----------------:|------------------------:|
| indian_pines        |              100 |                      79 |
| salinas             |              100 |                      79 |
| ksc                 |              100 |                      92 |
| pavia               |              100 |                      79 |
| cuprite             |              100 |                      80 |
| botswana            |              100 |                      84 |
| yellowstone_sc00    |               99 |                      85 |
| yellowstone_sc03    |              100 |                      87 |
| yellowstone_sc10    |              100 |                      87 |
| yellowstone_sc11    |              100 |                      87 |
| yellowstone_sc18    |              100 |                      87 |
| hawaii              |              100 |                      86 |
| maine               |              100 |                      92 |
| casi_t0180          |              100 |                      84 |
| casi_t0477          |              100 |                      93 |
| hyperion_cuprite    |              100 |                      80 |
| hyperion_ertaale    |              100 |                      87 |
| hyperion_lakemonona |              100 |                      84 |
| hyperion_mtsthelens |              100 |                      87 |

### S3 multi-error scenarios: failure vs row distance between separated errors

| scenario   | dist         |   n | failed_%            |
|:-----------|:-------------|----:|:--------------------|
| k2         | same row     |   1 | 0.0 [0.0, 79.3]     |
| k2         | adjacent row |   1 | 0.0 [0.0, 79.3]     |
| k2         | 2 rows       |   2 | 0.0 [0.0, 65.8]     |
| k2         | 3-5 rows     |   5 | 0.0 [0.0, 43.4]     |
| k2         | >5 rows      | 591 | 0.0 [0.0, 0.6]      |
| k3         | same row     |   3 | 0.0 [0.0, 56.2]     |
| k3         | adjacent row |   4 | 0.0 [0.0, 49.0]     |
| k3         | 2 rows       |   8 | 0.0 [0.0, 32.4]     |
| k3         | 3-5 rows     |  13 | 0.0 [0.0, 22.8]     |
| k3         | >5 rows      | 572 | 0.0 [0.0, 0.7]      |
| k5         | same row     |  16 | 50.0 [28.0, 72.0]   |
| k5         | adjacent row |  20 | 0.0 [0.0, 16.1]     |
| k5         | 2 rows       |  21 | 0.0 [0.0, 15.5]     |
| k5         | 3-5 rows     |  58 | 0.0 [0.0, 6.2]      |
| k5         | >5 rows      | 485 | 0.4 [0.1, 1.5]      |
| mburst2_L8 | adjacent row |   1 | 100.0 [20.7, 100.0] |
| mburst2_L8 | 2 rows       |   6 | 0.0 [0.0, 39.0]     |
| mburst2_L8 | 3-5 rows     |   9 | 11.1 [2.0, 43.5]    |
| mburst2_L8 | >5 rows      | 584 | 16.4 [13.7, 19.7]   |
| mburst3_L8 | same row     |   3 | 100.0 [43.8, 100.0] |
| mburst3_L8 | adjacent row |   7 | 100.0 [64.6, 100.0] |
| mburst3_L8 | 2 rows       |   5 | 0.0 [0.0, 43.4]     |
| mburst3_L8 | 3-5 rows     |  17 | 23.5 [9.6, 47.3]    |
| mburst3_L8 | >5 rows      | 568 | 26.4 [23.0, 30.2]   |

### S4 bursts: failure vs position of the burst relative to the reference column of its row

| scenario      | error_after_reference_column   |   n | failed_%          |
|:--------------|:-------------------------------|----:|:------------------|
| burst10       | False                          | 315 | 14.3 [10.9, 18.6] |
| burst10       | True                           | 285 | 27.7 [22.8, 33.2] |
| burst10_paper | False                          | 942 | 8.5 [6.9, 10.4]   |
| burst10_paper | True                           | 958 | 21.0 [18.5, 23.7] |
| burst4        | False                          | 304 | 0.3 [0.1, 1.8]    |
| burst4        | True                           | 296 | 1.7 [0.7, 3.9]    |
| burst8        | False                          | 301 | 5.3 [3.3, 8.5]    |
| burst8        | True                           | 299 | 17.4 [13.5, 22.1] |

### S5 miscorrected single-cluster cases: where they occur

| scenario      |   n |   in_last_3_rows |
|:--------------|----:|-----------------:|
| burst10       |   7 |                3 |
| burst10_paper |  31 |                6 |
| burst4        |   1 |                0 |
| burst8        |   9 |                1 |
| k5            |   1 |                0 |
| mburst2_L8    |   1 |                0 |
| mburst3_L8    |   8 |                0 |

### M metadata errors: plain (32 b/row) vs protected (CRC-8 per record, 40 b/row)

| scenario     | metadata   |   n | exact_or_intact_%   | damaged_%         | miscorrected_%   | unrecovered_%     |   rows_with_false_alarm_mean |   hyp_mean |
|:-------------|:-----------|----:|:--------------------|:------------------|:-----------------|:------------------|-----------------------------:|-----------:|
| meta1        | plain      | 600 | 62.0 [58.1, 65.8]   | 38.0 [34.2, 41.9] | 0.0 [0.0, 0.6]   | 0.0 [0.0, 0.6]    |                         0.66 |     486376 |
| meta1        | protected  | 600 | 100.0 [99.4, 100.0] | 0.0 [0.0, 0.6]    | 0.0 [0.0, 0.6]   | 0.0 [0.0, 0.6]    |                         0    |          0 |
| meta2        | plain      | 600 | 41.3 [37.5, 45.3]   | 58.7 [54.7, 62.5] | 0.0 [0.0, 0.6]   | 0.0 [0.0, 0.6]    |                         1.1  |     797583 |
| meta2        | protected  | 600 | 100.0 [99.4, 100.0] | 0.0 [0.0, 0.6]    | 0.0 [0.0, 0.6]   | 0.0 [0.0, 0.6]    |                         0    |          0 |
| single+meta1 | plain      | 600 | 64.0 [60.1, 67.7]   | 0.0 [0.0, 0.6]    | 2.5 [1.5, 4.1]   | 33.5 [29.8, 37.4] |                         0.7  |     499162 |
| single+meta1 | protected  | 600 | 99.8 [99.1, 100.0]  | 0.0 [0.0, 0.6]    | 0.0 [0.0, 0.6]   | 0.2 [0.0, 0.9]    |                         0    |       1140 |
| single+meta2 | plain      | 600 | 40.5 [36.6, 44.5]   | 0.0 [0.0, 0.6]    | 3.3 [2.2, 5.1]   | 56.2 [52.2, 60.1] |                         1.13 |     800370 |
| single+meta2 | protected  | 600 | 99.3 [98.3, 99.7]   | 0.0 [0.0, 0.6]    | 0.2 [0.0, 0.9]   | 0.5 [0.2, 1.5]    |                         0    |       4385 |

### Q quality: uncorrected stream (all trials) and recovered image in failed trials

| scenario      |   uncorrected_psnr_dB_median |   uncorrected_ssim_median |   uncorrected_sam_deg_median |   uncorrected_wrong_samples_%_median |   n_failed |   failed_recovered_psnr_dB_median |   failed_recovered_wrong_samples_%_median |
|:--------------|-----------------------------:|--------------------------:|-----------------------------:|-------------------------------------:|-----------:|----------------------------------:|------------------------------------------:|
| single        |                         64.2 |                    0.9994 |                        0.863 |                                 22.9 |          1 |                              88.8 |                                     22.5  |
| burst4        |                         56.6 |                    0.9976 |                        1.439 |                                 24   |          6 |                              73.6 |                                      5.17 |
| burst8        |                         53.5 |                    0.9964 |                        1.983 |                                 24.9 |         68 |                              62.9 |                                     17.52 |
| burst10       |                         46.3 |                    0.9864 |                        3.366 |                                 31.2 |        124 |                              65.1 |                                     17.14 |
| burst10_paper |                         54.3 |                    0.9955 |                        2.12  |                                 29.7 |        281 |                              70.7 |                                     15.33 |
| k2            |                         49.4 |                    0.99   |                        3.111 |                                 44.6 |          0 |                             nan   |                                    nan    |
| k3            |                         41.1 |                    0.9603 |                        5.787 |                                 53.4 |          0 |                             nan   |                                    nan    |
| k5            |                         16.4 |                    0.8355 |                       36.694 |                                 67.6 |         10 |                              60.1 |                                     15.65 |
| mburst2_L8    |                         14   |                    0.8052 |                       37.794 |                                 56.2 |         98 |                              57.5 |                                     34.2  |
| mburst3_L8    |                         10.4 |                    0.6648 |                       43.368 |                                 67.3 |        164 |                              57.3 |                                     28.1  |

Exact recoveries: max PSNR-defect = none (PSNR inf in 7848/7848), max SAM = 0.00e+00 deg, min SSIM = 1.000000.

### O metadata overhead on the 6x101x101 crops (percent of the compressed stream)

| dataset             |   plain_% |   protected_% |   stream_bits_mean |   bits_per_sample |
|:--------------------|----------:|--------------:|-------------------:|------------------:|
| indian_pines        |       nan |          5.89 |             433272 |              7.08 |
| salinas             |       nan |          7.74 |             326463 |              5.33 |
| ksc                 |       nan |          9.95 |             279491 |              4.57 |
| pavia               |       nan |          5.38 |             454690 |              7.43 |
| cuprite             |       nan |          6.9  |             410717 |              6.71 |
| botswana            |       nan |          5.82 |             430043 |              7.03 |
| yellowstone_sc00    |       nan |          7.9  |             323274 |              5.28 |
| yellowstone_sc03    |       nan |          5.37 |             462144 |              7.55 |
| yellowstone_sc10    |       nan |         10.77 |             255788 |              4.18 |
| yellowstone_sc11    |       nan |          8.56 |             293816 |              4.8  |
| yellowstone_sc18    |       nan |          7.78 |             332749 |              5.44 |
| hawaii              |       nan |         11.74 |             216851 |              3.54 |
| maine               |       nan |         12.31 |             215643 |              3.52 |
| casi_t0180          |       nan |          7.57 |             331087 |              5.41 |
| casi_t0477          |       nan |          6.7  |             374187 |              6.11 |
| hyperion_cuprite    |       nan |          7.34 |             345314 |              5.64 |
| hyperion_ertaale    |       nan |          6.76 |             367463 |              6    |
| hyperion_lakemonona |       nan |          6.84 |             368886 |              6.03 |
| hyperion_mtsthelens |       nan |          6.65 |             373114 |              6.1  |
