lambda = 1.107e-06  (effective check bits b_eff = 19.8)

| set                     | scenario      |   trials |   median H_pre |   failed observed % | interval %   |   failed predicted % | inside interval   |
|:------------------------|:--------------|---------:|---------------:|--------------------:|:-------------|---------------------:|:------------------|
| calibration (13 scenes) | burst10_paper |     1300 |         132549 |                15.1 | [13.2, 17.1] |                 14.9 | True              |
| calibration (13 scenes) | single        |     1300 |            255 |                 0.1 | [0.0, 0.4]   |                  0   | True              |
| other 6 scenes          | burst10_paper |      600 |         153586 |                14.2 | [11.6, 17.2] |                 15.6 | True              |
| other 6 scenes          | single        |      600 |            313 |                 0   | [0.0, 0.6]   |                  0   | True              |
| bursts, 6 scenes        | burst10       |      600 |         244426 |                20.7 | [17.6, 24.1] |                 24.3 | False             |
| bursts, 6 scenes        | burst4        |      600 |           3887 |                 1   | [0.5, 2.2]   |                  0.4 | False             |
| bursts, 6 scenes        | burst8        |      600 |          59811 |                11.3 | [9.0, 14.1]  |                  6.7 | False             |
| full row width          | burst10_paper |       84 |         393586 |                28.6 | [20.0, 39.0] |                 36.4 | True              |
| full row width          | burst4        |      112 |          10964 |                 2.7 | [0.9, 7.6]   |                  1.4 | True              |
| full row width          | burst8        |       84 |         167090 |                23.8 | [16.0, 33.9] |                 20.2 | True              |
| full row width          | single        |      168 |            778 |                 0   | [0.0, 2.2]   |                  0.1 | True              |