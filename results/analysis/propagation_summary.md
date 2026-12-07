3800 random single bit flips, 19 scenes (6 x 101 x 101 crops)

Share of the stream bits by role (all scenes): unary zero: 21.6 %, terminating one: 21.1 %, remainder (fixed-length): 57.2 %, raw first sample: 0.0 %, escape payload: 0.1 %  (as hit by the flips)

| bit role                 |   flips | only one index wrong %   | indices wrong in the NEXT row %   | indices still wrong >=5 rows later %   | samples wrong in the next row %   |   median wrong indices |   median share of stream wrong % |
|:-------------------------|--------:|:-------------------------|:----------------------------------|:---------------------------------------|:----------------------------------|-----------------------:|---------------------------------:|
| unary zero               |     820 | 0.0 [0.0, 0.5]           | 58.3 [54.9, 61.6]                 | 55.1 [51.7, 58.5]                      | 99.6 [98.9, 99.9]                 |                   4287 |                             7    |
| terminating one          |     802 | 0.0 [0.0, 0.5]           | 61.7 [58.3, 65.0]                 | 57.5 [54.0, 60.9]                      | 98.5 [97.4, 99.1]                 |                   5465 |                             8.93 |
| remainder (fixed-length) |    2173 | 86.0 [84.4, 87.4]        | 9.6 [8.4, 10.9]                   | 7.0 [6.0, 8.2]                         | 97.4 [96.6, 98.0]                 |                      1 |                             0    |
| raw first sample         |       1 | 100.0 [20.7, 100.0]      | 0.0 [0.0, 79.3]                   | 0.0 [0.0, 79.3]                        | 100.0 [20.7, 100.0]               |                      1 |                             0    |
| escape payload           |       4 | 50.0 [15.0, 85.0]        | 50.0 [15.0, 85.0]                 | 50.0 [15.0, 85.0]                      | 100.0 [51.0, 100.0]               |                   8605 |                            14.06 |
| ALL                      |    3800 | 49.2 [47.6, 50.8]        | 31.1 [29.7, 32.6]                 | 28.1 [26.7, 29.6]                      | 98.1 [97.6, 98.5]                 |                      2 |                             0    |