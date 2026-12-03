Cases composed: 36 of 36

## Check: |composed - direct| purged k-fold estimate, seeds 0-4 (results/runs_nine)

| base   |    count |    mean |     max |
|:-------|---------:|--------:|--------:|
| logreg | 90.00000 | 0.00241 | 0.00944 |
| mlp    | 90.00000 | 0.00244 | 0.01658 | 

## Variants vs multi-period (one-draw scoring as the main table, diff = mean per-case |gap| - multi-period's, negative = closer; Wilcoxon paired)

| method                                               |    fits |   mean_abs_gap |   rmse |    bias |      sd |   optimistic |   draws |   diff_vs_mp | closer_than_mp   |   p_cases |   p_years |
|:-----------------------------------------------------|--------:|---------------:|-------:|--------:|--------:|-------------:|--------:|-------------:|:-----------------|----------:|----------:|
| Multi-period, gap (4 fits)                           |   4.000 |          0.055 |  0.072 |   0.007 |   0.072 |        0.389 |   1.000 |      nan     | nan              |   nan     |   nan     |
| B1 standard, 1 draw (2 fits)                         |   2.000 |          0.079 |  0.096 |  -0.001 |   0.097 |        0.453 |  20.000 |        0.024 | 8/36             |     0.000 |     0.020 |
| B1 standard, seeds 0-4 only, 1 draw                  |   2.000 |          0.079 |  0.099 |   0.008 |   0.099 |        0.511 |   5.000 |        0.024 | 6/36             |     0.000 |     0.020 |
| B1 standard, average of 5 draws (10 fits)            |  10.000 |          0.061 |  0.076 |  -0.001 |   0.076 |        0.368 |   4.000 |        0.006 | 13/36            |     0.143 |     0.496 |
| B1 standard, average of 10 draws (20 fits)           |  20.000 |          0.058 |  0.074 |  -0.001 |   0.074 |        0.333 |   2.000 |        0.003 | 15/36            |     0.560 |     0.820 |
| B1 standard, average of 20 draws (40 fits)           |  40.000 |          0.057 |  0.073 |  -0.001 |   0.073 |        0.278 |   1.000 |        0.002 | 16/36            |     0.704 |     1.000 |
| B2 k=8 quarters, 1 draw (8 fits)                     |   8.000 |          0.054 |  0.069 |   0.001 |   0.069 |        0.417 |   5.000 |       -0.001 | 19/36            |     0.762 |     0.820 |
| B2 k=8 quarters, average of 5 draws (40 fits)        |  40.000 |          0.050 |  0.064 |   0.001 |   0.064 |        0.361 |   1.000 |       -0.005 | 24/36            |     0.119 |     0.359 |
| B3 recent 4 years, k=4, 1 draw (4 fits)              |   4.000 |          0.074 |  0.090 |  -0.005 |   0.091 |        0.394 |   5.000 |        0.019 | 8/36             |     0.000 |     0.055 |
| B3 recent 4 years, k=4, average of 5 draws (20 fits) |  20.000 |          0.063 |  0.078 |  -0.005 |   0.077 |        0.278 |   1.000 |        0.008 | 14/36            |     0.056 |     0.359 |
| Floor: other years' mean actual IC                   | nan     |          0.055 |  0.071 | nan     | nan     |      nan     | nan     |      nan     | nan              |   nan     |   nan     |
| Floor: all years' mean actual IC                     | nan     |          0.049 |  0.063 | nan     | nan     |      nan     | nan     |      nan     | nan              |   nan     |   nan     | 

## Mean |gap| per year (4 cases; one-draw |gap| averaged over draws)

|   window |   Multi-period, gap (4 fits) |   B1 standard, 1 draw (2 fits) |   B1 standard, average of 20 draws (40 fits) |   B2 k=8 quarters, 1 draw (8 fits) |   B3 recent 4 years, k=4, 1 draw (4 fits) |
|---------:|-----------------------------:|-------------------------------:|---------------------------------------------:|-----------------------------------:|------------------------------------------:|
|     2018 |                        0.021 |                          0.047 |                                        0.029 |                              0.015 |                                     0.032 |
|     2019 |                        0.035 |                          0.080 |                                        0.072 |                              0.057 |                                     0.052 |
|     2020 |                        0.159 |                          0.141 |                                        0.141 |                              0.133 |                                     0.126 |
|     2021 |                        0.079 |                          0.071 |                                        0.065 |                              0.061 |                                     0.072 |
|     2022 |                        0.057 |                          0.089 |                                        0.075 |                              0.047 |                                     0.097 |
|     2023 |                        0.025 |                          0.054 |                                        0.010 |                              0.038 |                                     0.069 |
|     2024 |                        0.009 |                          0.049 |                                        0.008 |                              0.031 |                                     0.049 |
|     2025 |                        0.093 |                          0.118 |                                        0.107 |                              0.089 |                                     0.133 |
|     2026 |                        0.019 |                          0.060 |                                        0.008 |                              0.017 |                                     0.041 | 

## Selection (2018-2023) vs check (2024-2026) tests: one-draw mean |gap|

| method                                               |   2018-2023 |   2024-2026 |
|:-----------------------------------------------------|------------:|------------:|
| Multi-period, gap (4 fits)                           |       0.063 |       0.040 |
| B1 standard, 1 draw (2 fits)                         |       0.080 |       0.075 |
| B1 standard, seeds 0-4 only, 1 draw                  |       0.079 |       0.080 |
| B1 standard, average of 5 draws (10 fits)            |       0.066 |       0.050 |
| B1 standard, average of 10 draws (20 fits)           |       0.065 |       0.043 |
| B1 standard, average of 20 draws (40 fits)           |       0.065 |       0.041 |
| B2 k=8 quarters, 1 draw (8 fits)                     |       0.058 |       0.046 |
| B2 k=8 quarters, average of 5 draws (40 fits)        |       0.056 |       0.038 |
| B3 recent 4 years, k=4, 1 draw (4 fits)              |       0.075 |       0.074 |
| B3 recent 4 years, k=4, average of 5 draws (20 fits) |       0.069 |       0.052 |
