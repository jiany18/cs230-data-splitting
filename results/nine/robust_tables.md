## 1-day horizon

36 complete cases of 36 started. Mean real IC 0.014 (SD across years 0.007); main study on the same cases 0.038 (0.066). Rank correlation of the methods' mean |gap| with the main study: -0.20.

| method                                  |   abs_gap |    bias |    rank |   main_abs_gap |   main_bias |   main_rank |
|:----------------------------------------|----------:|--------:|--------:|---------------:|------------:|------------:|
| Multi-period, gap                       |     0.035 |   0.022 |   1.000 |          0.055 |       0.007 |       1.000 |
| Cutoff, no gap                          |     0.043 |   0.021 |   2.000 |          0.078 |      -0.007 |       8.000 |
| Expanding                               |     0.044 |   0.023 |   3.000 |          0.080 |      -0.004 |      10.000 |
| Rolling, no gap                         |     0.045 |   0.031 |   4.000 |          0.068 |      -0.018 |       5.000 |
| Cutoff, gap                             |     0.046 |   0.019 |   5.000 |          0.079 |      -0.004 |       9.000 |
| Rolling, gap                            |     0.050 |   0.024 |   6.000 |          0.070 |      -0.024 |       6.000 |
| By half-year                            |     0.057 |   0.025 |   7.000 |          0.077 |       0.009 |       7.000 |
| Purged k-fold                           |     0.064 |   0.048 |   8.000 |          0.081 |      -0.004 |      11.000 |
| Random rows                             |     0.067 |   0.067 |   9.000 |          0.061 |       0.056 |       4.000 |
| By stock                                |     0.070 |   0.070 |  10.000 |          0.059 |       0.051 |       2.000 |
| Random months                           |     0.075 |   0.060 |  11.000 |          0.059 |       0.042 |       3.000 |
| Floor: mean of the other years' real IC |     0.006 | nan     | nan     |          0.055 |     nan     |     nan     |

Multi-period minus other methods (negative = multi-period closer):

| vs            |   mean_diff | multi_closer   |   p_years |
|:--------------|------------:|:---------------|----------:|
| Random rows   |      -0.032 | 32/36          |     0.012 |
| By stock      |      -0.036 | 34/36          |     0.008 |
| Random months |      -0.040 | 32/36          |     0.008 |
| By half-year  |      -0.022 | 28/36          |     0.055 |
| Purged k-fold |      -0.029 | 32/36          |     0.012 |
| Cutoff, gap   |      -0.011 | 22/36          |     0.359 |
| Rolling, gap  |      -0.015 | 21/36          |     0.203 |

Mean |gap| of one run by model:

| method            |   Linear |   Linear, main |   MLP |   MLP, main |
|:------------------|---------:|---------------:|------:|------------:|
| Multi-period, gap |    0.039 |          0.049 | 0.030 |       0.061 |
| Rolling, no gap   |    0.044 |          0.061 | 0.046 |       0.074 |
| Expanding         |    0.045 |          0.073 | 0.043 |       0.088 |
| Cutoff, no gap    |    0.045 |          0.075 | 0.042 |       0.081 |
| Cutoff, gap       |    0.046 |          0.074 | 0.045 |       0.084 |
| Rolling, gap      |    0.047 |          0.065 | 0.052 |       0.075 |
| By half-year      |    0.057 |          0.074 | 0.056 |       0.080 |
| Random rows       |    0.062 |          0.047 | 0.072 |       0.075 |
| Purged k-fold     |    0.063 |          0.078 | 0.065 |       0.085 |
| By stock          |    0.065 |          0.049 | 0.075 |       0.068 |
| Random months     |    0.077 |          0.055 | 0.072 |       0.063 |

Final-test dates of the deployed model by year: 2018 251, 2019 252, 2020 251, 2021 253, 2022 251, 2023 252, 2024 250, 2025 250, 2026 171

## 21-day horizon

36 complete cases of 36 started. Mean real IC 0.034 (SD across years 0.036); main study on the same cases 0.038 (0.066). Rank correlation of the methods' mean |gap| with the main study: 0.92.

| method                                  |   abs_gap |    bias |    rank |   main_abs_gap |   main_bias |   main_rank |
|:----------------------------------------|----------:|--------:|--------:|---------------:|------------:|------------:|
| Multi-period, gap                       |     0.035 |   0.005 |   1.000 |          0.055 |       0.007 |       1.000 |
| By stock                                |     0.037 |   0.028 |   2.000 |          0.059 |       0.051 |       2.000 |
| Random rows                             |     0.038 |   0.029 |   3.000 |          0.061 |       0.056 |       4.000 |
| Rolling, no gap                         |     0.042 |  -0.021 |   4.000 |          0.068 |      -0.018 |       5.000 |
| By half-year                            |     0.044 |  -0.004 |   5.000 |          0.077 |       0.009 |       7.000 |
| Random months                           |     0.045 |  -0.005 |   6.000 |          0.059 |       0.042 |       3.000 |
| Rolling, gap                            |     0.046 |  -0.019 |   7.000 |          0.070 |      -0.024 |       6.000 |
| Cutoff, no gap                          |     0.047 |  -0.002 |   8.000 |          0.078 |      -0.007 |       8.000 |
| Expanding                               |     0.047 |  -0.003 |   9.000 |          0.080 |      -0.004 |      10.000 |
| Cutoff, gap                             |     0.048 |  -0.004 |  10.000 |          0.079 |      -0.004 |       9.000 |
| Purged k-fold                           |     0.051 |  -0.015 |  11.000 |          0.081 |      -0.004 |      11.000 |
| Floor: mean of the other years' real IC |     0.033 | nan     | nan     |          0.055 |     nan     |     nan     |

Multi-period minus other methods (negative = multi-period closer):

| vs            |   mean_diff | multi_closer   |   p_years |
|:--------------|------------:|:---------------|----------:|
| Random rows   |      -0.003 | 19/36          |     0.820 |
| By stock      |      -0.002 | 19/36          |     0.820 |
| Random months |      -0.010 | 27/36          |     0.359 |
| By half-year  |      -0.009 | 27/36          |     0.250 |
| Purged k-fold |      -0.017 | 31/36          |     0.039 |
| Cutoff, gap   |      -0.013 | 20/36          |     0.496 |
| Rolling, gap  |      -0.011 | 21/36          |     0.426 |

Mean |gap| of one run by model:

| method            |   Linear |   Linear, main |   MLP |   MLP, main |
|:------------------|---------:|---------------:|------:|------------:|
| Multi-period, gap |    0.031 |          0.049 | 0.038 |       0.061 |
| By stock          |    0.032 |          0.049 | 0.042 |       0.068 |
| Random rows       |    0.032 |          0.047 | 0.043 |       0.075 |
| Rolling, gap      |    0.039 |          0.065 | 0.053 |       0.075 |
| Rolling, no gap   |    0.040 |          0.061 | 0.044 |       0.074 |
| By half-year      |    0.041 |          0.074 | 0.046 |       0.080 |
| Random months     |    0.042 |          0.055 | 0.047 |       0.063 |
| Expanding         |    0.043 |          0.073 | 0.051 |       0.088 |
| Cutoff, no gap    |    0.044 |          0.075 | 0.049 |       0.081 |
| Cutoff, gap       |    0.045 |          0.074 | 0.051 |       0.084 |
| Purged k-fold     |    0.047 |          0.078 | 0.056 |       0.085 |

Final-test dates of the deployed model by year: 2018 251, 2019 252, 2020 251, 2021 253, 2022 251, 2023 252, 2024 250, 2025 250, 2026 151

## 126-day horizon

36 complete cases of 36 started. Mean real IC 0.049 (SD across years 0.084); main study on the same cases 0.038 (0.066). Rank correlation of the methods' mean |gap| with the main study: 0.72.

| method                                  |   abs_gap |    bias |    rank |   main_abs_gap |   main_bias |   main_rank |
|:----------------------------------------|----------:|--------:|--------:|---------------:|------------:|------------:|
| By stock                                |     0.083 |   0.075 |   1.000 |          0.059 |       0.051 |       2.000 |
| Multi-period, gap                       |     0.086 |   0.003 |   2.000 |          0.055 |       0.007 |       1.000 |
| Random months                           |     0.087 |   0.079 |   3.000 |          0.059 |       0.042 |       3.000 |
| Purged k-fold                           |     0.089 |  -0.007 |   4.000 |          0.081 |      -0.004 |      11.000 |
| Random rows                             |     0.090 |   0.086 |   5.000 |          0.061 |       0.056 |       4.000 |
| Rolling, gap                            |     0.092 |   0.007 |   6.000 |          0.070 |      -0.024 |       6.000 |
| Rolling, no gap                         |     0.095 |  -0.006 |   7.000 |          0.068 |      -0.018 |       5.000 |
| By half-year                            |     0.105 |   0.035 |   8.000 |          0.077 |       0.009 |       7.000 |
| Cutoff, no gap                          |     0.123 |   0.010 |   9.000 |          0.078 |      -0.007 |       8.000 |
| Expanding                               |     0.123 |   0.015 |  10.000 |          0.080 |      -0.004 |      10.000 |
| Cutoff, gap                             |     0.126 |   0.012 |  11.000 |          0.079 |      -0.004 |       9.000 |
| Floor: mean of the other years' real IC |     0.073 | nan     | nan     |          0.055 |     nan     |     nan     |

Multi-period minus other methods (negative = multi-period closer):

| vs            |   mean_diff | multi_closer   |   p_years |
|:--------------|------------:|:---------------|----------:|
| Random rows   |      -0.003 | 22/36          |     0.910 |
| By stock      |       0.004 | 22/36          |     1.000 |
| Random months |      -0.001 | 23/36          |     0.820 |
| By half-year  |      -0.019 | 26/36          |     0.359 |
| Purged k-fold |      -0.003 | 19/36          |     1.000 |
| Cutoff, gap   |      -0.040 | 18/36          |     0.426 |
| Rolling, gap  |      -0.005 | 20/36          |     0.734 |

Mean |gap| of one run by model:

| method            |   Linear |   Linear, main |   MLP |   MLP, main |
|:------------------|---------:|---------------:|------:|------------:|
| Random rows       |    0.066 |          0.047 | 0.113 |       0.075 |
| By stock          |    0.067 |          0.049 | 0.098 |       0.068 |
| Rolling, gap      |    0.075 |          0.065 | 0.109 |       0.075 |
| Multi-period, gap |    0.078 |          0.049 | 0.095 |       0.061 |
| Random months     |    0.078 |          0.055 | 0.096 |       0.063 |
| Purged k-fold     |    0.085 |          0.078 | 0.094 |       0.085 |
| Rolling, no gap   |    0.086 |          0.061 | 0.104 |       0.074 |
| By half-year      |    0.100 |          0.074 | 0.111 |       0.080 |
| Cutoff, gap       |    0.105 |          0.074 | 0.148 |       0.084 |
| Cutoff, no gap    |    0.108 |          0.075 | 0.137 |       0.081 |
| Expanding         |    0.110 |          0.073 | 0.137 |       0.088 |

Final-test dates of the deployed model by year: 2018 251, 2019 252, 2020 251, 2021 253, 2022 251, 2023 252, 2024 250, 2025 250, 2026 46

## Stocks ranked 2,001-3,000

18 complete cases of 18 started. Mean real IC 0.126 (SD across years 0.086); main study on the same cases 0.037 (0.067). Rank correlation of the methods' mean |gap| with the main study: 0.55.

| method                                  |   abs_gap |    bias |    rank |   main_abs_gap |   main_bias |   main_rank |
|:----------------------------------------|----------:|--------:|--------:|---------------:|------------:|------------:|
| By stock                                |     0.072 |   0.003 |   1.000 |          0.060 |       0.051 |       3.000 |
| Random months                           |     0.073 |   0.007 |   2.000 |          0.059 |       0.042 |       2.000 |
| Random rows                             |     0.074 |   0.005 |   3.000 |          0.063 |       0.057 |       4.000 |
| Purged k-fold                           |     0.084 |  -0.024 |   4.000 |          0.084 |      -0.004 |      11.000 |
| Multi-period, gap                       |     0.089 |  -0.009 |   5.000 |          0.057 |       0.006 |       1.000 |
| By half-year                            |     0.103 |  -0.027 |   6.000 |          0.076 |       0.008 |       7.000 |
| Rolling, no gap                         |     0.118 |  -0.013 |   7.000 |          0.069 |      -0.018 |       5.000 |
| Cutoff, no gap                          |     0.121 |   0.001 |   8.000 |          0.077 |      -0.008 |       8.000 |
| Expanding                               |     0.121 |   0.002 |   9.000 |          0.078 |      -0.005 |       9.000 |
| Cutoff, gap                             |     0.121 |  -0.002 |  10.000 |          0.079 |      -0.004 |      10.000 |
| Rolling, gap                            |     0.123 |  -0.018 |  11.000 |          0.073 |      -0.024 |       6.000 |
| Floor: mean of the other years' real IC |     0.075 | nan     | nan     |          0.055 |     nan     |     nan     |

Multi-period minus other methods (negative = multi-period closer):

| vs            |   mean_diff | multi_closer   |   p_years |
|:--------------|------------:|:---------------|----------:|
| Random rows   |       0.016 | 8/18           |     0.426 |
| By stock      |       0.017 | 7/18           |     0.426 |
| Random months |       0.016 | 5/18           |     0.074 |
| By half-year  |      -0.013 | 13/18          |     0.359 |
| Purged k-fold |       0.005 | 10/18          |     0.910 |
| Cutoff, gap   |      -0.032 | 12/18          |     0.203 |
| Rolling, gap  |      -0.033 | 13/18          |     0.203 |

Mean |gap| of one run by model:

| method            |   Linear |   Linear, main |   MLP |   MLP, main |
|:------------------|---------:|---------------:|------:|------------:|
| Random rows       |    0.068 |          0.048 | 0.079 |       0.079 |
| By stock          |    0.069 |          0.049 | 0.076 |       0.072 |
| Random months     |    0.070 |          0.055 | 0.076 |       0.063 |
| Purged k-fold     |    0.080 |          0.080 | 0.087 |       0.087 |
| Multi-period, gap |    0.085 |          0.050 | 0.093 |       0.063 |
| By half-year      |    0.098 |          0.074 | 0.107 |       0.079 |
| Rolling, no gap   |    0.117 |          0.062 | 0.120 |       0.077 |
| Cutoff, gap       |    0.118 |          0.074 | 0.124 |       0.084 |
| Expanding         |    0.118 |          0.073 | 0.124 |       0.084 |
| Cutoff, no gap    |    0.119 |          0.076 | 0.122 |       0.079 |
| Rolling, gap      |    0.120 |          0.067 | 0.125 |       0.078 |

Final-test dates of the deployed model by year: 2018 251, 2019 252, 2020 251, 2021 253, 2022 251, 2023 252, 2024 250, 2025 250, 2026 109

## MLP early-stopped on daily IC

18 complete cases of 18 started. Mean real IC 0.037 (SD across years 0.077); main study on the same cases 0.039 (0.073). Rank correlation of the methods' mean |gap| with the main study: 0.96.

| method                                  |   abs_gap |    bias |    rank |   main_abs_gap |   main_bias |   main_rank |
|:----------------------------------------|----------:|--------:|--------:|---------------:|------------:|------------:|
| Multi-period, gap                       |     0.064 |   0.007 |   1.000 |          0.061 |       0.007 |       1.000 |
| Random months                           |     0.068 |   0.047 |   2.000 |          0.063 |       0.046 |       2.000 |
| By stock                                |     0.071 |   0.058 |   3.000 |          0.068 |       0.059 |       3.000 |
| Random rows                             |     0.076 |   0.067 |   4.000 |          0.075 |       0.070 |       6.000 |
| Rolling, no gap                         |     0.078 |  -0.023 |   5.000 |          0.074 |      -0.023 |       4.000 |
| Rolling, gap                            |     0.080 |  -0.027 |   6.000 |          0.075 |      -0.027 |       5.000 |
| By half-year                            |     0.081 |   0.007 |   7.000 |          0.080 |       0.008 |       7.000 |
| Cutoff, no gap                          |     0.087 |  -0.012 |   8.000 |          0.081 |      -0.012 |       8.000 |
| Purged k-fold                           |     0.087 |  -0.007 |   9.000 |          0.085 |      -0.007 |      10.000 |
| Cutoff, gap                             |     0.090 |  -0.003 |  10.000 |          0.084 |      -0.005 |       9.000 |
| Expanding                               |     0.094 |  -0.008 |  11.000 |          0.088 |      -0.010 |      11.000 |
| Floor: mean of the other years' real IC |     0.063 | nan     | nan     |          0.060 |     nan     |     nan     |

Multi-period minus other methods (negative = multi-period closer):

| vs            |   mean_diff | multi_closer   |   p_years |
|:--------------|------------:|:---------------|----------:|
| Random rows   |      -0.012 | 14/18          |     0.359 |
| By stock      |      -0.007 | 12/18          |     0.426 |
| Random months |      -0.005 | 14/18          |     0.496 |
| By half-year  |      -0.018 | 14/18          |     0.359 |
| Purged k-fold |      -0.023 | 14/18          |     0.055 |
| Cutoff, gap   |      -0.026 | 12/18          |     0.301 |
| Rolling, gap  |      -0.016 | 10/18          |     0.734 |

Mean |gap| of one run by model:

| method            |   MLP |   MLP, main |
|:------------------|------:|------------:|
| Multi-period, gap | 0.064 |       0.061 |
| Random months     | 0.068 |       0.063 |
| By stock          | 0.071 |       0.068 |
| Random rows       | 0.076 |       0.075 |
| Rolling, no gap   | 0.078 |       0.074 |
| Rolling, gap      | 0.080 |       0.075 |
| By half-year      | 0.081 |       0.080 |
| Cutoff, no gap    | 0.087 |       0.081 |
| Purged k-fold     | 0.087 |       0.085 |
| Cutoff, gap       | 0.090 |       0.084 |
| Expanding         | 0.094 |       0.088 |

Deployed MLP's real IC, per-date minus pooled early stopping:

|    |   cases |   per_date |   pooled |   mean_diff |   identical |   higher |   lower |   p_cases |
|---:|--------:|-----------:|---------:|------------:|------------:|---------:|--------:|----------:|
|  0 |  18.000 |      0.037 |    0.039 |      -0.002 |       9.000 |    1.000 |   8.000 |     0.129 |

## Summary: mean |gap| of one run, by study

| method            |   1-day horizon |   Main, same cases as h1 |   21-day horizon |   Main, same cases as h21 |   126-day horizon |   Main, same cases as h126 |   Stocks ranked 2,001-3,000 |   Main, same cases as u2 |   MLP early-stopped on daily IC |   Main, same cases as perdate |
|:------------------|----------------:|-------------------------:|-----------------:|--------------------------:|------------------:|---------------------------:|----------------------------:|-------------------------:|--------------------------------:|------------------------------:|
| Random rows       |           0.067 |                    0.061 |            0.038 |                     0.061 |             0.090 |                      0.061 |                       0.074 |                    0.063 |                           0.076 |                         0.075 |
| Random months     |           0.075 |                    0.059 |            0.045 |                     0.059 |             0.087 |                      0.059 |                       0.073 |                    0.059 |                           0.068 |                         0.063 |
| By stock          |           0.070 |                    0.059 |            0.037 |                     0.059 |             0.083 |                      0.059 |                       0.072 |                    0.060 |                           0.071 |                         0.068 |
| By half-year      |           0.057 |                    0.077 |            0.044 |                     0.077 |             0.105 |                      0.077 |                       0.103 |                    0.076 |                           0.081 |                         0.080 |
| Purged k-fold     |           0.064 |                    0.081 |            0.051 |                     0.081 |             0.089 |                      0.081 |                       0.084 |                    0.084 |                           0.087 |                         0.085 |
| Cutoff, no gap    |           0.043 |                    0.078 |            0.047 |                     0.078 |             0.123 |                      0.078 |                       0.121 |                    0.077 |                           0.087 |                         0.081 |
| Cutoff, gap       |           0.046 |                    0.079 |            0.048 |                     0.079 |             0.126 |                      0.079 |                       0.121 |                    0.079 |                           0.090 |                         0.084 |
| Expanding         |           0.044 |                    0.080 |            0.047 |                     0.080 |             0.123 |                      0.080 |                       0.121 |                    0.078 |                           0.094 |                         0.088 |
| Rolling, no gap   |           0.045 |                    0.068 |            0.042 |                     0.068 |             0.095 |                      0.068 |                       0.118 |                    0.069 |                           0.078 |                         0.074 |
| Rolling, gap      |           0.050 |                    0.070 |            0.046 |                     0.070 |             0.092 |                      0.070 |                       0.123 |                    0.073 |                           0.080 |                         0.075 |
| Multi-period, gap |           0.035 |                    0.055 |            0.035 |                     0.055 |             0.086 |                      0.055 |                       0.089 |                    0.057 |                           0.064 |                         0.061 |

## Summary: bias (mean gap), by study

| method            |   1-day horizon |   21-day horizon |   126-day horizon |   Stocks ranked 2,001-3,000 |   MLP early-stopped on daily IC |
|:------------------|----------------:|-----------------:|------------------:|----------------------------:|--------------------------------:|
| Random rows       |           0.067 |            0.029 |             0.086 |                       0.005 |                           0.067 |
| Random months     |           0.060 |           -0.005 |             0.079 |                       0.007 |                           0.047 |
| By stock          |           0.070 |            0.028 |             0.075 |                       0.003 |                           0.058 |
| By half-year      |           0.025 |           -0.004 |             0.035 |                      -0.027 |                           0.007 |
| Purged k-fold     |           0.048 |           -0.015 |            -0.007 |                      -0.024 |                          -0.007 |
| Cutoff, no gap    |           0.021 |           -0.002 |             0.010 |                       0.001 |                          -0.012 |
| Cutoff, gap       |           0.019 |           -0.004 |             0.012 |                      -0.002 |                          -0.003 |
| Expanding         |           0.023 |           -0.003 |             0.015 |                       0.002 |                          -0.008 |
| Rolling, no gap   |           0.031 |           -0.021 |            -0.006 |                      -0.013 |                          -0.023 |
| Rolling, gap      |           0.024 |           -0.019 |             0.007 |                      -0.018 |                          -0.027 |
| Multi-period, gap |           0.022 |            0.005 |             0.003 |                      -0.009 |                           0.007 |

## Summary: mean |gap| of one run / the study's floor (1 = as close as the other years' mean)

| method            |   1-day horizon |   Main, same cases as h1 |   21-day horizon |   Main, same cases as h21 |   126-day horizon |   Main, same cases as h126 |   Stocks ranked 2,001-3,000 |   Main, same cases as u2 |   MLP early-stopped on daily IC |   Main, same cases as perdate |
|:------------------|----------------:|-------------------------:|-----------------:|--------------------------:|------------------:|---------------------------:|----------------------------:|-------------------------:|--------------------------------:|------------------------------:|
| Random rows       |           10.68 |                     1.10 |             1.15 |                      1.10 |              1.23 |                       1.10 |                        0.98 |                     1.14 |                            1.22 |                          1.24 |
| Random months     |           11.92 |                     1.07 |             1.36 |                      1.07 |              1.20 |                       1.07 |                        0.98 |                     1.06 |                            1.09 |                          1.05 |
| By stock          |           11.22 |                     1.06 |             1.13 |                      1.06 |              1.13 |                       1.06 |                        0.97 |                     1.09 |                            1.13 |                          1.13 |
| By half-year      |            9.06 |                     1.40 |             1.33 |                      1.40 |              1.45 |                       1.40 |                        1.37 |                     1.38 |                            1.30 |                          1.33 |
| Purged k-fold     |           10.20 |                     1.48 |             1.57 |                      1.48 |              1.23 |                       1.48 |                        1.12 |                     1.51 |                            1.39 |                          1.41 |
| Cutoff, no gap    |            6.94 |                     1.42 |             1.42 |                      1.42 |              1.69 |                       1.42 |                        1.61 |                     1.40 |                            1.38 |                          1.35 |
| Cutoff, gap       |            7.31 |                     1.43 |             1.47 |                      1.43 |              1.73 |                       1.43 |                        1.62 |                     1.42 |                            1.43 |                          1.39 |
| Expanding         |            7.00 |                     1.45 |             1.43 |                      1.45 |              1.69 |                       1.45 |                        1.62 |                     1.41 |                            1.50 |                          1.45 |
| Rolling, no gap   |            7.19 |                     1.23 |             1.27 |                      1.23 |              1.31 |                       1.23 |                        1.58 |                     1.25 |                            1.25 |                          1.24 |
| Rolling, gap      |            7.92 |                     1.27 |             1.40 |                      1.27 |              1.26 |                       1.27 |                        1.64 |                     1.31 |                            1.28 |                          1.24 |
| Multi-period, gap |            5.52 |                     1.00 |             1.07 |                      1.00 |              1.19 |                       1.00 |                        1.19 |                     1.02 |                            1.02 |                          1.01 |
