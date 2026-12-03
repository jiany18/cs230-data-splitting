Complete years: {'Linear': 9, 'MLP': 9, 'LSTM': 9, 'CNN': 9, 'Transformer': 9} 

## Bias (mean gap) per method and model

| method            |   Linear |    MLP |   LSTM |    CNN |   Transformer |
|:------------------|---------:|-------:|-------:|-------:|--------------:|
| Random rows       |    0.043 |  0.066 |  0.171 |  0.208 |         0.205 |
| Random months     |    0.032 |  0.040 |  0.104 |  0.089 |         0.100 |
| By stock          |    0.045 |  0.056 |  0.161 |  0.193 |         0.185 |
| By half-year      |    0.014 |  0.010 |  0.046 |  0.017 |         0.042 |
| Purged k-fold     |    0.013 |  0.006 |  0.012 |  0.003 |         0.005 |
| Cutoff, no gap    |   -0.002 | -0.010 | -0.002 | -0.023 |        -0.013 |
| Cutoff, gap       |   -0.002 | -0.005 | -0.012 | -0.008 |        -0.006 |
| Expanding         |    0.002 | -0.008 | -0.007 | -0.012 |        -0.005 |
| Rolling, no gap   |   -0.011 | -0.024 | -0.025 | -0.023 |        -0.015 |
| Rolling, gap      |   -0.020 | -0.026 | -0.022 | -0.041 |        -0.024 |
| Multi-period, gap |    0.008 |  0.008 |  0.003 |  0.001 |         0.013 | 

## Mean |gap| per method and model (one split)

| method            |   Linear |   MLP |   LSTM |   CNN |   Transformer |
|:------------------|---------:|------:|-------:|------:|--------------:|
| Random rows       |    0.046 | 0.070 |  0.171 | 0.208 |         0.205 |
| Random months     |    0.058 | 0.066 |  0.104 | 0.089 |         0.100 |
| By stock          |    0.052 | 0.067 |  0.161 | 0.193 |         0.185 |
| By half-year      |    0.076 | 0.085 |  0.133 | 0.094 |         0.115 |
| Purged k-fold     |    0.075 | 0.079 |  0.071 | 0.063 |         0.078 |
| Cutoff, no gap    |    0.075 | 0.083 |  0.099 | 0.079 |         0.078 |
| Cutoff, gap       |    0.074 | 0.084 |  0.110 | 0.097 |         0.088 |
| Expanding         |    0.073 | 0.091 |  0.095 | 0.081 |         0.077 |
| Rolling, no gap   |    0.061 | 0.072 |  0.086 | 0.076 |         0.069 |
| Rolling, gap      |    0.062 | 0.071 |  0.102 | 0.086 |         0.088 |
| Multi-period, gap |    0.048 | 0.059 |  0.070 | 0.053 |         0.060 | 

## Real IC of the deployed model per year

|   window |   Linear |    MLP |   LSTM |    CNN |   Transformer |
|---------:|---------:|-------:|-------:|-------:|--------------:|
|     2018 |    0.039 |  0.033 |  0.044 |  0.033 |         0.071 |
|     2019 |    0.090 |  0.078 |  0.076 |  0.080 |         0.059 |
|     2020 |   -0.085 | -0.103 | -0.118 | -0.056 |        -0.099 |
|     2021 |    0.076 |  0.119 |  0.037 |  0.045 |         0.021 |
|     2022 |    0.080 |  0.079 |  0.063 |  0.064 |         0.088 |
|     2023 |    0.069 |  0.067 |  0.082 |  0.089 |         0.077 |
|     2024 |    0.066 |  0.085 |  0.070 |  0.049 |         0.100 |
|     2025 |   -0.035 | -0.054 | -0.084 | -0.063 |        -0.042 |
|     2026 |    0.045 |  0.052 |  0.111 |  0.100 |         0.089 |

Mean over years: {'Linear': 0.038, 'MLP': 0.04, 'LSTM': 0.031, 'CNN': 0.038, 'Transformer': 0.041} 

## Picking among the five models each year

| method            |   mean_rho |   mean_regret |   years | picks                                                                                 |
|:------------------|-----------:|--------------:|--------:|:--------------------------------------------------------------------------------------|
| Purged k-fold     |      0.067 |         0.021 |       9 | Linear, MLP, Linear, Transformer, Transformer, CNN, MLP, Transformer, LSTM            |
| By stock          |      0.022 |         0.022 |       9 | CNN, CNN, CNN, CNN, CNN, CNN, Transformer, CNN, Transformer                           |
| Random rows       |      0.000 |         0.023 |       9 | CNN, CNN, CNN, Transformer, CNN, Transformer, Transformer, Transformer, Transformer   |
| Random months     |     -0.011 |         0.024 |       9 | Transformer, Transformer, CNN, CNN, Transformer, Transformer, LSTM, LSTM, Transformer |
| By half-year      |      0.189 |         0.024 |       9 | Transformer, MLP, Transformer, Linear, LSTM, Transformer, MLP, LSTM, Transformer      |
| Rolling, gap      |     -0.022 |         0.029 |       9 | Linear, Transformer, CNN, Linear, Linear, Transformer, LSTM, LSTM, MLP                |
| Rolling, no gap   |      0.156 |         0.031 |       9 | Linear, CNN, Transformer, CNN, Linear, Transformer, LSTM, Linear, Linear              |
| Expanding         |     -0.178 |         0.032 |       9 | Linear, LSTM, CNN, Transformer, MLP, LSTM, Linear, CNN, Linear                        |
| Cutoff, no gap    |     -0.256 |         0.035 |       9 | Transformer, LSTM, Transformer, Transformer, Linear, LSTM, LSTM, LSTM, Linear         |
| Multi-period, gap |     -0.222 |         0.036 |       9 | CNN, LSTM, Transformer, Transformer, Transformer, MLP, MLP, CNN, Linear               |
| Cutoff, gap       |     -0.333 |         0.037 |       9 | Linear, Transformer, CNN, Transformer, Linear, Linear, CNN, CNN, Linear               | 

