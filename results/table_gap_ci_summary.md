Window and horizon cells where the whole 95% interval is above zero

|                 | Logistic regression   | LightGBM   | MLP    | Transformer   | Transformer + peers   |
|:----------------|:----------------------|:-----------|:-------|:--------------|:----------------------|
| Random rows     | 7 of 9                | 9 of 9     | 9 of 9 | 9 of 9        | 8 of 9                |
| Random months   | 2 of 9                | 7 of 9     | 3 of 9 | 6 of 9        | 3 of 9                |
| By stock        | 7 of 9                | 9 of 9     | 8 of 9 | 9 of 9        | 7 of 9                |
| By year         | 0 of 9                | 1 of 9     | 1 of 9 | 3 of 9        | 0 of 9                |
| Cutoff, no gap  | 2 of 9                | 2 of 9     | 3 of 9 | 2 of 9        | 1 of 9                |
| Cutoff, gap     | 2 of 9                | 2 of 9     | 4 of 9 | 2 of 9        | 0 of 9                |
| Yearly cutoffs  | 0 of 9                | 4 of 9     | 1 of 9 | 2 of 9        | 0 of 9                |
| Rolling, no gap | 0 of 9                | 5 of 9     | 0 of 9 | 1 of 9        | 0 of 9                |
| Rolling, gap    | 0 of 9                | 2 of 9     | 0 of 9 | 2 of 9        | 0 of 9                |
| Purged k-fold   | 1 of 9                | 2 of 9     | 1 of 9 | 3 of 9        | 0 of 9                |
