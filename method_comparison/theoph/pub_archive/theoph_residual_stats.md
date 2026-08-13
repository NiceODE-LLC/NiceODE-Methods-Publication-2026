|    | Residual Type   | Metric                    |   NiceODE-Jax |   nlmixr2-R | Effect Size (Jax vs R)   | Statistical Test              | p-value   |
|---:|:----------------|:--------------------------|--------------:|------------:|:-------------------------|:------------------------------|:----------|
|  0 | CRES            | Mean Absolute Error (MAE) |        1.0091 |      1.0006 | Diff: 0.0085             | Wilcoxon Signed-Rank (Paired) | 0.3621    |
|  1 | CRES            | Root Mean Square (RMS)    |        1.3029 |      1.3139 | Diff: -0.011             | --                            | --        |
|  2 | CRES            | Variance                  |        1.7033 |      1.739  | Ratio: 0.9795            | Pitman-Morgan Paired Variance | 0.0373    |
|  0 | CWRES           | Mean Absolute Error (MAE) |        0.6749 |      0.6979 | Diff: -0.0231            | Wilcoxon Signed-Rank (Paired) | 0.0723    |
|  1 | CWRES           | Root Mean Square (RMS)    |        0.9747 |      0.898  | Diff: 0.0766             | --                            | --        |
|  2 | CWRES           | Variance (Ideal = 1.0)    |        0.9448 |      0.812  | Ratio: 1.1634            | Pitman-Morgan Paired Variance | 0.2731    |
|  0 | IWRES           | Mean Absolute Error (MAE) |        0.5593 |      0.5664 | Diff: -0.0071            | Wilcoxon Signed-Rank (Paired) | 0.4266    |
|  1 | IWRES           | Root Mean Square (RMS)    |        0.87   |      0.8858 | Diff: -0.0158            | --                            | --        |
|  2 | IWRES           | Variance (Ideal = 1.0)    |        0.7625 |      0.7889 | Ratio: 0.9665            | Pitman-Morgan Paired Variance | 0.0039    |