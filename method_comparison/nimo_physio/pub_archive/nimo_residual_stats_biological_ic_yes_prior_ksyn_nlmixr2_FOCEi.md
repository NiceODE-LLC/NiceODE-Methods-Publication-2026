|    | Residual Type   | Metric                    |   NiceODE-Jax |   nlmixr2-R | Effect Size (Jax vs R)   | Statistical Test              | p-value    |
|---:|:----------------|:--------------------------|--------------:|------------:|:-------------------------|:------------------------------|:-----------|
|  0 | CRES            | Mean Absolute Error (MAE) |        0.7264 |      0.9744 | Diff: -0.248             | Wilcoxon Signed-Rank (Paired) | 0.0345     |
|  1 | CRES            | Root Mean Square (RMS)    |        0.8784 |      1.271  | Diff: -0.3925            | --                            | --         |
|  2 | CRES            | Variance                  |        0.6624 |      1.4341 | Ratio: 0.4619            | Pitman-Morgan Paired Variance | 7.4057e-15 |
|  0 | CWRES           | Mean Absolute Error (MAE) |        0.9055 |      1.0136 | Diff: -0.1081            | Wilcoxon Signed-Rank (Paired) | 0.2891     |
|  1 | CWRES           | Root Mean Square (RMS)    |        1.0943 |      1.1684 | Diff: -0.0741            | --                            | --         |
|  2 | CWRES           | Variance (Ideal = 1.0)    |        0.9844 |      1.3372 | Ratio: 0.7362            | Pitman-Morgan Paired Variance | 0.0012     |
|  0 | IWRES           | Mean Absolute Error (MAE) |        0.7759 |      0.6677 | Diff: 0.1083             | Wilcoxon Signed-Rank (Paired) | 0.0932     |
|  1 | IWRES           | Root Mean Square (RMS)    |        0.9553 |      0.8394 | Diff: 0.1159             | --                            | --         |
|  2 | IWRES           | Variance (Ideal = 1.0)    |        0.7211 |      0.7122 | Ratio: 1.0125            | Pitman-Morgan Paired Variance | 0.9501     |