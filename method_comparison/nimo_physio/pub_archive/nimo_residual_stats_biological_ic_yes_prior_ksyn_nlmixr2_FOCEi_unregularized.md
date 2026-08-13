|    | Residual Type   | Metric                    |   NiceODE-Jax |   nlmixr2-R | Effect Size (Jax vs R)   | Statistical Test              | p-value   |
|---:|:----------------|:--------------------------|--------------:|------------:|:-------------------------|:------------------------------|:----------|
|  0 | CRES            | Mean Absolute Error (MAE) |        0.762  |      0.9744 | Diff: -0.2124            | Wilcoxon Signed-Rank (Paired) | 0.3563    |
|  1 | CRES            | Root Mean Square (RMS)    |        0.9515 |      1.271  | Diff: -0.3195            | --                            | --        |
|  2 | CRES            | Variance                  |        0.8957 |      1.4341 | Ratio: 0.6245            | Pitman-Morgan Paired Variance | 0.0017    |
|  0 | CWRES           | Mean Absolute Error (MAE) |        0.7797 |      1.0136 | Diff: -0.2338            | Wilcoxon Signed-Rank (Paired) | 0.0026    |
|  1 | CWRES           | Root Mean Square (RMS)    |        0.9685 |      1.1684 | Diff: -0.2               | --                            | --        |
|  2 | CWRES           | Variance (Ideal = 1.0)    |        0.9513 |      1.3372 | Ratio: 0.7114            | Pitman-Morgan Paired Variance | 0.0884    |
|  0 | IWRES           | Mean Absolute Error (MAE) |        0.6763 |      0.6677 | Diff: 0.0087             | Wilcoxon Signed-Rank (Paired) | 0.0197    |
|  1 | IWRES           | Root Mean Square (RMS)    |        0.8484 |      0.8394 | Diff: 0.0089             | --                            | --        |
|  2 | IWRES           | Variance (Ideal = 1.0)    |        0.7299 |      0.7122 | Ratio: 1.0249            | Pitman-Morgan Paired Variance | 0.811     |