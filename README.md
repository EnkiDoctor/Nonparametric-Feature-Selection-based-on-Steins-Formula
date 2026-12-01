# Feature selection experiments

This review copy contains the code for second-order Stein feature selection, iterative screening, and model-X knockoff comparisons.

## Installation

Run the following command from the repository root in a Python environment.

```sh
python -m pip install -r requirements.txt
```

## Feature selection

The unscreened estimator ranks variables using the estimated leading eigenspace of the second-order Stein matrix. The screened estimator first reduces the set of candidate variables. The experiment scripts compare these procedures with Lasso, LassoNet, and DFS.

![Algorithm 1. Feature selection using the second-order Stein matrix.](readme_fig/algo1.png)

![Algorithm 2. Iterative screening followed by feature selection.](readme_fig/algo2.png)

Run each group of commands from the repository root.

**Section 5.1. Classical settings**

```sh
cd Sec5_1_low_dimension_experiments
python sample_compare.py
python dimension_compare.py
```

**Section 5.2. High-dimensional settings**

```sh
cd Sec5_2_high_dimension_experiments
python sample_compare.py
python dimension_compare.py
python rho_compare.py
```

**Supplement. Student's t design**

```sh
cd Supp_high_dimension_t_experiments
PYTHONPATH=../Sec5_2_high_dimension_experiments python dimension_compare_t.py
```

## Knockoff selection

Section 5.3 compares fixed-rank Proposed-CSO, Proposed-CSO-Peak, and OLS-SDP in Cases 1–3 under identity and AR(1) covariance. A short example runs two replicates of Case 1 and prints mean power, empirical FDR (mean false discovery proportion), and Monte Carlo standard errors as CSV.

```sh
python Sec5_3_knockoff_experiments/sample_compare.py --design iso --case 1 --n 1000 --reps 2
```

Run the same script without arguments for the full grid of built-in comparisons. Lasso-MVR and DeepPINK-MVR require a separately supplied statistic function. Pass it as `--mvr-statistics MODULE:FUNCTION`. The function takes `(X, Xk_mvr, y)` and returns a mapping from method names to signed statistics, either one vector of length `p` or one vector per row for multiple restarts. The driver applies knockoff+ to each vector and averages power and FDP within each dataset.

## License

MIT.
