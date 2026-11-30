"""Compare knockoff selections across sample sizes in Section 5.3."""

import argparse
import csv
import importlib
import sys
from collections.abc import Mapping

import numpy as np

if __package__:
    from . import knockoff
else:
    import knockoff


P, S, K1 = 200, 20, 5
FDR_LEVEL = 0.2
MASTER_SEED = 20261130
SAMPLE_SIZES = {
    "iso": (1000, 2000, 4000, 6000, 8000, 10000),
    "ar": (2000, 5000, 10000, 15000, 20000),
}
CSV_FIELDS = ("design", "case", "n", "reps", "method", "mean_power", "mcse_power",
              "mean_fdp", "mcse_fdp")


def generate_data(case, n, rng, chol):
    x = rng.standard_normal((n, P))
    if chol is not None:
        x = x @ chol.T
    active = rng.choice(P, S, replace=False)
    directions, _ = np.linalg.qr(rng.standard_normal((S, K1)), mode="reduced")
    weights = rng.uniform(2.0, 3.0, size=K1)
    z = x[:, active] @ directions
    if case == 1:
        signal = z ** 2
    elif case == 2:
        signal = z ** 4 + 2.0 * (z ** 2) - 10.0 * np.cos(z)
    elif case == 3:
        signal = np.exp(z) + z ** 4 - z ** 2
    else:
        raise ValueError("case must be 1, 2 or 3")
    y = signal @ weights + rng.standard_normal(n)
    return x, y, active


def score(statistic, active):
    selected = knockoff.knockoff_plus_select(statistic, FDR_LEVEL)
    return knockoff.eval_selection(selected, active)


def one_replicate(design, case, n, rep, chol, cso, sdp, mvr, mvr_statistics):
    sequence = np.random.SeedSequence([MASTER_SEED, int(design == "ar"), case, n, rep])
    rng = np.random.default_rng(int(sequence.generate_state(1)[0]))
    x, y, active = generate_data(case, n, rng, chol)
    xk_cso = knockoff.sample_knockoff_fast(x, cso[0], cso[1], rng)
    if design == "iso":
        xk_mvr = xk_sdp = xk_cso
    else:
        # The original comparison drew CSO, MVR, then SDP for each data set.
        if mvr_statistics is None:
            rng.standard_normal(x.shape)
        else:
            xk_mvr = knockoff.sample_knockoff_fast(x, mvr[0], mvr[1], rng)
        xk_sdp = knockoff.sample_knockoff_fast(x, sdp[0], sdp[1], rng)

    fixed, peak, _ = knockoff.stat_stein_ext(x, xk_cso, y, cso[2], k1=K1)
    results = {
        "Proposed-CSO": score(fixed, active),
        "Proposed-CSO-Peak": score(peak, active),
        "OLS-SDP": score(knockoff.stat_ols(x, xk_sdp, y), active),
    }
    if mvr_statistics is not None:
        external = mvr_statistics(x, xk_mvr, y)
        if not isinstance(external, Mapping):
            raise TypeError("mvr_statistics must return a mapping from method names to W")
        for name, values in external.items():
            if not isinstance(name, str) or not name or name in results:
                raise ValueError(f"Expected a distinct, nonempty method name, got {name!r}")
            rows = np.atleast_2d(np.asarray(values, dtype=float))
            if rows.ndim != 2 or rows.shape[1] != P or not rows.shape[0] or not np.isfinite(rows).all():
                raise ValueError(f"{name}: expected finite W of shape ({P},) or (r, {P}) with r >= 1")
            results[name] = np.mean([score(row, active) for row in rows], axis=0)
    return results


def run_experiment(design, cases=(1, 2, 3), sample_sizes=None, reps=100, mvr_statistics=None):
    """Yield one summary per setting and method.

    The optional callback mvr_statistics(X, Xk_mvr, y) returns a mapping of
    method names to length-p statistics or arrays with one statistic per row.
    We average row-level power and FDP within the data set before computing
    Monte Carlo standard errors across independent data sets.
    """
    if design not in SAMPLE_SIZES:
        raise ValueError("design must be 'iso' or 'ar'")
    cases = tuple(cases)
    sizes = SAMPLE_SIZES[design] if sample_sizes is None else tuple(sample_sizes)
    if reps < 1 or any(n < 1 for n in sizes) or any(case not in (1, 2, 3) for case in cases):
        raise ValueError("Use positive n and reps and cases in {1, 2, 3}")
    sigma = knockoff.build_sigma(P, 0.0 if design == "iso" else 0.4)
    chol = np.linalg.cholesky(sigma) if design == "ar" else None
    cso = knockoff.precompute_knockoff_factors(sigma, knockoff.solve_cso(sigma))
    sdp = mvr = None
    if design == "ar":
        sdp = knockoff.precompute_knockoff_factors(sigma, knockoff.solve_sdp_admm(sigma))
        if mvr_statistics is not None:
            mvr = knockoff.precompute_knockoff_factors(sigma, knockoff.solve_mvr(sigma))

    for n in sizes:
        for case in cases:
            samples = {}
            for rep in range(reps):
                result = one_replicate(design, case, n, rep, chol, cso, sdp, mvr, mvr_statistics)
                if rep and result.keys() != samples.keys():
                    raise ValueError("The callback must return the same method names for every replicate")
                for name, metrics in result.items():
                    samples.setdefault(name, []).append(metrics)
            for name, values in samples.items():
                power, fdp = np.mean(values, axis=0)
                power_se, fdp_se = (None, None)
                if reps > 1:
                    power_se, fdp_se = np.std(values, axis=0, ddof=1) / np.sqrt(reps)
                yield dict(design=design, case=case, n=n, reps=reps, method=name,
                           mean_power=power, mcse_power=power_se, mean_fdp=fdp, mcse_fdp=fdp_se)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", choices=("iso", "ar", "both"), default="both")
    parser.add_argument("--case", type=int, nargs="+", choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--n", type=int, nargs="+", help="Filter the sample sizes on each design's original grid")
    parser.add_argument("--reps", type=int, default=100, help="Independent data sets per setting (default: 100)")
    parser.add_argument("--mvr-statistics", metavar="MODULE:FUNCTION",
                        help="Optional importable callback accepting (X, Xk_mvr, y)")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    designs = SAMPLE_SIZES if args.design == "both" else (args.design,)
    allowed = {n for design in designs for n in SAMPLE_SIZES[design]}
    if args.n and not set(args.n) <= allowed:
        parser.error(f"--n must select from {sorted(allowed)} for the requested design")
    callback = None
    if args.mvr_statistics:
        module, separator, function = args.mvr_statistics.partition(":")
        if not separator or not module or not function:
            parser.error("--mvr-statistics requires MODULE:FUNCTION")
        callback = getattr(importlib.import_module(module), function)
        if not callable(callback):
            parser.error("--mvr-statistics must identify a callable")
    writer = csv.DictWriter(sys.stdout, fieldnames=CSV_FIELDS)
    writer.writeheader()
    for design in designs:
        sizes = [n for n in SAMPLE_SIZES[design] if args.n is None or n in args.n]
        if sizes:
            for row in run_experiment(design, dict.fromkeys(args.case), sizes, args.reps, callback):
                writer.writerow(row)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
