"""Compare equal-width inputs over all cases and cases with both sources."""

from pathlib import Path

import numpy as np
import pandas as pd

inputs = Path(__file__).resolve().parents[1] / "inputs"
contrasts = {
    "A_without_B": (0, 1),
    "B_without_A": (0, 2),
    "joint_sources": (0, 3),
    "A_with_B": (2, 3),
    "B_with_A": (1, 3),
}
subsets = ("full", "common")


def summary(draws):
    """Row zero holds the original estimate. Exclude empty bootstrap samples."""
    valid = draws[1:][np.isfinite(draws[1:])]
    return [draws[0], *np.quantile(valid, [0.025, 0.975]), len(valid)]


def mean_errors(archive, coverage):
    """Return mean absolute errors by cell, subset, replicate, model and arm."""
    layout = pd.DataFrame(archive["layout"], columns=["cell", "subset", "site", "n"])
    sums = archive["sum_abs"]
    # One station draw shared across settings, models and observation sources.
    n_sites = 1202
    weights = np.random.default_rng(20261102).multinomial(
        n_sites, np.full(n_sites, 1 / n_sites), size=2000
    )
    errors = np.full((len(coverage), 2, 2001, *sums.shape[1:]), np.nan)
    for (cell, subset), rows in layout.groupby(["cell", "subset"]):
        n = rows.n.to_numpy()
        expected = coverage.iloc[cell][["occurrences", "both"][subset]]
        assert n.sum() == expected
        mult = weights[:, rows.site.to_numpy()].astype(float)
        losses = sums[rows.index]
        errors[cell, subset, 0] = losses.sum(axis=0) / n.sum()
        with np.errstate(invalid="ignore"):
            sample = (mult @ losses.reshape(len(rows), -1)) / (mult @ n)[:, None]
        errors[cell, subset, 1:] = sample.reshape(-1, *losses.shape[1:])
    return errors


def compare_arms():
    archive = np.load(inputs / "station_sums.npz", allow_pickle=False)
    assert archive["arms"].tolist() == ["P1_00", "P1_10", "P1_01", "P1_11"]
    counts = pd.read_csv("EPA_coverage.csv").set_index(["setting_id", "group"])
    index = pd.MultiIndex.from_arrays([archive["setting"], archive["group"]])
    errors = mean_errors(archive, counts.loc[index])
    rows = []
    averages = {}
    for group in ("zero", "all_strata"):
        selected = errors[archive["group"] == group]
        assert len(selected) == 90
        averages[group] = selected.mean(axis=0)
        for model_id, model in enumerate(archive["models"]):
            for label, (left, right) in contrasts.items():
                full, common = (
                    selected[:, :, :, model_id, left] - selected[:, :, :, model_id, right]
                ).mean(axis=0)
                for scope, draws in zip(
                    (*subsets, "common_minus_full"), (full, common, common - full)
                ):
                    rows.append([group, scope, model, label, *summary(draws)])
    difference = averages["zero"] - averages["all_strata"]
    for model_id, model in enumerate(archive["models"]):
        for label, (left, right) in contrasts.items():
            for subset, scope in enumerate(subsets):
                values = difference[subset, :, model_id, :]
                rows.append(
                    [
                        "zero_minus_natural",
                        scope,
                        model,
                        label,
                        *summary(values[:, left] - values[:, right]),
                    ]
                )
    pd.DataFrame(
        rows, columns="sample subset model contrast point low high valid".split()
    ).to_csv("EPA_fixed_width.csv", index=False)


def common_counts():
    """Count the hours available from each source among jointly covered cases."""
    with np.load(inputs / "america.npz", allow_pickle=False) as archive:
        requests = archive["requests"]
    rows = []
    for label in ("other", "neighbor", "smaller"):
        for code, group in enumerate(("all_strata", "zero")):
            available = requests[requests[:, 0] == code, 5:7]
            both = available[(available > 0).all(axis=1)]
            slots = {"other": both[:, 0], "neighbor": both[:, 1], "smaller": both.min(axis=1)}[
                label
            ]
            rows.append(
                [
                    group,
                    label,
                    len(slots),
                    sum(slots == 1),
                    sum(slots < 6),
                    *np.quantile(slots, [0.25, 0.50, 0.75]),
                    slots.mean(),
                    slots.mean() / 120,
                ]
            )
    columns = "group source n exactly_one under_six q1 median q3 mean valid_share".split()
    pd.DataFrame(rows, columns=columns).to_csv("EPA_common_counts.csv", index=False)


if __name__ == "__main__":
    compare_arms()
    common_counts()
