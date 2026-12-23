"""Compare changes in daylight using paired forecast errors and solar elevations."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from resampling import components, day_counts
from scipy.sparse import csr_matrix

h = Path.cwd()


def read_cases():
    """Compute solar phases and gains from aligned errors and half-hour elevations."""
    folder = Path(__file__).resolve().parents[2] / "inputs"
    frame = pd.DataFrame(dict(np.load(folder / "timing.npz", allow_pickle=False)))
    frame = frame.rename(columns={"case": "qid", "component": "pooled"})
    with np.load(folder / "solar.npz", allow_pickle=False) as solar:
        angles = solar["angles"]
        assert angles.shape == (15, len(frame))
        for offset, label in enumerate(("start", "phase", "end")):
            # The endpoints of 13 half-hour samples are six hours apart.
            is_day = angles[offset : offset + 13] > -50 / 60
            crossings = (is_day[1:] != is_day[:-1]).sum(axis=0)
            frame[label] = np.where(crossings == 2, 4, 2 * is_day[0].astype(int) + is_day[-1])
        frame["second"] = solar["second"]
    assert (frame.phase < 4).all()
    ozone = frame.pollutant == "O3"
    assert frame.loc[ozone, "phase"].equals(
        frame.loc[ozone, "second"].astype(frame.phase.dtype)
    )
    assert frame.groupby(["variant", "qid"]).mass.sum().eq(1).all()
    for model in ("gamma", "chronos"):
        for window, hours in (("A", 24), ("C", 168)):
            for age in ("F", "O"):
                prefix = f"{window}_{model}_{age}"
                frame[f"{model}_{hours}_{age}"] = (
                    frame[prefix + "0"] - frame[prefix + "S"]
                ) / frame.scale
    return frame


d = read_cases()
datew = day_counts(include_original=True)


def groupw(n, seed):
    return components(n, seed, include_original=True)


def summarize(a):
    x = a[1:]
    q = x[np.isfinite(x)]
    if len(q) == 0:
        return [a[0], None, None, 0]
    lo, hi = np.quantile(q, [0.025, 0.975])
    return [a[0], lo, hi, len(q)]


def calculate(
    z,
    stationw,
    graph="local",
    phase="phase",
    strata=("site", "season"),
    direction="any",
    equal=False,
    base_date=datew,
):
    """Contrast two daylight groups within each stratum, weighting by overlap.

    The two groups have masses a and b. A stratum contributes a*b/(a+b)
    only if it contains observations in both groups in the current draw.
    """
    ph = z[phase].values
    if direction == "rise_set":
        mask = np.isin(ph, [1, 2])
    elif direction == "day_night":
        mask = np.isin(ph, [3, 0])
    elif direction == "rise":
        mask = np.isin(ph, [1, 3])
    elif direction == "set":
        mask = np.isin(ph, [0, 2])
    else:
        mask = np.ones(len(z), dtype=bool)
    w = z.loc[mask].copy()
    crossed = np.isin(
        w[phase],
        {"rise_set": [1], "day_night": [3], "tday": [1, 3], "old_day": [2, 3]}.get(
            direction, [1, 2, 4]
        ),
    )
    g = (
        pd.factorize(pd.MultiIndex.from_frame(w[list(strata)]))[0]
        if strata
        else np.zeros(len(w), int)
    )
    k = g.max() + 1
    grp = csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(k, len(g)))
    vars = [
        m + "_" + str(hours) + "_" + a
        for hours, m, a in product([24, 168], ["chronos", "gamma"], "FO")
    ]
    X = w[vars].to_numpy()
    mass = w.mass.to_numpy()
    tot = grp @ mass
    t1 = grp @ (mass * crossed)
    t0 = tot - t1
    ids = (t1 > 0) & (t0 > 0)
    supported = ids[g]
    ww = t1 * t0 / tot
    q = w.loc[supported]
    support = [
        z.qid.nunique(),
        w.qid.nunique(),
        q.qid.nunique(),
        q.site.nunique(),
        q.local.nunique(),
        ids.sum(),
        k,
        int(w.loc[supported & crossed, "qid"].nunique()),
        ww.sum(),
    ]
    # Construct normalized weights of the two sides in the same strata. Row zero is the estimate.
    pieces = []
    n = len(stationw)
    for j in range(0, n, 112):
        weights = (
            base_date[j : j + 112, w.day.values] * stationw[j : j + 112, w[graph].values]
        ) * mass[None, :]
        a = (grp @ (weights * crossed).T).T
        b = (grp @ (weights * (~crossed)).T).T
        den = a + b
        valid = (a > 0) & (b > 0)
        ov = np.divide(a * b, den, out=np.zeros_like(a), where=den > 0)
        if equal:
            ov = (
                valid.astype(float)
                * stationw[j : j + 112, w[graph].to_numpy()[np.unique(g, return_index=True)[1]]]
            )
        sw = ov.sum(1)
        # Within each stratum use its own two conditional means.
        ans = []
        for c, dc in [(a, crossed), (b, ~crossed)]:
            co = np.divide(ov, c, out=np.zeros_like(ov), where=valid)
            weighted = weights * dc * co[:, g]
            with np.errstate(invalid="ignore", divide="ignore"):
                ans.append(weighted @ X / sw[:, None])
        pieces.append(np.stack(ans, axis=-1))
    L = np.vstack(pieces)
    # response = older gain minus current gain
    response = L[:, 1::2, :] - L[:, 0::2, :]
    R = response[:, :, 0] - response[:, :, 1]
    vals = {}
    for j, (hours, m) in enumerate(product([24, 168], ["chronos", "gamma"])):
        for code, x in [
            ("cross", response[:, j, 0]),
            ("same", response[:, j, 1]),
            ("difference", R[:, j]),
            ("gF_diff", L[:, 2 * j, 0] - L[:, 2 * j, 1]),
            ("gO_diff", L[:, 2 * j + 1, 0] - L[:, 2 * j + 1, 1]),
        ]:
            vals[hours, m, code] = x
        assert np.allclose(
            vals[hours, m, "difference"],
            vals[hours, m, "gO_diff"] - vals[hours, m, "gF_diff"],
            equal_nan=True,
        )
        if j % 2 == 0:
            vals[hours, "chronos_minus_gamma", "difference"] = R[:, j] - R[:, j + 1]
        if j < 2:
            vals["168_minus_24", m, "difference"] = R[:, j + 2] - R[:, j]
    return vals, support
