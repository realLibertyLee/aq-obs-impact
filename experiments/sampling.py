"""Frozen 24-hour support and separately sampled split plans."""

from collections import namedtuple

import numpy as np
import pandas as pd
from air import (
    GROUPS,
    POLS,
    L,
    compatible,
    europe_neighbors,
    europe_pool,
    features,
    hist_count,
    topology,
    us_roster,
    windows,
)

Bank = namedtuple("Bank", "pol variant target original sites geo aux neighbors global_index")


def america(networks, pol, seed, include_aux=True):
    net, grid = networks[pol]
    sel = us_roster(net, seed)
    pool = net.iloc[sel]
    geo = pool[["lat", "lon"]].to_numpy()
    sites = pool.site.to_numpy()
    nb, _ = topology(geo, sites)
    aux = np.full((len(pool), 5, L), np.nan, "float32")
    other_pollutants = [k for k in POLS if k != pol] if include_aux else []
    for j, q in enumerate(other_pollutants):
        other, x = networks[q]
        ii = pd.Index(other.site).get_indexer(sites)
        ok = (ii >= 0) & (abs(other[["lat", "lon"]].to_numpy()[ii] - geo).max(1) <= 0.001)
        aux[ok, j] = x[ii[ok]]
    return Bank(pol, "AQS", grid[sel], np.isfinite(grid[sel]), sites, geo, aux, nb, sel)


def europe(axes, points, variant, pol):
    pool, lookup = europe_pool(points, variant, pol)
    sites = [p["samplingpoint"] for p in pool]
    target, orig = map(np.stack, zip(*(axes[s] for s in sites)))
    geo = np.array([[p["coordinate_reference"][k] for k in ("lat", "lon")] for p in pool])
    nb, _ = europe_neighbors(geo)
    aux = np.full((len(pool), 5, L), np.nan, "float32")
    for i, p in enumerate(pool):
        for j, q in enumerate(k for k in POLS if k != pol):
            item = lookup.get((p["physical_station_key"], q))
            if item and compatible(p["coordinate_reference"], item["coordinate_reference"]):
                aux[i, j] = axes[item["samplingpoint"]][0]
    return Bank(pol, variant, target, orig, np.array(sites), geo, aux, nb, np.arange(len(pool)))


def plans(b, h, seed):
    """Keep the original sampling streams for each network, split and support bin."""
    assert h in [6, 12, 24] and seed in [10, 20, 30, 40, 50]
    us = b.variant == "AQS"
    valid = np.isfinite(b.target)
    H = np.stack([hist_count(z) for z in valid])
    natural = H if us else np.stack([hist_count(z) for z in b.original])
    r = np.random.default_rng([seed, POLS[b.pol], h])
    result = {}
    quota = {"low": 1667, "medium": 1667, "high": 1666}
    for stage, start, stop in [
        ("train", 24 if us else 23, 26280),
        ("validation", 26280, 35064),
        ("test", 35064, L),
    ]:
        if stage == "test":
            r = np.random.default_rng([seed, POLS[b.pol], h, 2025])
        t = np.arange(start, stop - h)
        count = H[:, start : stop - h]
        ok = valid[:, start + h : stop] & (count == natural[:, start : stop - h])
        chunks = []
        for j, g in enumerate(quota if stage == "train" else GROUPS):
            lo, hi = GROUPS[g]
            ii = np.flatnonzero(ok & (count >= lo) & (count <= hi))
            cap = quota[g] if stage == "train" else 600
            # EPA draws a candidate pool before subsampling the training strata.
            if us:
                base = seed * 1000 + h
                shift = {
                    "train": 0,
                    "validation": 2000001 + j if j < 3 else 1,
                    "test": 4000000 + j,
                }[stage]
                r = np.random.default_rng(base + shift)
                if stage == "train":
                    cap = 5000
            idx = r.choice(len(ii), min(cap, len(ii)), replace=False)
            si, ot = np.unravel_index(ii[idx], ok.shape)
            rows = np.column_stack((si, t[ot]))
            rows = rows[np.lexsort((si, t[ot]))]
            if stage == "train":
                if us:
                    assert len(rows) == 5000
                    rows = rows[
                        np.random.default_rng(base + 3000000 + 100000 * j).choice(
                            5000, quota[g], replace=False
                        )
                    ]
                chunks.append(rows)
            else:
                result[stage + "_" + g] = rows
        if chunks:
            train = np.concatenate(chunks)
            assert len(train) == 5000
            result["train"] = train[np.lexsort((train[:, 0], train[:, 1]))] if us else train
    return result


def matrix(b, rows, h, view):
    """Interleave each added value and its mask. The target value stays last."""
    s, t = rows.T
    x = features(b.target, b.geo, s, t)
    if view != "S0_TARGET24":
        assert view in ["S1_CONTEXT", "P1_00", "P1_01", "P1_10", "P1_11"]
        pairs = []
        for j in range(10):
            enabled = view == "S1_CONTEXT" or view[3 + int(j >= 5)] == "1"
            if enabled and j < 5:
                v = windows(b.aux[:, j], s, t)
            elif enabled and j - 5 < b.neighbors.shape[1]:
                v = windows(b.target, b.neighbors[s, j - 5], t)
            else:
                v = np.full((len(s), 24), np.nan, "f")
            pairs.extend([v, np.isfinite(v).astype("f")])
        x = np.concatenate([x[:, :, :9], np.stack(pairs, -1), x[:, :, -1:]], -1)
    y = b.target[s, t + h]
    assert np.isfinite(y).all()
    return dict(
        X=x,
        y=y,
        site_index=b.global_index[s],
        origin_index=t,
        target_index=t + h,
        history_observed_count=x[:, :, 8].sum(1).astype(int),
    )
