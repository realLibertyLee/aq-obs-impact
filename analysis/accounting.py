"""Reconstruct denominators, pairing weights and sample counts using row-level inputs."""

from pathlib import Path

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1] / "inputs"
natural = pd.read_csv(base / "coverage.csv")
data = pd.DataFrame(dict(np.load(base / "timing.npz", allow_pickle=False)))
data["qid"] = data.physical
assert data.groupby("case").qid.nunique().eq(1).all()
assert data.groupby(["variant", "qid"]).case.nunique().eq(1).all()
assert (1 / data.groupby(["variant", "qid"]).qid.transform("size") == data.mass).all()


def counts(x):
    q = x.groupby("variant").qid.nunique()
    both = set(x[x.variant == "STANDARD"].qid) & set(x[x.variant == "MULTIYEAR_STABLE"].qid)
    assert sum(q) - len(both) == x.qid.nunique()
    return [int(q.AQS), int(q.STANDARD), int(q.MULTIYEAR_STABLE), len(both), x.qid.nunique()]


assert counts(natural) == [3139, 1940, 1828, 1645, 5262]
assert counts(data) == [8202, 10631, 10338, 67, 29104]
for (v, p), t in data.groupby(["variant", "pollutant"]):
    assert t.mass.sum() == t.case.nunique() and t.day.between(0, 364).all()
    assert abs((t.mass / t.mass.sum() / 6).sum() - 1 / 6) < 1e-12
r = pd.read_csv(base / "replay.csv", float_precision="round_trip")
assert (r.pass_current == (r.max_abs <= r.guard)).all() and (
    r.pass_old == (r.max_abs <= r.old_guard)
).all()
assert not r.duplicated("case config model arm mode".split()).any()
# Validate all displayed timing denominators separately from the estimate calculations.
tables = base.parent / "results/timing"
sizes = data.groupby(["variant", "pollutant"]).case.nunique()
for name in ["timing", "fitted_models", "consecutive", "influence"]:
    table = pd.read_csv(tables / (name + ".csv"))
    for row in table.itertuples():
        m = sizes.loc[row.variant]
        n = int(m.sum())
        poll = getattr(row, "pollutant", "EQUAL6")
        if poll == "EQUAL5":
            n -= int(m.loc[row.scope[5:]])
        elif poll != "EQUAL6":
            n = int(m.loc[poll])
        if name == "influence":
            assert row.excluded_for_sensitivity == 18 and row.nq_full == n
        else:
            assert row.nq == n
