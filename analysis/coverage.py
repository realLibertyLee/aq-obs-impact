"""Natural support at three observations, with one use of each physical forecast per match."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

root = Path(__file__).resolve().parents[1]
t = pd.read_csv(root / "inputs/coverage.csv")
assert len(t) == 14802
times = t.age_pattern.map(lambda v: tuple(sorted(map(int, v.split()))))
assert times.map(len).eq(3).all() and min(times.map(min)) == 0
assert (times.map(min) == t.age_h).all()
assert (t.source_mask_age0_first.str.count("1") == t.valid_h1).all()
assert t.qid.nunique() == 5262
assert not times.isin([(0, 12, 23), (6, 12, 23)]).any()

# The string starts with a prefix. The next character represents the forecast hour.
ok = t.source_mask_age0_first.map(lambda s: all(s[j + 1] == "1" for j in (1, 2, 4, 5, 7, 8)))
records = []
for variant, z in t[ok].drop_duplicates(["variant", "instance"]).groupby("variant"):
    current = z[z.age_h == 0]
    older = z[z.age_h >= 6]

    def counts(x, y):
        return [x.qid.nunique(), y.qid.nunique(), x.shape[0], y.shape[0]]

    records.append([variant, "eligible", *counts(current, older), np.nan])
    for ix in range(4):
        cols = ["pollutant", "site", "series"] + ["quarter", "utc_hour", "valid_h1"][:ix]
        x = current.merge(older[cols].drop_duplicates(), on=cols)
        y = older.merge(current[cols].drop_duplicates(), on=cols)
        edges = (
            x[cols + ["qid"]]
            .merge(y[cols + ["qid"]], on=cols)[["qid_x", "qid_y"]]
            .drop_duplicates()
        )
        result = 0
        if len(edges):
            # Pair forecasts without reusing either physical case.
            a, u = pd.factorize(edges.qid_x)
            b, v = pd.factorize(edges.qid_y)
            m = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(u), len(v)))
            result = int((maximum_bipartite_matching(m, perm_type="column") >= 0).sum())
        records.append([variant, "L" + str(ix + 1), *counts(x, y), result])
df = pd.DataFrame(
    records,
    columns="variant stage fresh_q stale_q fresh_instances stale_instances max_pairs".split(),
)
ref = pd.read_csv(root / "results/timing/matching.csv")
pd.testing.assert_frame_equal(df, ref, check_dtype=False)
