"""Check the 2024 US shortlist, preserving its candidate order for ties."""

import json
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
d = pd.read_csv(root / "inputs/us_validation.csv", float_precision="round_trip")
keys = "model pollutant horizon seed view".split()
assert d.n.gt(0).all() and set(d.stratum) == {"low", "medium", "high"}
assert not d.duplicated(keys + ["priority", "stratum"]).any()
d["mae"] = d.error_sum / d.n
s = (
    d.groupby(keys + ["priority", "candidate"])
    .agg(score=("mae", "mean"), size=("stratum", "size"), selected=("recorded", "mean"))
    .reset_index()
)
assert s["size"].eq(3).all() and s.groupby(keys).score.size().eq(2).all()
s = s.sort_values(["score", "priority"]).drop_duplicates(keys)
assert s.selected.eq(1).all() and len(s) == 900 and sum(d.recorded) == 2700
a = pd.read_csv(root / "experiments/runs.csv")
b = a[(a.year == 2025) & (a.family == "r1") & a.model.isin(s.model)]
t = s.merge(b, on=keys, validate="1:1")
assert len(t) == len(s)
short = json.loads((root / "experiments/shortlist.json").read_text())
spec = json.loads((root / "experiments/specs.json").read_text())
for r in t.itertuples():
    assert short[r.candidate] == spec[r.spec], (r.candidate, r.spec)
