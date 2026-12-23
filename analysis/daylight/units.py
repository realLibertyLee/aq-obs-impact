"""Sensitivity to using concentration units within a collection."""

import pandas as pd

from design import calculate, d, groupw, h, summarize

for c in d.columns:
    if c.endswith(("_F", "_O")):
        d[c] = d[c] * d.scale
rows = []
for v, z in d[d.pollutant == "O3"].groupby("variant"):
    for k, option in [("primary", "any"), ("rise_set", "rise_set"), ("tday", "tday")]:
        R, _ = calculate(z, groupw(z.local.max() + 1, 53062026), direction=option)
        for (hh, m, q), x in R.items():
            if m in ["chronos", "gamma"] and hh in [24, 168]:
                rows.append(
                    [
                        v,
                        "ppb" if v == "AQS" else "ug/m3",
                        k,
                        hh,
                        m,
                        q,
                        *summarize(x * (1000 if v == "AQS" else 1)),
                    ]
                )
a = pd.DataFrame(
    rows, columns="variant unit comparison hours model quantity estimate lo hi valid".split()
)
a.to_csv(h / "physical.csv", index=False)
