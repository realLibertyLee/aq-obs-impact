"""Format the reconstructed unrounded contrasts in thousandths of a training SD."""

import csv
from pathlib import Path

h = Path.cwd()
labels = {
    "primary": ("Crosses sunrise or sunset", "No crossing"),
    "rise_set": ("Night to day (sunrise)", "Day to night (sunset)"),
    "tday": ("Current hour in daylight", "Current hour at night"),
}
names = {"AQS": "EPA", "STANDARD": "EEA standard", "MULTIYEAR_STABLE": "EEA stable"}
rows = [
    "comparison collection left_group cases_left response_left right_group cases_right response_right difference low high".split()
]


def fmt(v):
    return format(float(v) * 1000, ".2f")


with open(h / "table7.csv") as f:
    for k, v, n, m, left, r, d, lo, hi in list(csv.reader(f))[1:]:
        a, b = labels[k]
        rows.append(
            [
                k,
                names[v],
                a,
                str(int(float(n))),
                fmt(left),
                b,
                str(int(float(m))),
                fmt(r),
                fmt(d),
                fmt(lo),
                fmt(hi),
            ]
        )
assert len(rows) == 10
with open(h / "table7_display.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
