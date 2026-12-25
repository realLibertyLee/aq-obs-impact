"""Recalculate the forecast comparisons from saved errors. No network or GPU needed."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "analysis"
RESULTS = ROOT / "results"
# Scripts within a group share intermediate files. Run groups in the order of the paper.
STEPS = {
    "coverage": ("choices", "america", "observed", "europe", "support"),
    "timing": ("accounting", "coverage", "timing", "other_models", "local_timing"),
    "sources": ("sources", "omissions"),
    "pollutants": ("pollutants",),
    "daylight": (
        "daylight/transitions",
        "daylight/secondary",
        "daylight/units",
        "daylight/table7",
        "daylight/display",
    ),
}
# Names carried by intermediate files used by more than one analysis.
OUTPUT_NAMES = {"source_errors": "cases", "omissions": "omission_intervals"}


def compare_table(work, reference):
    stem = OUTPUT_NAMES.get(reference.stem, reference.stem)
    actual = work / (stem + ".csv")

    def read(path):
        return pd.read_csv(path, float_precision="round_trip")

    pd.testing.assert_frame_equal(
        read(actual),
        read(reference),
        check_dtype=False,
        check_exact=False,
        rtol=1e-10,
        atol=1e-12,
        obj=reference.name,
    )


def run(work):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SCRIPTS)
    for key in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
        environment[key + "_NUM_THREADS"] = "1"
    count = 0
    for name, scripts in STEPS.items():
        for script in scripts:
            subprocess.run(
                [sys.executable, "-B", str(SCRIPTS / (script + ".py"))],
                cwd=work,
                env=environment,
                check=True,
            )
        references = sorted((RESULTS / name).glob("*.csv"))
        if name == "timing":
            # These comparisons use the row labels in the tables to specify the contrasts.
            expected = {
                "consecutive": 36,
                "contributions": 162,
                "fitted_models": 210,
                "influence": 9,
                "longer_window_pct": 24,
                "matching": 15,
                "three_readings": 1,
                "fitted_joint": 6,
                "net_shares": 9,
                "timing": 1152,
            }
            sizes = {p.stem: len(pd.read_csv(p)) for p in references}
            if sizes != expected:
                raise ValueError(f"Unexpected timing tables or row counts: {sizes}")
            for reference in references:
                if reference.stem in {"three_readings", "fitted_joint"}:
                    compare_table(work, reference)
        else:
            for reference in references:
                compare_table(work, reference)
        count += len(references)
        print(f"{name}: {len(references)} tables verified", flush=True)
    assert count == 38
    print("All 38 tables verified.")


if __name__ == "__main__":
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE to enable numerical checks.")
    with tempfile.TemporaryDirectory() as work:
        run(Path(work))
