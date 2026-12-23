"""Score one controlled input for a six-hour forecast.

Use rebuild.py pairs to create the input archive. It stores history as a
float32 array (cases, 2, 168), target first and oldest hour first, with NaN
for missing values. The vector y holds the target at step six. Both series
must have a complete final day before applying the masks in masks.csv.

A uses 24 hours. B masks the preceding 144 hours. C retains the earlier local
history. The persistence model runs on a CPU. For Chronos-2 or t0-gamma use
CUDA and the local directory containing config.json and model.safetensors
from the revision in weights.json. The original runs used chronos-forecasting
2.3.2 and tfc-t0 0.6.1, respectively.
"""

import argparse
from pathlib import Path

import controlled
import numpy as np


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "archive", type=Path, help="NPZ with history shaped [n,2,168] and y shaped [n]"
    )
    p.add_argument("output", type=Path)
    p.add_argument("--config", choices=list("ABC"), default="A")
    p.add_argument("--arm", choices=list(controlled.MASKS), default="F0")
    p.add_argument(
        "--model", choices=["Persistence", "gamma", "chronos"], default="Persistence"
    )
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--batch", type=int, default=256)
    args = p.parse_args()
    if args.config == "B" and args.arm == "OT":
        p.error("OT has no counterpart in the masked window.")
    if args.arm not in controlled.arms and args.config != "A":
        p.error("Block schedules use the 24-hour window.")
    if args.batch < 1:
        p.error("Batch size must be positive.")
    with np.load(args.archive, allow_pickle=False) as z:
        x, y = z["history"], z["y"]
        mass = z["mass"] if "mass" in z else np.ones(len(y))
    assert mass.shape == y.shape and np.isfinite(mass).all() and (mass > 0).all()
    assert x.shape == (len(y), 2, 168) and y.ndim == 1 and np.isfinite(y).all()
    visible = controlled.pack(x, args.config, args.arm)
    result = {"mask": np.isfinite(visible)}
    if args.model == "Persistence":
        pred = controlled.persistence(visible)
    else:
        from native import Native, infer

        if not args.checkpoint:
            raise ValueError("Supply the authorized model directory")
        model = Native(args.model, args.checkpoint)
        result["q50"] = infer(model, visible, args.batch)
        pred = result["q50"][:, -1].astype(float)
    errors = abs(pred - y.astype(float))
    with args.output.open("xb") as fp:
        np.savez_compressed(
            fp, prediction=pred, absolute_error=errors, mass=mass, **result
        )
    print(f"MAE {np.average(errors, weights=mass):.8g}")


if __name__ == "__main__":
    main()
