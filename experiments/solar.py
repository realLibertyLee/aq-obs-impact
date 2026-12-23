"""Optional reconstruction from the original station coordinates and UTC origins."""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd


def classify(angles):
    assert angles.shape[0] == 15 and np.isfinite(angles).all()
    result = {}
    for offset, label in enumerate(["start", "phase", "end"]):
        day = angles[offset : offset + 13] > -50 / 60
        count = (day[1:] != day[:-1]).sum(axis=0)
        assert (count <= 2).all()
        result[label] = np.where(count == 2, 4, day[0].astype(int) * 2 + day[-1])
    return result


def elevation(frame, engine):
    if engine == "pvlib":
        assert version("pvlib") == "0.16.2"
        from pvlib.solarposition import get_solarposition
    elif engine == "astral":
        assert version("astral") == "3.2"
        from astral import Observer
        from astral.sun import elevation as geometric
    else:
        raise KeyError(engine)
    x = frame.reset_index(drop=True)
    time = pd.to_datetime(x.origin_utc, utc=True)
    assert time.dt.year.eq(2025).all() and time.dt.floor("h").eq(time).all()
    assert x.lat.between(-90, 90).all() and x.lon.between(-180, 180).all()
    angles = np.full((15, len(x)), np.nan)
    for (lat, lon), z in x.groupby(["lat", "lon"]):
        index = pd.DatetimeIndex(time.iloc[z.index].repeat(15)) - pd.to_timedelta(
            np.tile(np.arange(14, -1, -1) * 30, len(z)), unit="min"
        )
        if engine == "pvlib":
            val = get_solarposition(
                index, lat, lon, altitude=0, method="nrel_numpy", delta_t=69
            )["elevation"].to_numpy()
        else:
            observer = Observer(latitude=lat, longitude=lon, elevation=0)
            val = np.array(
                [geometric(observer, d.to_pydatetime(), with_refraction=False) for d in index]
            )
        angles[:, z.index] = val.reshape(-1, 15).T
    return angles


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("origins", type=Path, help="ordered CSV with origin_utc,lat,lon")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    f = pd.read_csv(args.origins, float_precision="round_trip")
    a = elevation(f, "pvlib")
    second = classify(elevation(f, "astral"))["phase"]
    with args.output.open("xb") as fp:
        np.savez_compressed(fp, angles=a, second=second, **classify(a))
