"""Hourly UTC reconstruction. All timestamps label the ends of observation intervals."""

import decimal
import hashlib
import math
import zipfile

import numpy as np
import pandas as pd

PARAMS = {
    "CO": "42101",
    "NO2": "42602",
    "SO2": "42401",
    "O3": "44201",
    "PM25": "88101",
    "PM10": "81102",
}

UNITS = {
    "CO": "Parts per million",
    "NO2": "Parts per billion",
    "SO2": "Parts per billion",
    "O3": "Parts per million",
    "PM25": "Micrograms/cubic meter (LC)",
    "PM10": "Micrograms/cubic meter (25 C)",
}
# US state codes and the District of Columbia.
US = frozenset(
    map(
        int,
        "1 2 4 5 6 8 9 10 11 12 13 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 48 49 50 51 53 54 55 56".split(),
    )
)
HOUR = 3600 * 10**9
START = pd.Timestamp("2021-01-01", tz="UTC").value
TRAIN_END = pd.Timestamp("2024-01-01", tz="UTC").value

STOP = pd.Timestamp("2026-01-01", tz="UTC").value
POLS = {"CO": 10, "NO2": 8, "SO2": 1, "PM25": 6001, "PM10": 5, "O3": 7}
GROUPS = {
    "all_strata": (0, 24),
    "zero": (0, 0),
    "near_no_history": (1, 4),
    "low": (5, 11),
    "medium": (12, 17),
    "high": (18, 24),
}
GRID = pd.date_range("2021-01-01", "2026-01-01", freq="h", inclusive="left", tz="UTC")
L = len(GRID)
YEARS = GRID.year.to_numpy()


def windows(a, s, t):
    return a[s[:, None], t[:, None] + np.arange(-23, 1)[None, :]]


def features(a, geo, s, t):
    """Six calendar features, two coordinates, the target mask and its value."""
    v = windows(a, s, t)
    mask = np.isfinite(v).astype("float32")
    hours = t[:, None] + np.arange(-23, 1)[None, :]
    dates = pd.to_datetime((START + hours.ravel() * HOUR), utc=True)
    parts = [
        dates.hour.to_numpy() / 24,
        dates.dayofweek.to_numpy() / 7,
        (dates.dayofyear.to_numpy() - 1) / 365.25,
    ]
    channels = []
    for vcal in parts:
        channels.extend(
            [np.sin(2 * np.pi * vcal).reshape(-1, 24), np.cos(2 * np.pi * vcal).reshape(-1, 24)]
        )
    channels.extend(
        [
            np.broadcast_to(geo[s, 0, None] / 90, v.shape),
            np.broadcast_to(geo[s, 1, None] / 180, v.shape),
            mask,
            v,
        ]
    )
    return np.stack(channels, axis=-1).astype("float32")


def topology(coords, sites):
    """Return the five nearest EPA stations and their distances in kilometres."""
    c = np.radians(coords)
    d = c[:, None, :] - c[None, :, :]
    dist = (
        2
        * 6371
        * np.arcsin(
            np.sqrt(
                np.clip(
                    np.sin(d[:, :, 0] / 2) ** 2
                    + np.cos(c[:, None, 0])
                    * np.cos(c[None, :, 0])
                    * np.sin(d[:, :, 1] / 2) ** 2,
                    0,
                    1,
                )
            )
        )
    )
    np.fill_diagonal(dist, np.inf)
    ix = np.argsort(dist, axis=1, kind="stable")[:, :5]
    return ix, dist[np.arange(len(sites))[:, None], ix]


def distance(a, b):
    """Return the great-circle distance in metres for two (latitude, longitude) pairs."""
    lat1, lon1, lat2, lon2 = map(math.radians, [a[0], a[1], b[0], b[1]])
    z = (
        math.sin((lat1 - lat2) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon1 - lon2) / 2) ** 2
    )
    return 12742000 * math.asin(math.sqrt(min(1, max(0, z))))


def quantum(g, axis, floor):
    vals = g["raw_pos"].split() if isinstance(g["raw_pos"], str) else g["raw_pos"]
    vals = vals[::-1] if g["axis"].startswith("longitude") else vals
    try:
        return max(
            floor,
            float(decimal.Decimal(10) ** decimal.Decimal(str(vals[axis])).as_tuple().exponent),
        )
    except Exception:
        return floor


def compatible(a, b, floor=1e-4):
    return all(
        abs(a[k] - b[k]) <= (quantum(a, i, floor) + quantum(b, i, floor)) / 2 + 1e-11
        for i, k in enumerate(["lat", "lon"])
    )


def hist_count(mask):
    cs = np.r_[0, np.cumsum(mask, dtype="int32")]
    a = np.zeros(L, "int16")
    a[23:] = cs[24:] - cs[:-24]
    return a


# An empty qualifier is also eligible.
ACCEPTED_QUALIFIERS = frozenset(
    [""]
    + "1V 7 A B C D E F G H I IA IB IC ID IE IF IG IH II IJ IK IL IM IN IO IP IQ IR IS IT IU J K L M MD N O P Q R RA RB RC RD RE RF RG RH RI RJ RK RL RM RN RO RP RQ RR RS RT RU S U V VB XS Z".split()
)


def parse_us(src, pol, year):
    """Filter hourly AQS records and resolve duplicates at each sampling point."""
    offset = 0
    accepted = []
    with zipfile.ZipFile(src) as z:
        members = [n for n in z.namelist() if n.lower().endswith(".csv")]
        assert len(members) == 1
        for raw in pd.read_csv(
            z.open(members[0]), dtype=str, keep_default_na=False, chunksize=250000
        ):
            raw = raw.reset_index(drop=True)
            n = len(raw)
            end = (
                pd.to_datetime(
                    raw["Date GMT"] + " " + raw["Time GMT"],
                    format="%Y-%m-%d %H:%M",
                    errors="coerce",
                    utc=True,
                )
                + pd.Timedelta(hours=1)
            ).dt.as_unit("ns")
            value = pd.to_numeric(raw["Sample Measurement"], errors="coerce").to_numpy(
                dtype=float
            )
            lat = pd.to_numeric(raw["Latitude"], errors="coerce")
            lon = pd.to_numeric(raw["Longitude"], errors="coerce")
            state = pd.to_numeric(raw["State Code"], errors="coerce")
            ok = (
                raw["Parameter Code"].eq(PARAMS[pol])
                & raw["Units of Measure"].eq(UNITS[pol])
                & np.isfinite(value)
                & raw["Qualifier"].isin(ACCEPTED_QUALIFIERS)
                & raw["Method Type"].isin(["FRM", "FEM"])
                & end.notna()
                & raw["Time GMT"].str.fullmatch(r"\d\d:00")
                & state.isin(US)
                & raw["Datum"].eq("WGS84")
                & lat.between(-90, 90)
                & lon.between(-180, 180)
            )
            if pol == "PM25":
                ok &= ~raw["Method Code"].isin(["236", "238"])
            d = pd.DataFrame(
                {
                    "site": raw["State Code"].str.zfill(2)
                    + "-"
                    + raw["County Code"].str.zfill(3)
                    + "-"
                    + raw["Site Num"].str.zfill(4),
                    "poc": pd.to_numeric(raw["POC"], errors="raise").astype("int16"),
                    "end_ns": end.astype("int64"),
                    "value": value.astype("float32"),
                    "lat": lat.astype("float64"),
                    "lon": lon.astype("float64"),
                    "method": pd.to_numeric(raw["Method Code"], errors="coerce")
                    .fillna(-1)
                    .astype("int16"),
                    "method_rank": raw["Method Type"]
                    .map({"FRM": 0, "FEM": 1})
                    .fillna(99)
                    .astype("int8"),
                    "source_row": np.arange(offset + 2, offset + n + 2, dtype=np.int64),
                    "source_year": np.full(n, year, dtype=np.int16),
                }
            )
            accepted.append(d.loc[ok])
            offset += n
    data = pd.concat(accepted, ignore_index=True)
    del accepted
    # Stable deterministic selection, with same-method contradictory duplicates removed entirely.
    keys = ["site", "poc", "end_ns"]
    order = keys + ["method_rank", "method", "source_row"]
    data.sort_values(order, kind="stable", inplace=True)
    dup = data.duplicated(keys, keep=False)
    dd = data.loc[dup].copy()
    if len(dd):
        conflict = (
            dd.groupby(keys + ["method_rank", "method"])["value"].transform("nunique").gt(1)
        )
        # Exclude the entire monitor-hour when its preferred rank/method is contradictory.
        best = dd.drop_duplicates(keys).set_index(keys)[["method_rank", "method"]]
        cd = dd.loc[conflict].merge(best.reset_index(), on=keys + ["method_rank", "method"])
        badkeys = pd.MultiIndex.from_frame(cd[keys].drop_duplicates())
        invalid = pd.MultiIndex.from_frame(data[keys]).isin(badkeys)
        data = data.loc[~invalid]
    data = data.drop_duplicates(keys, keep="first")

    return data[
        ["site", "poc", "lat", "lon", "end_ns", "value", "source_year", "source_row"]
    ].reset_index(drop=True)


def us_network(data):
    """Choose one monitor per site using training coverage and stable coordinates."""
    # Source files use local years: split only by UTC completion, never by filename.
    data = data.loc[data.end_ns.between(START, STOP - 1)].copy()
    data["year"] = pd.to_datetime(data.end_ns, utc=True).dt.year
    train = data.loc[data.end_ns < TRAIN_END]
    counts = (
        train.groupby(["site", "poc", "year"])
        .end_ns.nunique()
        .unstack("year", fill_value=0)
        .reindex(columns=[2021, 2022, 2023], fill_value=0)
    )
    counts.columns = ["hours2021", "hours2022", "hours2023"]
    counts["min_annual"] = counts.min(axis=1)
    counts["total"] = counts.iloc[:, :3].sum(axis=1)
    geom = train.groupby(["site", "poc"]).agg(
        lat=("lat", "median"),
        lon=("lon", "median"),
        lat_min=("lat", "min"),
        lat_max=("lat", "max"),
        lon_min=("lon", "min"),
        lon_max=("lon", "max"),
    )
    counts = counts.join(geom).reset_index()
    counts["stable_geo"] = (counts.lat_max - counts.lat_min <= 0.001) & (
        counts.lon_max - counts.lon_min <= 0.001
    )
    # POC selection does not depend on measurement magnitudes or later years.
    candidates = (
        counts.loc[counts.stable_geo & (counts.min_annual > 0)]
        .sort_values(
            ["site", "min_annual", "total", "poc"],
            ascending=[True, False, False, True],
            kind="stable",
        )
        .drop_duplicates("site")
        .sort_values("site")
    )
    sites = candidates.site.to_numpy(dtype=str)
    indices = {s: i for i, s in enumerate(sites)}
    chosen = data.merge(
        candidates[["site", "poc", "lat", "lon"]], on=["site", "poc"], suffixes=("", "_frozen")
    )
    stable = (abs(chosen.lat - chosen.lat_frozen) <= 0.001) & (
        abs(chosen.lon - chosen.lon_frozen) <= 0.001
    )
    chosen = chosen.loc[stable].sort_values(
        ["site", "end_ns", "source_year", "source_row"], kind="stable"
    )
    # Local-year partition boundary duplicate identities: refuse unequal values.
    dup = chosen.duplicated(["site", "end_ns"], False)
    if dup.any():
        assert not chosen.loc[dup].groupby(["site", "end_ns"]).value.nunique().gt(1).any(), (
            "CROSS_SOURCE_CONFLICT"
        )
    chosen = chosen.drop_duplicates(["site", "end_ns"])

    a = np.full((len(sites), L), np.nan, dtype="float32")
    si = chosen.site.map(indices).to_numpy()
    ti = ((chosen.end_ns - START) // HOUR).to_numpy(dtype=int)
    a[si, ti] = chosen.value
    return candidates.reset_index(drop=True), a


def us_roster(network, seed):
    eligible = np.flatnonzero(network.min_annual.to_numpy() >= 876)
    return np.sort(np.random.default_rng(seed).choice(eligible, 100, replace=False))


def parse_europe(path, sampling_point, pollutant, periods):
    """Return the period-filtered series and the mask before period selection."""
    a = pd.read_parquet(path)
    assert a.Samplingpoint.eq(sampling_point).all() and a.Pollutant.eq(POLS[pollutant]).all()
    assert a.End.dt.tz is None and a.Start.dt.tz is None
    end = (a.End - pd.Timedelta(hours=1)).dt.tz_localize("UTC")
    f = a.Unit.map({"ug.m-3": 1.0, "µg.m-3": 1.0, "μg.m-3": 1.0, "mg.m-3": 1000.0})
    x = pd.to_numeric(a.Value, errors="coerce").astype(float)
    y = x * f
    criteria = {
        "verification": a.Verification.eq(1),
        "validity": a.Validity.isin([1, 4] if pollutant == "O3" else [1]),
        "duration": (a.End - a.Start).eq(pd.Timedelta(hours=1)),
        "aggregation": a.AggType.eq("hour"),
        "hour": end.dt.minute.eq(0) & end.dt.second.eq(0),
        "finite": np.isfinite(y),
        "units": f.notna(),
        "in_grid": (end >= GRID[0]) & (end < pd.Timestamp(STOP, unit="ns", tz="UTC")),
    }
    good = pd.DataFrame(criteria).all(axis=1)
    z = pd.DataFrame(dict(utc=end[good], canonical=y[good]))
    conflict = z.groupby("utc").canonical.nunique()
    bad = conflict[conflict > 1].index
    z = z[~z.utc.isin(bad)].drop_duplicates("utc").sort_values("utc")

    raw = np.full(L, np.nan, dtype="float32")
    ix = ((z.utc - GRID[0]) / pd.Timedelta(hours=1)).astype(int)
    raw[ix] = z.canonical
    ends = START + np.arange(L, dtype=np.int64) * HOUR
    permitted = np.zeros(L, bool)
    for year, start, stop in periods:
        permitted |= (YEARS == year) & (ends - HOUR >= start) & (ends <= stop)
    return np.where(permitted, raw, np.float32(np.nan)), np.isfinite(raw)


def europe_pool(points, variant, pol):
    # Deterministic hash order reproduces the actual 100-station cap in Section 4.

    assert variant in ["STANDARD", "MULTIYEAR_STABLE"]
    candidates = [
        p
        for p in points
        if p["training_eligible"]
        and (variant == "STANDARD" or p["enhanced_multiyear_stable_subset"])
    ]
    dedup = {}
    for p in sorted(
        candidates,
        key=lambda p: (
            p["physical_station_key"],
            p["pollutant"],
            -min(p["training_year_hours"]),
            -sum(p["training_year_hours"]),
            p["samplingpoint"],
        ),
    ):
        dedup.setdefault((p["physical_station_key"], p["pollutant"]), p)
    sources = list(dedup.values())
    auxlookup = {(p["physical_station_key"], p["pollutant"]): p for p in sources}
    # The cap applies only to target stations. Other pollutants may use the full lookup.
    eligible = (p for p in sources if p["pollutant"] == pol)
    capped = sorted(eligible, key=lambda p: hashlib.sha256(p["station_id"].encode()).digest())[
        :100
    ]
    return sorted(capped, key=lambda p: p["station_id"]), auxlookup


def europe_neighbors(geo):
    """Return the nearest EEA station indices and the full distance matrix in metres."""
    n = len(geo)
    d = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i):
            d[i, j] = d[j, i] = distance(geo[i], geo[j])
    return np.argsort(d, axis=1, kind="stable")[:, : min(5, n - 1)], d
