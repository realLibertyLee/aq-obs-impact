"""Prepare hourly records and the input cache for one row of runs.csv.

fetch    Download missing files from the URLs recorded in sources.csv.
check    Compare local file sizes with those recorded at acquisition.
axes     Build hourly grids for the selected archive in a new directory.
prepare  Construct the inputs for the selected row of runs.csv.
pairs    Assemble six-hour cases with complete local and neighboring histories.

Use --row to prepare a single experiment. Alternatively, fetch, check and axes
accept --network EPA or --network EEA. By default they use both archives.
The original preprocessing used NumPy 2.4.6, pandas 3.0.5 and PyArrow 24.0.0.
"""

import argparse
import json
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import sampling as s
from air import POLS, parse_europe, parse_us, us_network

root = Path(__file__).resolve().parent
inventory = pd.read_csv(root / "sources.csv")


def verified(path, row):
    if path.stat().st_size != row.bytes:
        raise ValueError(
            f"{row.filename} has {path.stat().st_size} bytes. The file retrieved on "
            f"{row.retrieved_utc[:10]} had {row.bytes} bytes. Check the source version."
        )


def download(row, path):
    """Retry temporary outages and publish the file only after checking its size."""
    url = urllib.parse.urlsplit(row.url)
    if url.scheme != "https" or url.hostname not in {
        "aqs.epa.gov",
        "eeadmz1batchservice02.blob.core.windows.net",
    }:
        raise ValueError(f"Unexpected download source for {row.filename}")
    for attempt in range(3):
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            with urllib.request.urlopen(row.url, timeout=90) as stream, tmp.open("wb") as f:
                result = urllib.parse.urlsplit(stream.url)
                if result.scheme != "https" or result.hostname != url.hostname:
                    raise ValueError("Unexpected redirect")
                shutil.copyfileobj(stream, f)
            verified(tmp, row)
            tmp.replace(path)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if isinstance(error, urllib.error.HTTPError):
                error.close()
                if error.code not in (500, 502, 503, 504):
                    raise
            if attempt == 2:
                raise RuntimeError(f"Download failed for {row.filename}. Rerun fetch to resume.") from error
            print(f"Retrying {row.filename} after {error}", flush=True)
            time.sleep(2 ** (attempt + 1))
        finally:
            tmp.unlink(missing_ok=True)


def acquire(folder, files, fetch=False):
    """Fetch missing files on request and verify each file against the recorded size."""
    if fetch:
        folder.mkdir(parents=True, exist_ok=True)
    for row in files.itertuples():
        path = folder / row.filename
        if fetch and not path.exists():
            print(f"Downloading {row.filename}", flush=True)
            download(row, path)
        elif not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run fetch with the same selection.")
        verified(path, row)


def build(raw, out, files):
    """Create the hourly axes. EEA periods and coordinates are in admission.json."""
    acquire(raw, files)
    out.mkdir(parents=True, exist_ok=False)
    for pol, rows in files[files.network == "AQS"].groupby("pollutant"):
        frames = [
            parse_us(raw / r.filename, pol, int(r.filename[-8:-4])) for r in rows.itertuples()
        ]
        net, values = us_network(pd.concat(frames, ignore_index=True))
        net.to_csv(out / (pol + ".csv"), index=False)
        np.save(out / (pol + ".npy"), values)
        del frames, values
    if not files.network.eq("E1a").any():
        return
    points = json.loads((root / "admission.json").read_text())
    result = [
        parse_europe(raw / q["file"], q["samplingpoint"], q["pollutant"], q["intervals"])
        for q in points
    ]
    np.savez_compressed(
        out / "europe.npz",
        values=np.stack([a[0] for a in result]),
        original=np.stack([a[1] for a in result]),
    )


def uses_other_pollutants(view):
    return view in {"S1_CONTEXT", "P1_10", "P1_11"}


def files_for(task):
    if task.variant != "AQS":
        return inventory[inventory.network == "E1a"]
    files = inventory[inventory.network == "AQS"]
    return files if uses_other_pollutants(task.view) else files[files.pollutant == task.pollutant]


def bank(path, variant, pol, seed, view="S1_CONTEXT"):
    if variant == "AQS":
        nets = {
            p: (
                pd.read_csv(
                    path / (p + ".csv"), float_precision="round_trip", dtype={"site": str}
                ),
                np.load(path / (p + ".npy"), mmap_mode="r"),
            )
            for p in (POLS if uses_other_pollutants(view) else [pol])
        }
        return s.america(nets, pol, seed, include_aux=uses_other_pollutants(view))
    points = json.loads((root / "admission.json").read_text())
    z = np.load(path / "europe.npz", allow_pickle=False)
    axes = {}
    for p, x, raw in zip(points, z["values"], z["original"], strict=True):
        key = p["samplingpoint"]
        axes[key] = (x, raw)
        hours = [int(np.isfinite(x[i : i + 8760]).sum()) for i in [0, 8760, 17520]]
        p.update(training_year_hours=hours, training_eligible=min(hours) >= 876)
    return s.europe(axes, points, variant, pol)


def task_at(row):
    runs = pd.read_csv(root / "runs.csv")
    if not 1 <= row <= len(runs):
        raise ValueError(f"Use a data row between 1 and {len(runs)} in runs.csv.")
    return runs.iloc[row - 1]


def prepare(path, cache, row):
    task = task_at(row)
    b = bank(path, task.variant, task.pollutant, task.seed, task.view)
    target = cache / f"{b.variant}_{b.pol}_{task.horizon}_{task.seed}_{task.view}"
    target.mkdir(parents=True, exist_ok=False)
    for name, rows in s.plans(b, task.horizon, task.seed).items():
        data = s.matrix(b, rows, task.horizon, task.view)
        np.savez_compressed(target / (name + ".npz"), **data)
    print(target)


def prepare_pairs(path, cache, variant, pollutant):
    """Recover the six-hour cases from all five natural samples for one pollutant."""
    import controlled

    rows, links, series = [], [], {}
    for seed in (10, 20, 30, 40, 50):
        b = bank(path, variant, pollutant, seed, "S0_TARGET24")
        series.update(zip(b.sites, b.target))
        targets, times = s.plans(b, 6, seed)["test_all_strata"].T
        donors = b.neighbors[:, 0]
        ids = dict(variant=variant, pollutant=pollutant, topology_id=seed)
        # Each eligible station has one selected series for this pollutant.
        links.append(pd.DataFrame(dict(
            **ids, series_id=b.sites, physical_site_id=b.sites, input_rank=1,
            neighbor_series_id=b.sites[donors], neighbor_site_id=b.sites[donors],
        )))
        local = s.windows(b.target, targets, times)
        neighbor = s.windows(b.target, donors[targets], times)
        rows.append(pd.DataFrame(dict(
            **ids, series_id=b.sites[targets], physical_site_id=b.sites[targets],
            group="all_strata", horizon_h=6, origin_index=times, target_index=times + 6,
            H=np.isfinite(local).sum(1), valid_h1=np.isfinite(neighbor).sum(1),
        )))
    cases = controlled.cases(pd.concat(rows), pd.concat(links))
    x, y = controlled.histories(series, cases)
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / f"{variant}_{pollutant}_pairs.npz"
    with output.open("xb") as stream:
        np.savez_compressed(
            stream, history=x, y=y, mass=cases.mass.to_numpy(),
            origin_index=cases.origin_index.to_numpy(),
            local=cases.series_id.to_numpy(dtype=str),
            neighbor=cases.neighbor_series_id.to_numpy(dtype=str),
        )
    print(f"{output}   {int(round(cases.mass.sum()))} cases, {len(cases)} pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("step", choices=["check", "fetch", "axes", "prepare", "pairs"])
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--network", choices=["EPA", "EEA"], help="restrict fetch, check or axes")
    p.add_argument("--raw", type=Path, default=Path("raw"), help="source files (default: raw)")
    p.add_argument("--axes", type=Path, default=Path("axes"))
    p.add_argument("--cache", type=Path, default=Path("cache"))
    selection.add_argument("--row", type=int, help="one-based data row in runs.csv")
    p.add_argument("--collection", choices=["AQS", "STANDARD", "MULTIYEAR_STABLE"])
    p.add_argument("--pollutant", choices=list(POLS))
    a = p.parse_args()
    if a.step == "pairs":
        if not a.collection or not a.pollutant or a.network or a.row is not None:
            p.error("pairs takes --collection and --pollutant, using all five seeds.")
        prepare_pairs(a.axes, a.cache, a.collection, a.pollutant)
        p.exit()
    if a.collection or a.pollutant:
        p.error("--collection and --pollutant apply only to pairs.")
    files = inventory
    if a.row is not None:
        files = files_for(task_at(a.row))
    elif a.network:
        if a.step == "prepare":
            p.error("prepare takes its network from the selected row in runs.csv")
        source = {"EPA": "AQS", "EEA": "E1a"}[a.network]
        files = inventory[inventory.network == source]
    if a.step in ["check", "fetch"]:
        acquire(a.raw, files, fetch=a.step == "fetch")
        print(f"Checked {len(files)} file sizes in {a.raw}")
    elif a.step == "axes":
        build(a.raw, a.axes, files)
    else:
        prepare(a.axes, a.cache, 1 if a.row is None else a.row)
