"""Fit one predictor and score the validation or test groups in runs.csv.

Use the row number passed to rebuild.py prepare and a new output directory.
The original fits used PyTorch 2.7.1, scikit-learn 1.9.0 and CatBoost 1.2.10.
Neural predictors and pretrained tabular models use CUDA. Install the relevant
upstream project under experiments/vendor/<key> as listed in vendors.json.
For TabPFN and TabICL supply --checkpoints with the files in weights.json.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from air import GROUPS

ROOT = Path(__file__).resolve().parent


def fit_stats(x, y):
    """Standardize each input channel using its observed training values."""
    finite = np.isfinite(x)
    count = finite.sum(axis=(0, 1))
    mean = np.nansum(x, axis=(0, 1)) / np.maximum(count, 1)
    var = np.nansum((x - mean) ** 2, axis=(0, 1)) / np.maximum(count, 1)
    std = np.sqrt(var)
    std = np.where(std < 1e-6, 1, std)
    return (
        mean.astype("float32"),
        std.astype("float32"),
        float(np.mean(y)),
        max(float(np.std(y)), 1e-6),
    )


def norm(x, st):
    return np.nan_to_num((x - st[0]) / st[1], nan=0, posinf=0, neginf=0).astype("float32")


def split(z):
    """Place a 48-hour gap between training targets and stopping origins."""
    t = z["target_index"]
    i = np.argsort(t, kind="stable")
    assert len(i) == 5000 and t.max() < 26280
    boundary = t[i[4000]]
    fit = i[t[i] < boundary - 48]
    stop = i[z["origin_index"][i] >= boundary]
    assert len(fit) > 3000 and len(stop) > 500
    return fit, stop


def train(task, tr, checkpoint, scratch):
    model = task.model
    cfg = json.loads((ROOT / "specs.json").read_text())[task.spec]
    us = task.variant == "AQS"
    seed = int(task.seed)
    X, y = tr["X"], tr["y"]
    fit, stop = split(tr)
    full = fit_stats(X, y)
    inner = fit_stats(X[fit], y[fit])
    # European input standardization is held fixed over the full training support.
    if not us:
        inner = (*full[:2], float(y[fit].mean()), max(float(y[fit].std()), 1e-8))
        full = (*full[:2], float(y.mean()), max(float(y.std()), 1e-8))

    def flat(x, z):
        return norm(x, z).reshape(len(x), -1)

    def label(i, z):
        return (y[i] - z[2]) / z[3]

    random.seed(seed)
    np.random.seed(seed)
    if model == "CatBoost":
        from catboost import CatBoostRegressor

        options = {k: v for k, v in cfg.items() if k not in ["id", "patience"]}

        def fresh():
            return CatBoostRegressor(
                **options,
                loss_function="MAE",
                random_seed=seed,
                thread_count=2,
                verbose=False,
                allow_writing_files=False,
                task_type="CPU",
            )

        m = fresh().fit(
            flat(X[fit], inner),
            label(fit, inner),
            eval_set=(flat(X[stop], inner), label(stop, inner)),
            early_stopping_rounds=cfg["patience"],
            use_best_model=True,
        )
        options["iterations"] = 1 + m.get_best_iteration()
        reg = fresh().fit(flat(X, full), label(slice(None), full))
        return lambda x: reg.predict(flat(x, full)) * full[3] + full[2], options["iterations"]
    import torch
    from networks import GRUD, bind_first_prediction_rng, make_model

    device = "cuda:0"
    torch.manual_seed(seed)
    if model in ["TabPFN", "TabICL"]:
        os.environ["HF_HUB_OFFLINE"] = "1"
        info = json.loads((ROOT / "weights.json").read_text())[model]
        if checkpoint is None:
            raise ValueError("Supply --checkpoints for this predictor")
        path = Path(checkpoint) / info["checkpoint_filename"]
        if path.stat().st_size != info["checkpoint_bytes"]:
            raise ValueError("Unexpected checkpoint size")
        xt, yt = flat(X, full), label(slice(None), full)
        jobs = 4 if task.family == "r1" else 2
        if model == "TabPFN":
            import tabpfn.inference as native
            from tabpfn import TabPFNRegressor

            native.should_save_peak_mem = lambda *args, **kwargs: True
            reg = TabPFNRegressor(
                n_estimators=8,
                auto_scale_n_estimators=False,
                model_path=str(path),
                device=device,
                random_state=seed,
                fit_mode="fit_preprocessors",
                show_progress_bar=False,
                categorical_features_indices=[],
                inference_precision="auto",
                memory_saving_mode="auto",
                ignore_pretraining_limits=False,
                n_preprocessing_jobs=jobs,
            )
            reg.fit(xt, yt)
            predictor = bind_first_prediction_rng(reg)
        else:
            from tabicl import TabICLRegressor

            config = {
                k: dict(
                    offload="cpu",
                    safety_factor=0.2,
                    min_batch_size=1,
                    use_amp=False,
                    use_fa3=False,
                )
                for k in ["COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG"]
            }
            reg = TabICLRegressor(
                model_path=str(path),
                checkpoint_version=path.name,
                allow_auto_download=False,
                device=device,
                random_state=seed,
                n_estimators=8,
                batch_size=8,
                kv_cache=False,
                use_amp=False,
                use_fa3=False,
                offload_mode="cpu",
                inference_config=config,
                disk_offload_dir=str(scratch),
                n_jobs=min(jobs, os.cpu_count() or 1) - (os.cpu_count() or 1) - 1,
            )
            reg.fit(xt, yt)
            predictor = reg.predict
        return (
            lambda x: np.asarray(predictor(flat(x, full))).reshape(-1) * full[3] + full[2],
            None,
        )
    batch = cfg["batch_size"]

    def tensor(x):
        return torch.as_tensor(x, device=device)

    @torch.no_grad()
    def evaluate(m, x):
        m.eval()
        return torch.cat([m(x[i : i + batch]) for i in range(0, len(x), batch)])

    def fit_network(ids, st, limit, refit):
        """Select an epoch count on the inner split, then refit on all training rows."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        c = X.shape[-1]
        net = (
            GRUD(c, cfg["d_model"], st)
            if model == "GRU-D"
            else make_model(model.split("+")[0], task.horizon, c, cfg)[0]
        )
        net = net.to(device)
        opt = torch.optim.Adam(
            net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
        xx = tensor(norm(X[ids], st))
        yy = tensor(label(ids, st))
        best, loss, stall = 1, float("inf"), 0
        for epoch in range(limit):
            net.train()
            perm = np.random.default_rng(seed + epoch * 37 + 10000 * refit).permutation(
                len(ids)
            )
            for j in range(0, len(perm), batch):
                ix = perm[j : j + batch]
                opt.zero_grad(set_to_none=True)
                ll = torch.nn.functional.l1_loss(net(xx[ix]), yy[ix])
                assert torch.isfinite(ll)
                ll.backward()
                opt.step()
            if not refit:
                pred = evaluate(net, tensor(norm(X[stop], st)))
                value = float(torch.nn.functional.l1_loss(pred, tensor(label(stop, st))))
                if value < loss:
                    best, loss, stall = epoch + 1, value, 0
                else:
                    stall += 1
                if stall >= cfg["patience"]:
                    break
        return net, best

    _, best = fit_network(fit, inner, cfg["max_epochs"], False)
    del _
    net, _ = fit_network(np.arange(len(y)), full, best, True)
    return (
        lambda x: (
            evaluate(net, tensor(norm(x, full))).cpu().numpy().astype(float) * full[3] + full[2]
        ),
        best,
    )


def score(y, p, scale):
    error = p.astype(float) - y
    assert np.isfinite(error).all()
    return dict(
        n=len(y),
        abs_sum=float(abs(error).sum()),
        square_sum=float((error**2).sum()),
        scale=float(scale),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("row", type=int, help="one-based data row in runs.csv")
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    args = parser.parse_args()
    assert args.row >= 1
    task = pd.read_csv(ROOT / "runs.csv").iloc[args.row - 1]
    stem = f"{task.variant}_{task.pollutant}_{task.horizon}_{task.seed}_{task.view}"

    def read(name):
        return dict(np.load(args.cache / stem / (name + ".npz"), allow_pickle=False))

    tr = read("train")
    args.out.mkdir(parents=True, exist_ok=False)
    predictor, iterations = train(task, tr, args.checkpoints, args.out / "scratch")
    scores = {}
    for g in GROUPS:
        z = read(("test_" if task.year == 2025 else "validation_") + g)
        p = predictor(z["X"])
        scores[g] = score(z["y"], p, tr["y"].std())
        np.savez_compressed(
            args.out / (g + ".npz"),
            prediction=p,
            **{k: z[k] for k in ["site_index", "origin_index", "target_index", "y"]},
        )
    (args.out / "scores.json").write_text(
        json.dumps(dict(iterations=iterations, groups=scores), indent=2)
    )


if __name__ == "__main__":
    main()
