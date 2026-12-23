"""Local checkpoint interfaces. No remote loading."""

import dataclasses
import json
import logging
from pathlib import Path

import numpy as np


class ReplacementLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.count = 0

    def emit(self, record):
        if "non-finite prediction values" in record.getMessage():
            self.count += int(record.args[0])


class FrozenPredictor:
    """Verify that padding and batching preserve visible hours and station groups."""

    def __init__(self, name, path, device="cuda:0"):
        import os

        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
        )
        import torch

        self.torch = torch
        self.device = device
        self.name = name
        path = Path(path)
        lock = json.loads(Path(__file__).with_name("weights.json").read_text())[name]
        if (path / "model.safetensors").stat().st_size != lock["bytes"]:
            raise ValueError(f"Check the weights for {name} at revision {lock['commit']}")
        self.seen = False
        if name == "chronos":
            from chronos import Chronos2Pipeline

            self.model = Chronos2Pipeline.from_pretrained(
                str(path), device_map=self.device, dtype=torch.float32, local_files_only=True
            )
            self.model.model.eval()
            self.model.model.register_forward_pre_hook(self._chronos_hook, with_kwargs=True)
        else:
            from t0.torch import T0Forecaster

            self.model = (
                T0Forecaster.from_pretrained(str(path), local_files_only=True)
                .to(self.device)
                .eval()
            )
            self.model.register_forward_pre_hook(self._t0_hook)
        self.logger = ReplacementLog()
        logging.getLogger("t0").addHandler(self.logger)
        assert (
            next((self.model if name == "gamma" else self.model.model).parameters()).dtype
            == torch.float32
        )
        if name == "gamma":
            assert not self.model.scaler.zero_no_value and self.model._amp_dtype is None

    def _record(self, mask, groups):
        actual = mask.detach().cpu().numpy()
        self.seen = True
        expected = self.expected
        assert actual.shape == expected.shape and np.array_equal(actual, expected), (
            "native historical mask differs"
        )
        assert np.array_equal(groups.detach().cpu().numpy(), self.expected_groups), (
            "episode grouping differs"
        )

    def _chronos_hook(self, module, args, kwargs):
        ctx = kwargs["context"]
        actual = self.torch.isfinite(ctx[:, -self.expected.shape[1] :])
        self._record(actual, kwargs["group_ids"])

    def _t0_hook(self, module, args):
        series = args[0]
        mask = series.mask
        future = int((mask[0] == 4).sum().item())
        stop = mask.shape[1] - future
        assert future >= 1 and (mask[:, stop:] == 4).all().item()
        assert series.variate_type[:, -1].tolist() == self.expected_roles
        self._record(
            mask[:, stop - self.expected.shape[1] : stop] == 0, series.group_ids[:, -1]
        )


class Native(FrozenPredictor):
    def forecast(self, batch, horizon=6, levels=(0.5,)):
        """Request quantiles for each step, keeping station pairs independent."""
        t = self.torch
        b = np.asarray(batch, dtype=np.float32)
        n, c, L = b.shape
        flat = b.reshape(n * c, L)
        self.expected = np.isfinite(flat)
        self.expected_groups = np.repeat(np.arange(n), c)
        self.expected_roles = np.tile([0] + [1] * (c - 1), n).tolist()
        self.seen = False
        before = self.logger.count
        with t.inference_mode():
            if self.name == "chronos":
                inputs = [
                    dict(target=v[0], past_covariates={f"S{i:03}": v[i] for i in range(1, c)})
                    for v in b
                ]
                qs, _ = self.model.predict_quantiles(
                    inputs,
                    prediction_length=horizon,
                    quantile_levels=list(levels),
                    batch_size=n * c,
                    cross_learning=False,
                )
                out = np.stack([np.asarray(q[0]) for q in qs])
            else:
                from t0.data import TimeSeries, VariateType

                ts = TimeSeries.from_array(
                    t.as_tensor(flat, device=self.device),
                    group_ids=t.as_tensor(self.expected_groups, device=self.device),
                )
                roles = ts.variate_type.clone()
                roles[t.tensor(np.tile([False] + [True] * (c - 1), n), device=self.device)] = (
                    VariateType.HISTORICAL
                )
                ts = dataclasses.replace(ts, variate_type=roles)
                o = self.model.predict(
                    ts, horizon, quantile_levels=list(levels), context_length=L
                )
                out = o.quantiles.detach().cpu().numpy().reshape(n, horizon, len(levels))
        assert self.seen and out.shape == (n, horizon, len(levels))
        return out, self.logger.count - before


def infer(predictor, x, batch_size=256):
    predictions = []
    for i in range(0, len(x), batch_size):
        b = x[i : i + batch_size]
        out, replaced = predictor.forecast(b, 6, (0.5,))
        assert not replaced and np.isfinite(out).all()
        predictions.append(out[:, :, 0])
    return np.concatenate(predictions)
