"""Endpoint adapters. Install the upstream projects in vendor before use."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent


def make_model(name, horizon, channels, config):
    # Each process loads a single model family to isolate its upstream imports.
    paths = {
        "iTransformer": ("iTransformer", "model.iTransformer"),
        "ModernTCN": ("ModernTCN/ModernTCN-Long-term-forecasting", "models.ModernTCN"),
        "DLinear": ("LTSF-Linear", "models.DLinear"),
    }
    path, module = paths[name]
    sys.path.insert(0, str(ROOT / "vendor" / path))
    # Vendor 'models' package must not be confused with this adapter module.
    if module.startswith("models."):
        import types

        pkg = types.ModuleType("models")
        pkg.__path__ = [str(ROOT / "vendor" / path / "models")]
        sys.modules["models"] = pkg
    d = config["d_model"]
    c = SimpleNamespace(
        seq_len=24,
        pred_len=horizon,
        enc_in=channels,
        individual=False,
        output_attention=False,
        use_norm=False,
        class_strategy="projection",
        embed="timeF",
        freq="h",
        dropout=0.1,
        factor=1,
        n_heads=4,
        d_model=d,
        d_ff=4 * d,
        e_layers=2,
        activation="gelu",
        task_name="long_term_forecast",
        features="MS",
        patch_len=4,
        stem_ratio=2,
        downsample_ratio=2,
        ffn_ratio=2,
        num_blocks=[2],
        large_size=[config["kernel"]],
        small_size=[3],
        dims=[d, d, d, d],
        dw_dims=[d, d, d, d],
        small_kernel_merged=False,
        head_dropout=0.1,
        use_multi_scale=False,
        revin=False,
        affine=False,
        subtract_last=False,
        kernel_size=25,
        patch_size=4,
        patch_stride=2,
        decomposition=False,
    )
    native = importlib.import_module(module).Model(c)
    return Endpoint(native, name, channels), c


class Endpoint(nn.Module):
    def __init__(self, native, name, channels):
        super().__init__()
        self.native = native
        self.name = name
        # DLinear forecasts each channel separately. A linear residual adds the other inputs.
        self.side = (
            nn.Linear(24 * (channels - 1), 1, bias=False)
            if name in ["DLinear"] and channels > 1
            else None
        )
        if self.side is not None:
            nn.init.zeros_(self.side.weight)

    def forward(self, x):
        if self.name == "iTransformer":
            y = self.native(x, None, None, None)
        else:
            y = self.native(x)
        endpoint = y[:, -1, -1]
        if self.side is not None:
            endpoint = endpoint + self.side(x[:, :, :-1].reshape(len(x), -1)).squeeze(-1)
        return endpoint


def layout(channels):
    return (
        ([9], [8])
        if channels == 10
        else (list(range(9, 29, 2)) + [29], list(range(10, 30, 2)) + [8])
    )


class InputMasks(nn.Module):
    def __init__(self, channels, stats):
        super().__init__()
        self.values, self.masks = layout(channels)
        self.channels = channels
        self.register_buffer("input_mean", torch.as_tensor(stats[0]))
        self.register_buffer("input_std", torch.as_tensor(stats[1]))

    def decoded(self, x):
        return x * self.input_std + self.input_mean

    def observed(self, x):
        return (self.decoded(x)[..., self.masks] > 0.5).to(x.dtype)


class GRUD(InputMasks):
    def __init__(self, channels, d, stats):
        super().__init__(channels, stats)
        v = len(self.values)
        self.hidden = d
        self.gamma_x_w = nn.Parameter(torch.ones(v))
        self.gamma_x_b = nn.Parameter(torch.zeros(v))
        self.gamma_h = nn.Linear(v, d)
        self.cell = nn.GRUCell(v * 2 + 8, d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(d, 1))

    def forward(self, x):
        mask = self.observed(x)
        value = x[..., self.values]
        b = len(x)
        h = x.new_zeros(b, self.hidden)
        last = x.new_zeros(b, len(self.values))
        delta = x.new_ones(b, len(self.values))
        for t in range(24):
            if t:
                delta = 1 + (1 - mask[:, t - 1]) * delta
            gx = torch.exp(-torch.relu(delta * self.gamma_x_w + self.gamma_x_b))
            h = h * torch.exp(-torch.relu(self.gamma_h(delta)))
            m = mask[:, t]
            filled = m * value[:, t] + (1 - m) * gx * last
            h = self.cell(torch.cat([filled, m, x[:, t, :8]], -1), h)
            last = m * value[:, t] + (1 - m) * last
        return self.head(h).squeeze(-1)


def bind_first_prediction_rng(model):
    cpu_state = torch.random.get_rng_state().clone()
    device = torch.cuda.current_device()
    cuda_state = torch.cuda.get_rng_state(device).clone()

    def predict(x):
        with torch.random.fork_rng(devices=[device]):
            torch.random.set_rng_state(cpu_state)
            torch.cuda.set_rng_state(cuda_state, device)
            return model.predict(x)

    return predict
