"""Station-network attention model and inference API. Temperatures are Celsius."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HOURS = (1, 3, 6)
OFFSETS = (-6, -3, -1, 0)
DIM = 48
N_SENSOR = 8
TEXT_DIM = 384


from features import prepare


class Network(nn.Module):
    def __init__(self, text=False):
        super().__init__()
        self.with_text = text
        self.input = nn.Linear(16, DIM)
        self.position = nn.Sequential(nn.Linear(4, DIM), nn.GELU(), nn.Linear(DIM, DIM))
        self.query = nn.Linear(7, DIM)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    DIM,
                    4,
                    96,
                    dropout=0.08,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(DIM)
        self.reconstruct = nn.Linear(DIM, N_SENSOR)
        self.obs = nn.Linear(DIM, 9)
        if text:
            self.text_proj = nn.Linear(TEXT_DIM, DIM)
            self.text_attn = nn.MultiheadAttention(
                DIM, 4, dropout=0.08, batch_first=True
            )
            self.null = nn.Parameter(torch.zeros(1, 1, DIM))
        self.correction = nn.Sequential(
            nn.Linear(DIM + 6, DIM), nn.GELU(), nn.Linear(DIM, 12)
        )
        # Start operational correction close to the published forecast.
        nn.init.zeros_(self.correction[-1].bias)
        nn.init.normal_(self.correction[-1].weight, std=0.003)

    def encode(self, tokens, pos, glob):
        s = self.input(tokens) + self.position(pos)
        z = torch.cat([self.query(glob).unsqueeze(1), s], dim=1)
        for layer in self.layers:
            z = layer(z)
        return self.norm(z)

    def forward(self, tokens, pos, glob, guide, text=None):
        z = self.encode(tokens, pos, glob)[:, 0]
        obs = self.obs(z).reshape(-1, 3, 3)
        if self.with_text:
            if text is None:
                text = z.new_full((len(z), 1, TEXT_DIM), float("nan"))
            mask = ~torch.isfinite(text).all(-1)
            txt = self.text_proj(torch.nan_to_num(text))
            txt = torch.cat([self.null.expand(len(z), -1, -1), txt], 1)
            mask = F.pad(mask, (1, 0), value=False)
            fused = self.text_attn(
                z[:, None], txt, txt, key_padding_mask=mask, need_weights=False
            )[0]
            z = z + fused[:, 0]
        valid = torch.isfinite(guide).to(z.dtype)
        g = torch.nan_to_num(guide)
        corr = self.correction(torch.cat([z, g / 8, valid], dim=-1)).reshape(-1, 3, 4)
        return obs, corr


def unpack(raw):
    center = raw[:, :, 0]
    lower = center - F.softplus(raw[:, :, 1]) - 0.02
    upper = center + F.softplus(raw[:, :, 2]) + 0.02
    return torch.stack([lower, center, upper], -1)


def save_net(model, path):
    np.savez_compressed(
        path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    )


def load_net(path, text=False):
    model = Network(text=text)
    with np.load(path) as raw:
        model.load_state_dict({k: torch.from_numpy(raw[k]) for k in raw.files})
    return model.eval()


class Forecaster:
    """Frozen observation forecast, published-guidance correction and bust risk."""

    def __init__(self, directory):
        d = Path(directory)
        self.obs = load_net(d / "weather.npz")
        self.with_text = (d / "fusion.npz").is_file()
        self.residual = (
            load_net(d / "fusion.npz", True)
            if self.with_text
            else load_net(d / "residual.npz")
        )
        self.cal = json.loads((d / "calibration.json").read_text())
        torch.set_num_threads(1)

    @torch.inference_mode()
    def predict(self, x, xy, issue, lat, lon, persistence, nbm=None, text=None):
        tok, pos, glob = [
            torch.from_numpy(a) for a in prepare(x, xy, issue, lat, lon, persistence)
        ]
        p = np.asarray(persistence, np.float32).reshape(-1, 1)
        guide = (
            np.full((len(p), 3), np.nan, np.float32)
            if nbm is None
            else np.asarray(nbm, np.float32)
        )
        if guide.shape != (len(p), 3):
            raise ValueError("NBM must have one column per horizon (1, 3, 6 hours)")
        g = torch.from_numpy(guide - p)
        obs, corr = self.obs(tok, pos, glob, g)
        _, corr = self.residual(
            tok,
            pos,
            glob,
            g,
            None if text is None else torch.as_tensor(text, dtype=torch.float32),
        )
        oq = unpack(obs).numpy() + p[:, :, None]
        cq = unpack(corr).numpy() + guide[:, :, None]
        cq += ((np.asarray(self.cal["amplitude"]) - 1) * (cq[:, :, 1] - guide))[
            :, :, None
        ]
        valid_p = np.isfinite(p)
        result = {}
        for label, a in [("obs", oq), ("corrected", cq)]:
            adj = np.asarray(self.cal[label]["radius"])
            result[label + "_c"] = np.where(valid_p, a[:, :, 1], np.nan)
            result[label + "_lo"] = np.where(valid_p, a[:, :, 0] - adj, np.nan)
            result[label + "_hi"] = np.where(valid_p, a[:, :, 2] + adj, np.nan)
        slope, bias = np.asarray(self.cal["bust_platt"]).T
        prob = 1 / (1 + np.exp(-np.clip(corr[:, :, 3].numpy() * slope + bias, -30, 30)))
        result["bust_probability"] = np.where(
            valid_p & np.isfinite(guide), prob, np.nan
        )
        return result
