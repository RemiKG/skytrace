"""Shared NumPy-only as-of feature construction."""

import numpy as np

OFFSETS = (-6, -3, -1, 0)


def prepare(x, xy, issue, lat, lon, persistence):
    """Build model inputs using only the supplied as-of station reports."""
    x = np.asarray(x, dtype=np.float32)
    xy = np.asarray(xy, dtype=np.float32)
    n = len(x)
    if x.shape != (n, 5, 4, 8) or xy.shape != (n, 5, 2):
        raise ValueError("Expected x [batch, 5, 4, 8] and xy [batch, 5, 2]")
    p = np.asarray(persistence, np.float32).reshape(n)
    issue = np.asarray(issue, np.int64).reshape(n)
    lat, lon = [np.asarray(a, np.float32).reshape(n) for a in (lat, lon)]
    hour = 2 * np.pi * (issue % 86400 / 86400 + lon / 360)
    doy = (
        issue.astype("datetime64[s]").astype("datetime64[D]")
        - issue.astype("datetime64[s]").astype("datetime64[Y]")
    ).astype(int)
    year = 2 * np.pi * doy / 365.2425
    glob = np.stack(
        [
            np.sin(hour),
            np.cos(hour),
            np.sin(year),
            np.cos(year),
            lat / 60,
            lon / 150,
            np.nan_to_num(p, nan=10) / 20,
        ],
        axis=1,
    )
    center = np.array([0, 0, 0, 0, 1013, 10, 0.5, 45], np.float32)
    scale = np.array([8, 12, 8, 8, 12, 8, 0.5, 60], np.float32)
    v = x.copy()
    v[..., :2] -= p[:, None, None, None]
    v = np.clip((v - center) / scale, -10, 10)
    valid = np.isfinite(v)
    # Preserve missing sensors independently, including fully absent stations.
    tokens = np.concatenate([np.nan_to_num(v), valid.astype(np.float32)], axis=-1)
    pos = np.empty((n, 5, 4, 4), np.float32)
    pos[..., :2] = np.nan_to_num(xy[:, :, None, :] / 200).clip(-6, 6)
    pos[..., 2] = np.array(OFFSETS) / 6
    pos[..., 3] = 0
    pos[:, 0, :, 3] = 1
    return tokens.reshape(n, 20, 16), pos.reshape(n, 20, 4), glob.astype(np.float32)


def compact_features(tokens, pos, glob):
    """Small common feature vector for linear and distilled CPU models."""
    a = tokens.reshape(-1, 5, 4, 16)
    current = a[:, 0, -1, :]
    local = a[:, 0, :, 0]
    peers = a[:, 1:, :, 0]
    masks = a[:, 1:, :, 8]
    peermean = peers.sum(axis=1) / np.maximum(1, masks.sum(axis=1))
    dxy = pos.reshape(-1, 5, 4, 4)[:, 1:, -1, :2]
    wind = current[:, 2:4]
    direction = (dxy * wind[:, None]).sum(-1) / np.maximum(
        0.1, np.linalg.norm(dxy, axis=-1)
    )
    weights = np.exp(np.clip(-direction, -3, 3)) * masks[:, :, -1]
    adv = (weights * peers[:, :, -1]).sum(1) / np.maximum(0.01, weights.sum(1))
    return np.column_stack(
        [
            glob,
            current,
            local,
            a[:, 0, :, 8],
            peermean,
            peers[:, :, -1],
            masks[:, :, -1],
            adv,
        ]
    ).astype(np.float32)
