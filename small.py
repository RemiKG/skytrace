"""CPU-only distilled observation model. The sole dependency is NumPy."""

import numpy as np

from features import compact_features, prepare


class Student:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as raw:
            self.weights = decode_weights(raw)

    def predict(self, x, xy, issue, lat, lon, persistence):
        inputs = prepare(x, xy, issue, lat, lon, persistence)
        return predict_loaded(compact_features(*inputs), persistence, self.weights)


def predict_features(features, persistence, path):
    with np.load(path) as w:
        return predict_loaded(features, persistence, decode_weights(w))


def decode_weights(raw):
    result = {k: raw[k] for k in ("w1", "b1", "w2", "b2")}
    for index in ["1", "2"]:
        if "s" + index in raw:
            result["w" + index] = (
                result["w" + index].astype(np.float32) * raw["s" + index]
            )
    return result


def predict_loaded(features, persistence, weights):
    h = np.maximum(0, features @ weights["w1"] + weights["b1"])
    return h @ weights["w2"] + weights["b2"] + np.asarray(persistence).reshape(-1, 1)
