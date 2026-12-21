"""Benchmark tokenizing and encoding two real archived forecast-discussion passages."""

import gzip
import json
import platform
import time
from pathlib import Path

import numpy as np

from text_encoder import encode, model_files

ROOT = Path(__file__).resolve().parent


def main():
    corpus = ROOT / "data/afd_documents.jsonl.gz"
    if corpus.is_file():
        with gzip.open(corpus, "rt", encoding="utf8") as f:
            item = next(row for row in map(json.loads, f) if len(row["parts"]) >= 2)
    else:
        # The extractor's per-day archive also contains the original provenance.
        source = min((ROOT / ".cache/afd").glob("*.gz"))
        rows = json.loads(gzip.decompress(source.read_bytes()))
        item = next(row for row in rows if len(row["parts"]) >= 2)
    passages = item["parts"][:2]
    first = time.perf_counter()
    result = encode(passages)
    cold = (time.perf_counter() - first) * 1000
    if result.shape != (2, 384):
        raise ValueError("Unexpected text embedding shape")
    samples = []
    for _ in range(60):
        start = time.perf_counter_ns()
        encode(passages)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    model, tokenizer = model_files()
    report = {
        "sample_product": item["pid"],
        "sample_sha256": item["sha256"],
        "passages": 2,
        "cpu": platform.processor(),
        "onnx_threads": 2,
        "cache_load_first_call_ms": cold,
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.quantile(samples, 0.95)),
        "samples": len(samples),
        "onnx_bytes": model.stat().st_size,
        "tokenizer_bytes": tokenizer.stat().st_size,
        "scope": "from discussion strings to embeddings, warmed CPU; files already available; excludes weather model, downloads and network assembly",
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "text_compute.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
