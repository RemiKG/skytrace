"""Measure one complete warmed CPU HTTP request including tokenization and MiniLM."""
from pathlib import Path
import json
import time
import numpy as np
from fastapi.testclient import TestClient
from api import app

ROOT=Path(__file__).resolve().parent

def main():
    query=(ROOT/"examples/ohare.json").read_text()
    client=TestClient(app)
    times=[]
    for step in range(51):
        start=time.perf_counter_ns()
        response=client.post("/v1/forecast",content=query,headers={"content-type":"application/json"})
        elapsed=(time.perf_counter_ns()-start)/1e6
        response.raise_for_status()
        if step:times.append(elapsed)
    info=dict(request="examples/ohare.json",calls=len(times),first_request_excluded=True,
              scope="in-process HTTP client, tokenizer, two CPU ONNX passages, observation and residual models, serialization",
              median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),response=response.json())
    (ROOT/"results/http_profile.json").write_text(json.dumps(info,indent=2))
    print(info["median_ms"],info["p95_ms"])
if __name__=="__main__":main()
