"""Profile the released NumPy student after one-time int8 weight decoding."""
from pathlib import Path
import json
import time
import numpy as np
from small import Student

ROOT=Path(__file__).resolve().parent

def main():
    path=ROOT/"artifacts/student-int8.npz"
    model=Student(path)
    with np.load(ROOT/"data/test.npz") as z:
        i=int(np.flatnonzero(np.isfinite(z["persistence"]))[0])
        args=[z[k][i:i+1] for k in ("x","xy","issue","lat","lon","persistence")]
    for _ in range(20):model.predict(*args)
    times=[]
    for _ in range(500):
        start=time.perf_counter_ns()
        model.predict(*args)
        times.append((time.perf_counter_ns()-start)/1e6)
    record={"weights_bytes":path.stat().st_size,"batch":1,"runs":len(times),
            "scope":"warmed quantized-storage student from assembled observation arrays, weights dequantized once",
            "median_ms":float(np.median(times)),"p95_ms":float(np.quantile(times,.95))}
    (ROOT/"results/student_profile.json").write_text(json.dumps(record,indent=2))
    print(record)

if __name__=="__main__":main()
