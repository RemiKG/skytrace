"""Re-download every external-test thermometer object and independently replay the joins."""
import gzip
import hashlib
import io
import json
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
from scipy.io import netcdf_file

from archive_data import DATA,session


def main():
    with np.load(DATA/"test.npz",allow_pickle=False) as d:
        y=d["y"];issue=d["issue"];stations=d["station"]
    manifest=json.loads(gzip.decompress((DATA/"test_sources.json.gz").read_bytes()))
    expected=defaultdict(dict)
    for row, (code,t) in enumerate(zip(stations,issue)):
        for j,h in enumerate((1,3,6)):
            expected[int(t+3600*h)][str(code)]=float(y[row,j])
    def independently_read(valid):
        stamp=datetime.fromtimestamp(valid,timezone.utc).strftime("%Y%m%d%H")
        meta=manifest[f"truth/{stamp}.json.gz"]
        resp=session().get(meta["url"],timeout=(15,60))
        if resp.status_code!=meta["status"]:raise ValueError("Archive availability changed")
        truth=defaultdict(set)
        if resp.status_code==200:
            if hashlib.sha256(resp.content).hexdigest()!=meta["sha256"]:raise ValueError("Source bytes changed")
            with netcdf_file(io.BytesIO(gzip.decompress(resp.content)),mmap=False) as nc:
                v=nc.variables
                for i in np.flatnonzero(v["observationTime"][:]==valid):
                    name=v["stationId"][i].tobytes().decode("ascii").strip("\x00 ")
                    if name not in expected[valid]:continue
                    temp=float(v["temperature"][i])-273.15
                    qc=v["temperatureDD"][i].decode("ascii")
                    if qc in {"V","C","S","G"} and -65.15<=temp<=59.85:
                        truth[name].add(round(temp,2))
        counts=Counter()
        for site,actual in expected[valid].items():
            candidates=truth[site]
            v=next(iter(candidates)) if len(candidates)==1 else np.nan
            if not np.isclose(v,actual,atol=2e-5,rtol=0,equal_nan=True):raise ValueError(f"{site} {valid} raw target mismatch")
            counts['usable' if np.isfinite(v) else 'missing']+=1
        return counts,resp.status_code
    total=Counter();files=Counter()
    with ThreadPoolExecutor(10) as p:
        for counts,status in p.map(independently_read,sorted(expected)):
            total.update(counts);files[status]+=1
    report=dict(checked_temperatures=sum(total.values()),verified=total['usable'],missing=total['missing'],files_by_http_status=files)
    (DATA/"thermometer_audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()
