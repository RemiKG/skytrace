"""Resolve and verify original NBM cards with S3 byte ranges when whole files are slow."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from email.utils import parsedate_to_datetime
import gzip
import hashlib
import json
import threading

from archive_data import CACHE, CARD, STATIONS, cache_path, cycles, nbm_rows, object_url, session

CAL_LOCK=threading.Lock()
CAL_CACHE={}


def request_span(url,meta,lo,hi):
    h={"Range":f"bytes={lo}-{hi}","If-Match":meta["ETag"]}
    r=session().get(url,headers=h,timeout=(15,90))
    expected=f"bytes {lo}-{hi}/{meta['Content-Length']}"
    if r.status_code!=206 or r.headers.get("Content-Range")!=expected or r.headers["ETag"]!=meta["ETag"] or r.headers["Last-Modified"]!=meta["Last-Modified"]:
        raise ValueError(f"S3 range identity mismatch {url} {expected}")
    return r.content


def offsets(url,headers,pool):
    size=int(headers["Content-Length"])
    folder=CACHE/"nbm_layouts"
    folder.mkdir(exist_ok=True)
    p=folder/f"{size}.json"
    with CAL_LOCK:
        if size in CAL_CACHE:
            return CAL_CACHE[size]
        if p.exists():
            row=json.loads(p.read_bytes())
        else:
            block=192*1024
            pieces=list(pool.map(lambda lo:request_span(url,headers,lo,min(size-1,lo+block-1)),range(0,size,block)))
            raw=b"".join(pieces)
            found={m[1].decode():m.start() for m in CARD.finditer(raw)}
            row=dict(url=url,etag=headers["ETag"],bytes=size,sha256=hashlib.sha256(raw).hexdigest(),offsets=found)
            p.write_text(json.dumps(row),encoding="utf-8")
        CAL_CACHE[size]=row["offsets"]
        return row["offsets"]


def fetch(issue,pool,year):
    path=cache_path("nbm",issue)
    if path.exists():return
    targets={s for s,r in STATIONS.items() if (year==2025)==(r["role"]=="test")}
    published=False
    for lag in [1,2,3,4]:
        run=issue-timedelta(hours=lag)
        url=object_url("nbm",run)
        meta=session().head(url,timeout=30)
        if meta.status_code==404:continue
        meta.raise_for_status()
        posted=parsedate_to_datetime(meta.headers["Last-Modified"])
        if run<=posted<=issue:
            published=True
            break
    if published:
        layout=offsets(url,meta.headers,pool)
        size=int(meta.headers["Content-Length"])
        candidates=sorted(targets.intersection(layout),key=layout.get)
        def read(s):
            start=layout[s]
            for radius in (40,4000,20000,60000):
                lo,hi=max(0,start-radius),min(size-1,start+radius+480)
                data=request_span(url,meta.headers,lo,hi)
                hits=[m for m in CARD.finditer(data) if m[1].decode()==s]
                if hits:
                    card=hits[0].group(0)
                    rows=nbm_rows(card,run,issue)
                    return rows[0],[s,lo+hits[0].start(),card.decode("ascii")]
            raise ValueError(f"Station layout changed {url} {s}")
        result=list(pool.map(read,candidates))
        doc=dict(url=url,status=200,run=int(run.timestamp()),posted=int(posted.timestamp()),
                 last_modified=meta.headers["Last-Modified"],etag=meta.headers["ETag"],bytes_in_source=size,
                 rows=[r[0] for r in result],cards=[r[1] for r in result])
    else:
        doc=dict(url=url,status="no_prior_object",rows=[])
    tmp=path.with_suffix(".range.tmp")
    tmp.write_bytes(gzip.compress(json.dumps(doc,separators=(",",":")).encode(),compresslevel=3,mtime=0))
    tmp.replace(path)


def main(workers):
    (CACHE/"nbm").mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(4) as cp:
        pending=[cp.submit(fetch,c,pool,y) for y in range(2022,2026) for c in cycles(y)]
        errors=0
        for n,f in enumerate(as_completed(pending),1):
            try:
                f.result()
            except Exception as e:
                errors+=1
                if errors<=4:print(repr(e),flush=True)
            if n%20==0:print(n,len(pending),errors,flush=True)
        if errors:raise RuntimeError(f"{errors} retrieval failures")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=32)
    main(p.parse_args().workers)
