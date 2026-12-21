"""Collect weather-only public NOAA archive extracts. Cache files are atomic and restartable."""
import argparse
import gzip
import hashlib
import io
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy.io import netcdf_file
from urllib3.util.retry import Retry

from network_layout import ROOT, STATIONS, HORIZONS

DATA=ROOT/"data"
CACHE=DATA/"archive"
BASE="https://madis-data.ncep.noaa.gov/madisPublic1/data/archive"
NBM="https://noaa-nbm-grib2-pds.s3.amazonaws.com"
UTC=timezone.utc
THREAD=threading.local()
DECODE=threading.Semaphore(4)
IDS=np.array([s.encode() for s in STATIONS])
SITE_RE=b"(" + b"|".join(IDS.tolist()) + b")"
CARD=re.compile(rb"(?m)^ "+SITE_RE+rb" +NBM[^\n]*? NBH GUIDANCE\s+(\d{1,2}/\d{1,2}/\d{4})\s+(\d{4}) UTC[^\n]*\n( UTC [^\n]*)\n( TMP [^\n]*)")


def session():
    if not hasattr(THREAD,"http"):
        THREAD.http=requests.Session()
        THREAD.http.mount("https://",HTTPAdapter(max_retries=Retry(total=4,backoff_factor=.4,status_forcelist=[429,500,502,503,504])))
    return THREAD.http


def cycles(year):
    return [datetime(year,m,d,h,tzinfo=UTC) for m in range(1,13) for d in (1,8,15,22) for h in (0,6,12,18)]


def object_url(kind,time):
    if kind=="nbm":
        return f"{NBM}/blend.{time:%Y%m%d}/{time:%H}/text/blend_nbhtx.t{time:%H}z"
    product="point/metar/netcdf" if kind=="metar" else "LDAD/hfmetar/netCDF"
    return f"{BASE}/{time:%Y/%m/%d}/{product}/{time:%Y%m%d_%H}00.gz"


def cache_path(kind,time):
    return CACHE/kind/f"{time:%Y%m%d%H}.json.gz"


def load(kind,time):
    return json.loads(gzip.decompress(cache_path(kind,time).read_bytes()))


def strings(v):
    a=np.ascontiguousarray(v[:])
    return a.view(f"S{a.shape[1]}").ravel()


def decode(kind,blob,time):
    with DECODE, netcdf_file(io.BytesIO(gzip.decompress(blob)),mmap=False) as nc:
        v=nc.variables
        if kind=="metar":
            ids=strings(v["stationName"]); types=strings(v["reportType"])
            mask=np.isin(ids,IDS) & np.isin(types,[b"METAR",b"SPECI"])
            raw=v["rawMETAR"].data
            obs=v["timeObs"].data
            rec=v["timeReceived"].data
            return [[ids[i].decode(),int(obs[i]),int(rec[i]),raw[i].tobytes().rstrip(b"\0 ").decode("ascii","replace")]
                    for i in np.flatnonzero(mask) if 0<obs[i]<=rec[i]<4e9]
        if v["temperature"].units.lower()!=b"kelvin":
            raise ValueError("Unexpected temperature unit")
        ids=strings(v["stationId"])
        mask=np.isin(ids,IDS) & (v["observationTime"].data==time.timestamp()) & np.isin(v["temperatureDD"].data,[b"V",b"C",b"S",b"G"])
        vals=v["temperature"].data
        return [[ids[i].decode(),round(float(vals[i])-273.15,2),v["temperatureDD"].data[i].decode()] for i in np.flatnonzero(mask) if 208<=vals[i]<=333]


def nbm_rows(blob,run,issue):
    rows=[]
    for match in CARD.finditer(blob):
        site,day,hour,clock,temps=match.groups()
        if datetime.strptime((day+hour).decode(),"%m/%d/%Y%H%M").replace(tzinfo=UTC)!=run:
            raise ValueError("NBM run header mismatch")
        cols=list(re.finditer(rb"\d+",clock))
        values=[]
        for h in HORIZONS:
            valid=issue+timedelta(hours=h)
            idx=int((valid-run).total_seconds()/3600)-1
            temp=None
            if idx<len(cols):
                col=cols[idx]
                if int(col.group())!=valid.hour:
                    raise ValueError("NBM valid time header mismatch")
                val=temps[col.end()-3:col.end()].strip()
                if re.fullmatch(rb"-?\d+",val) and -115<=int(val)<=145:
                    temp=(int(val)-32)*5/9
            values.append(temp)
        rows.append([site.decode(),*values])
    return rows


def get(kind,cycle):
    path=cache_path(kind,cycle)
    if path.exists():
        return
    result={}
    for lag in ([1,2,3,4] if kind=="nbm" else [0]):
        run=cycle-timedelta(hours=lag)
        url=object_url(kind,run)
        if kind=="nbm":
            meta=session().head(url,timeout=(15,60))
            if meta.status_code==404:
                result=dict(url=url,status=404,rows=[])
                continue
            meta.raise_for_status()
            if parsedate_to_datetime(meta.headers["Last-Modified"])>cycle:
                result=dict(url=url,status="posted_late",rows=[])
                continue
        response=session().get(url,timeout=(15,100))
        result=dict(url=url,status=response.status_code,rows=[])
        if response.status_code==404:
            continue
        response.raise_for_status()
        payload=response.content
        result.update(sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload),last_modified=response.headers.get("Last-Modified"),etag=response.headers.get("ETag"))
        if kind=="nbm":
            posted=parsedate_to_datetime(response.headers["Last-Modified"])
            if posted>cycle or posted<run:
                raise ValueError(f"Invalid publication timestamp {url}")
            result.update(run=int(run.timestamp()),posted=int(posted.timestamp()),rows=nbm_rows(payload,run,cycle))
        else:
            try:
                result["rows"]=decode(kind,payload,run)
            except (OSError,EOFError,ValueError) as exc:
                if not isinstance(exc,(EOFError,gzip.BadGzipFile)) and "buffer" not in str(exc):
                    raise
                result.update(status="corrupt",reason=str(exc))
        break
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(result,separators=(",",":")).encode(),compresslevel=1,mtime=0))
    tmp.replace(path)


def schedule(kind,year):
    if kind=="metar":
        return sorted({c+timedelta(hours=i) for c in cycles(year) for i in range(-8,2)})
    if kind=="truth":
        return sorted({c+timedelta(hours=h) for c in cycles(year) for h in HORIZONS})
    return cycles(year)


def run(kind,years,workers):
    (CACHE/kind).mkdir(parents=True,exist_ok=True)
    work=sorted({c for y in years for c in schedule(kind,y)})
    errors=[]
    with ThreadPoolExecutor(workers) as executor:
        pending={executor.submit(get,kind,c):c for c in work}
        for n,f in enumerate(as_completed(pending),1):
            try:
                f.result()
            except Exception as exc:
                errors.append((pending[f].isoformat(),repr(exc)))
                if len(errors)<10: print(errors[-1],flush=True)
            if n%100==0: print(kind,n,len(work),"failures",len(errors),flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} transport/decode errors, first {errors[:3]}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=["metar","truth","nbm"])
    parser.add_argument("--years",type=int,nargs="+",default=[2022,2023,2024,2025])
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    run(args.kind,args.years,args.workers)
