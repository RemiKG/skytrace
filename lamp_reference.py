"""Retrieve NOAA GFS LAMP as a second reference on all scheduled held-out cases.

Monthly files preserve the nominal issue clock but do not prove publication minute.
"""
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta
import gzip
import hashlib
import json
import re

from archive_data import DATA,STATIONS,HORIZONS,UTC,cycles,session

TARGETS=sorted(s for s,v in STATIONS.items() if v["role"]=="test")
SITE=b"("+b"|".join(x.encode() for x in TARGETS)+b")"
CARD=re.compile(rb"(?m)^ "+SITE+rb" +GFS LAMP GUIDANCE\s+(\d{1,2}/\d{1,2}/\d{4})\s+(\d{4}) UTC[^\n]*\n( UTC [^\n]*)\n( TMP [^\n]*)")


def fetch_month(key,parts):
    url=f"https://lamp.mdl.nws.noaa.gov/lamp/Data/archives/lmp_lavtxt.{key}z.gz"
    out=DATA/"archive"/"lamp"/(key+".json.gz")
    if out.exists():return json.loads(gzip.decompress(out.read_bytes()))
    header=session().head(url,timeout=(15,100))
    obj=dict(url=url,status=header.status_code,rows=[])
    if header.status_code!=404:
        header.raise_for_status()
        size=int(header.headers["Content-Length"])
        tag=header.headers["ETag"]
        block=384*1024
        def span(lo):
            hi=min(size-1,lo+block-1)
            r=session().get(url,headers={"Range":f"bytes={lo}-{hi}","If-Match":tag},timeout=(15,100))
            if r.status_code!=206 or r.headers.get("ETag")!=tag or r.headers.get("Content-Range")!=f"bytes {lo}-{hi}/{size}":
                raise ValueError(f"LAMP range identity changed at {url}")
            return r.content
        packed=b"".join(parts.map(span,range(0,size,block)))
        obj["sha256"]=hashlib.sha256(packed).hexdigest()
        raw=gzip.decompress(packed)
        for m in CARD.finditer(raw):
            s,day,hh,clk,tmp=m.groups()
            run=datetime.strptime((day+hh).decode(),"%m/%d/%Y%H%M").replace(tzinfo=UTC)
            if run.strftime("%Y%m.%H%M")!=key: raise ValueError("Unexpected LAMP run")
            issue=run+timedelta(minutes=30)
            if issue.year!=2025 or issue.day not in (1,8,15,22): continue
            cols=list(re.finditer(rb"\d+",clk))
            vals=[]
            for h in HORIZONS:
                col=cols[h]
                if int(col.group())!=(issue+timedelta(hours=h)).hour:
                    raise ValueError("Invalid LAMP forecast-hour column")
                v=tmp[col.end()-3:col.end()].strip()
                vals.append((int(v)-32)*5/9 if re.fullmatch(rb"-?\d+",v) and -115<=int(v)<=145 else None)
            obj["rows"].append([int(issue.timestamp()),s.decode(),*vals])
    tmp=out.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":")).encode(),mtime=0))
    tmp.replace(out)
    return obj


def main():
    (DATA/"archive"/"lamp").mkdir(parents=True,exist_ok=True)
    all_cycles=cycles(2025)
    keys=sorted({(c-timedelta(minutes=30)).strftime("%Y%m.%H%M") for c in all_cycles})
    estimates={}
    sources=[]
    with ThreadPoolExecutor(32) as parts, ThreadPoolExecutor(4) as pool:
        for n,archive in enumerate(pool.map(lambda key:fetch_month(key,parts),keys),1):
            sources.append({k:v for k,v in archive.items() if k!="rows"})
            for c,s,*values in archive["rows"]:
                if (c,s) in estimates and values!=estimates[(c,s)]:
                    raise ValueError("Conflicting LAMP card for same station and cycle")
                estimates[c,s]=values
            if n%5==0:print(n,len(keys),flush=True)
    with (DATA/"test_lamp.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["issue","station","lamp_1","lamp_3","lamp_6","nominal_run"])
        for c in all_cycles:
            unix=int(c.timestamp())
            for s in TARGETS:
                w.writerow([unix,s,*estimates.get((unix,s),[None]*3),unix-1800])
    (DATA/"lamp_sources.json").write_text(json.dumps(sources,indent=2)+"\n",encoding="utf-8")
    print("LAMP archive station-cycles",len(estimates),flush=True)


if __name__=="__main__":
    main()
