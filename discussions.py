"""Build the NWS discussion corpus and join versions to fixed decision clocks."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
UTC = timezone.utc
CACHE = ROOT / ".cache" / "afd"
LOCAL = threading.local()
PRODUCT = re.compile(r"^AFD([A-Z]{3})_(\d{12})\.txt$")
HEADER = re.compile(r"^(FX\w{4}) ([A-Z]{4}) (\d{6})(?: ([A-Z]{3}))?\s*$", re.M)


def http():
    if not hasattr(LOCAL, "http"):
        s = requests.Session()
        s.headers["User-Agent"] = "Skytrace weather research (github.com/RemiKG/skytrace)"
        s.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=.5,
                status_forcelist=[429, 500, 502, 503, 504])))
        LOCAL.http = s
    return LOCAL.http


def sites():
    with (ROOT / "stations.csv").open() as f:
        return list(csv.DictReader(f))


def office_mapping():
    path = ROOT / "offices.csv"
    if path.exists():
        return {r["station"]: r["office"] for r in csv.DictReader(path.open())}
    def one(site):
        url = f"https://api.weather.gov/points/{float(site['lat']):.4f},{float(site['lon']):.4f}"
        r = http().get(url, timeout=25)
        r.raise_for_status()
        return site["station"], r.json()["properties"]["cwa"], url
    rows = list(ThreadPoolExecutor(5).map(one, sites()))
    with path.open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["station","office","nws_point_url"])
        w.writerows(rows)
    return {s:o for s,o,_ in rows}


def passages(raw):
    # Choose weather reasoning and aviation independently. Exclude bulletin headers.
    entries = re.split(r"\n\s*\.(?=[A-Z][A-Z /-]{2,40}(?:\.{2}|\s*[/(:]))", raw)
    def body(s):
        s = re.sub(r"^.{0,85}?\.{2,}", "", s, count=1)
        s = re.sub(r"(?im)^\s*(?:issued at|as of|updated at).{0,100}$", "", s)
        return " ".join(s.split("&&")[0].split())[:900]
    chunks = []
    for pattern in (r"^(KEY MESSAGES|SYNOPSIS|SHORT TERM|NEAR TERM|DISCUSSION|UPDATE)",r"^AVIATION"):
        for section in entries[1:]:
            if re.match(pattern, section, re.I):
                text = body(section)
                if len(text)>45:
                    chunks.append(text)
                    break
    if not chunks:
        s = re.split(r"\d{4}\s*\n",raw,maxsplit=1)
        chunks = [body(s[-1])[:900]]
    return chunks


def read_day(day):
    for attempt in range(8):
        try:
            return _read_day(day)
        except (requests.RequestException,zipfile.BadZipFile) as exc:
            if attempt==7:raise
            time.sleep(min(15,2**attempt))


def _read_day(day):
    cache = CACHE / f"{day:%Y%m%d}.gz"
    if cache.exists():
        return json.loads(gzip.decompress(cache.read_bytes()))
    url = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
    r = http().get(url, params=dict(pil="AFD",sdate=f"{day:%Y-%m-%d}T00:00Z",
            edate=f"{day+timedelta(days=1):%Y-%m-%d}T00:00Z",fmt="zip",limit=3000),timeout=90)
    r.raise_for_status()
    rows = []
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        if len(z.infolist())>=3000:
            raise ValueError("Daily archive reached cap")
        for member in z.infolist():
            m = PRODUCT.fullmatch(member.filename)
            if not m:
                continue
            raw = z.read(member)
            body = raw.decode("ascii","replace").replace("\r","")
            h = HEADER.search(body)
            t = datetime.strptime(m[2],"%Y%m%d%H%M").replace(tzinfo=UTC)
            if not h or h[3]!=t.strftime("%d%H%M") or t.date()!=day.date():
                continue
            pid = f"{m[2]}-{h[2]}-{h[1]}-AFD{m[1]}" + ("-"+h[4] if h[4] else "")
            rows.append(dict(office=m[1],epoch=int(t.timestamp()),pid=pid,
                           sha256=hashlib.sha256(raw).hexdigest(),parts=passages(body)))
    cache.parent.mkdir(parents=True,exist_ok=True)
    tmp=cache.with_suffix(".part")
    tmp.write_bytes(gzip.compress(json.dumps(rows).encode(),compresslevel=2))
    tmp.replace(cache)
    return rows


def lookup(rows, office, cutoff):
    # IEM exposes WMO issuance, not a historical receiver timestamp. Allow 30 min.
    eligible = [r for r in rows if r["office"]==office and cutoff-86400 <= r["epoch"] <= cutoff-1800]
    if not eligible:
        return None
    last = max(r["epoch"] for r in eligible)
    options={r["sha256"]:r for r in eligible if r["epoch"]==last}
    return next(iter(options.values())) if len(options)==1 else None


def main():
    mapping=office_mapping()
    roster=sites()
    days=[datetime(year,m,d,tzinfo=UTC) for year in range(2022,2026) for m in range(1,13) for d in (1,8,15,22)]
    docs={}
    joins=[]
    def task(day):
        rows=read_day(day-timedelta(days=1))+read_day(day)
        local=[]
        for h in (0,6,12,18):
            issue=int(day.replace(hour=h).timestamp())
            for s in roster:
                if (s["role"]=="test")!=(day.year==2025):
                    continue
                r=lookup(rows,mapping[s["station"]],issue)
                local.append((s["station"],issue,r))
        return local
    for i,group in enumerate(ThreadPoolExecutor(12).map(task,days),1):
        for station,issue,row in group:
            key=row["sha256"] if row else ""
            if row:
                docs[key]=row
            joins.append((station,issue,key))
        if i%16==0:print("AFD scheduled days",i,flush=True)
    d=ROOT/"data"
    d.mkdir(exist_ok=True)
    with gzip.open(d/"afd_documents.jsonl.gz","wt",encoding="utf-8") as f:
        for row in docs.values():
            f.write(json.dumps(row)+"\n")
    with gzip.open(d/"afd_join.csv.gz","wt",newline="") as f:
        w=csv.writer(f);w.writerow(["station","issue","sha256"]);w.writerows(joins)
    print("joined",len(joins),"unique discussions",len(docs),flush=True)

if __name__=="__main__":
    main()
