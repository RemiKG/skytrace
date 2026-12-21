"""Build split arrays with permanent row ordering and verifiable report clocks."""
import argparse
from collections import defaultdict
import csv
from datetime import timedelta
from functools import lru_cache
import time
import gzip
import hashlib
import json

import numpy as np

from archive_data import CACHE, DATA, cycles, cache_path, load, schedule
from network_layout import FEATURES, HORIZONS, OFFSETS, STATIONS, decode_metar, geometry

read_source = lru_cache(maxsize=48)(load)
read_metar = lru_cache(maxsize=8192)(decode_metar)

SPLITS={"train":[2022,2023],"dev":[2024],"test":[2025]}


def unique_values(rows):
    groups=defaultdict(set)
    for station,*values in rows:
        groups[station].add(tuple(values))
    return {s:next(iter(v)) for s,v in groups.items() if len(v)==1}


def cycle_rows(cycle,targets,rosters,manifest):
    def source(kind,stamp):
        path=cache_path(kind,stamp)
        doc=read_source(kind,stamp)
        key=f"{kind}/{path.name}"
        if key not in manifest:
            manifest[key]={k:v for k,v in doc.items() if k not in ["rows"]}
        return doc
    issue=int(cycle.timestamp())
    recs=defaultdict(set)
    for delta in range(-8,2):
        doc=source("metar",cycle+timedelta(hours=delta))
        for site,ob,rec,raw in doc["rows"]:
            if 0<ob<=rec<=issue and ob>=issue-8*3600:
                recs[site].add((ob,rec,raw))
    def row_features(site):
        x=np.full((4,len(FEATURES)),np.nan,dtype=np.float32)
        clocks=np.full((4,2),-1,dtype=np.int64)
        for j,hours in enumerate(OFFSETS):
            cutoff=issue+hours*3600
            eligible=[r for r in recs[site] if cutoff-7200<=r[0]<=r[1]<=cutoff]
            if eligible:
                ob,rec,raw=max(eligible)
                x[j]=[*read_metar(raw),(cutoff-ob)/60]
                clocks[j]=[ob,rec]
        return x,clocks
    grid={s:row_features(s) for s in {s for site in targets for s in rosters[site][0]}}
    obs=[unique_values([r[:2] for r in source("truth",cycle+timedelta(hours=h))["rows"]]) for h in HORIZONS]
    guide=source("nbm",cycle)
    nbm=unique_values(guide["rows"])
    if guide["rows"] and not guide["run"]<=guide["posted"]<=issue:
        raise ValueError("NBM publication clock outside decision")
    for s in targets:
        nodes,xy=rosters[s]
        x=np.stack([grid[node][0] for node in nodes])
        clocks=np.stack([grid[node][1] for node in nodes])
        yield dict(station=s,issue=np.int64(issue),x=x,xy=xy,lat=np.float32(STATIONS[s]["lat"]),lon=np.float32(STATIONS[s]["lon"]),
             y=np.array([a.get(s,[np.nan])[0] for a in obs],np.float32),nbm=np.array(nbm.get(s,[np.nan]*3),dtype=np.float32),
             persistence=x[0,-1,0],node=np.array(nodes),clocks=clocks,
             nbm_posted=np.int64(guide.get("posted",-1)),nbm_run=np.int64(guide.get("run",-1)))


def pack(split, wait=False, initial_year=False):
    sites=sorted(k for k,v in STATIONS.items() if (v["role"]=="test")== (split=="test"))
    times=[c for y in SPLITS[split] for c in cycles(y)]
    columns=defaultdict(list)
    rosters={s:geometry(s) for s in sites}
    manifest={}
    for index,c in enumerate(times):
        if wait:
            needed = [cache_path("metar",c+timedelta(hours=i)) for i in range(-8,2)]
            needed += [cache_path("truth",c+timedelta(hours=h)) for h in HORIZONS]
            needed.append(cache_path("nbm",c))
            while not all(p.exists() for p in needed):
                time.sleep(3)
        for row in cycle_rows(c,sites,rosters,manifest):
            for k,v in row.items():
                columns[k].append(v)
        if (index+1)%48==0:
            print(split,index+1,len(times),flush=True)
        if initial_year and split=="train" and index+1==192:
            np.savez_compressed(DATA/"train2022.npz",**{k:np.asarray(v) for k,v in columns.items()})
    arrays={k:np.asarray(v) for k,v in columns.items()}
    cutoff=arrays["issue"][:,None,None]+3600*np.array(OFFSETS)
    assert (arrays["clocks"][...,1]<=cutoff).all()
    assert np.all(arrays["clocks"][...,0]<=arrays["clocks"][...,1])
    assert (arrays["nbm_posted"]<=arrays["issue"]).all()
    assert len(set(zip(arrays["station"],arrays["issue"])))==len(sites)*len(times)
    if split!="test":
        assert not set(arrays["node"].ravel()) & {k for k,v in STATIONS.items() if v["role"]=="test"}
    out=DATA/f"{split}.npz"
    tmp=out.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**arrays)
    tmp.replace(out)
    prov=DATA/f"{split}_sources.json.gz"
    prov.write_bytes(gzip.compress(json.dumps(manifest,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    coverage=dict(split=split,case_count=len(arrays["issue"]),feature_channels=FEATURES,horizons=HORIZONS,sites=sites,
            years=SPLITS[split],sources=len(manifest),source_sha256=hashlib.sha256(prov.read_bytes()).hexdigest(),
            data_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),thermometers=np.isfinite(arrays["y"]).sum(0).tolist(),
            guidance=np.isfinite(arrays["nbm"]).sum(0).tolist(),local_temp=int(np.isfinite(arrays["persistence"]).sum()))
    (DATA/f"{split}_coverage.json").write_text(json.dumps(coverage,indent=2)+"\n",encoding="utf-8")
    print(split,coverage["case_count"],coverage["thermometers"],coverage["guidance"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits",choices=list(SPLITS),nargs="+")
    p.add_argument("--wait",action="store_true",help="wait for in-progress archive collection")
    p.add_argument("--initial-year",action="store_true",help="also save first training year for development")
    args=p.parse_args()
    for split in args.splits:
        pack(split,args.wait,args.initial_year)
