"""Generate every scheduled six-hour archive replay from the scored predictions."""
import csv
import gzip
import json
import math
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
from network_layout import ROOT, STATIONS
from embed_discussions import prepared

NAMES=dict(KORD="Chicago O’Hare",KIAH="Houston Intercontinental",KSLC="Salt Lake City",KCLT="Charlotte Douglas",
           KSMF="Sacramento",KOMA="Omaha Eppley",KTPA="Tampa",KBTV="Burlington",KRNO="Reno–Tahoe",
           KMEI="Meridian",KICT="Wichita",KPIT="Pittsburgh")

def iso(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat().replace("+00:00","Z")

def number(v):
    try:
        f=float(v)
        return round(f,4) if math.isfinite(f) else None
    except (TypeError,ValueError):
        return None

def main():
    docs,proof,joins=prepared()
    cuts={(r["station"],int(r["issue"])):r["sha256"] for r in joins}
    with np.load(ROOT/"data"/"test.npz") as a:
        history={}
        for i,(s,t) in enumerate(zip(a["station"],a["issue"])):
            vals={int(stamp):round(float(v),2) for stamp,v in zip(a["clocks"][i,0,:,0],a["x"][i,0,:,0]) if stamp>0 and np.isfinite(v)}
            history[s,int(t)]=[dict(time=iso(k),temp_c=v) for k,v in sorted(vals.items())]
    body=[]
    with gzip.open(ROOT/"results"/"predictions.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            if int(r["horizon"])!=6:continue
            s,t=r["station"],int(r["issue"])
            valid=t+6*3600
            fields={"model_c":"obs_c","corrected_c":"corrected_c","noaa_c":"nbm_c","low_c":"obs_lo",
                    "high_c":"obs_hi","corrected_low_c":"corrected_lo","corrected_high_c":"corrected_hi",
                    "observed_c":"truth_c","bust_probability":"bust_probability"}
            row={key:number(r[k]) for key,k in fields.items()}
            row.update(station=s,issue=iso(t),valid=iso(valid),mode="replay",horizon_hours=6,bust_threshold_c=2,
                       observed_at=iso(valid) if row["observed_c"] is not None else None,history=history[s,t])
            doc=docs.get(cuts[s,t])
            witness=proof.get(doc["pid"]) if doc else None
            if doc and witness and witness["posted"]<=t:
                row["afd"]=dict(office=doc["office"],issued_at=iso(doc["epoch"]),posted_at=iso(witness["posted"]),
                                url="https://mesonet.agron.iastate.edu/p.php?pid="+doc["pid"],
                                excerpt=doc["parts"][0][:650])
            body.append(row)
    assert len(body)==len(NAMES)*192
    feed=dict(updated_at=iso(datetime.now(timezone.utc).timestamp()),repo_url="https://github.com/RemiKG/skytrace",
              airports=[dict(id=s,name=n,lat=STATIONS[s]["lat"],lon=STATIONS[s]["lon"]) for s,n in NAMES.items()],
              cases=body)
    out=ROOT/"docs"/"data"
    out.mkdir(parents=True,exist_ok=True)
    (out/"replay.json").write_text(json.dumps(feed,separators=(",",":"),allow_nan=False),encoding="utf8")
    print(len(body),"archived replays")
if __name__=="__main__":main()
