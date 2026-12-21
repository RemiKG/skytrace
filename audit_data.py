"""Validate every official row without looking at model predictions or scores."""
import hashlib
import json
import numpy as np

from archive_data import DATA, cycles
from build_panel import SPLITS
from network_layout import FEATURES,OFFSETS,STATIONS,geometry


def audit(split):
    p=DATA/f"{split}.npz"
    with np.load(p,allow_pickle=False) as npz:
        a={k:npz[k] for k in npz.files}
    sites=sorted(s for s,v in STATIONS.items() if (v["role"]=="test")==(split=="test"))
    expected=[(int(c.timestamp()),s) for y in SPLITS[split] for c in cycles(y) for s in sites]
    if list(zip(a["issue"],a["station"]))!=expected:
        raise ValueError("Scheduled keys, ordering or splits differ")
    if a["x"].shape!=(len(expected),5,4,len(FEATURES)):
        raise ValueError("Network array dimensions differ")
    for s in sites:
        mask=a["station"]==s
        nodes,xy=geometry(s)
        if not np.all(a["node"][mask]==np.array(nodes)) or not np.allclose(a["xy"][mask],xy):
            raise ValueError(f"Station geometry mismatch {s}")
    observed,received=a["clocks"][...,0],a["clocks"][...,1]
    cut=a["issue"][:,None,None]+3600*np.array(OFFSETS)
    present=observed!=-1
    if not np.array_equal(present,received!=-1) or np.any(observed[present]>received[present]):
        raise ValueError("Invalid or inconsistent report clocks")
    if np.any(received>cut) or np.any(present & (observed<cut-7200)):
        raise ValueError("Report arrived late or is too old")
    if not np.allclose(a["x"][...,-1],np.where(present,(cut-observed)/60,np.nan),equal_nan=True):
        raise ValueError("Reported age inconsistent with primary archive")
    if not np.allclose(a["persistence"],a["x"][:,0,-1,0],equal_nan=True):
        raise ValueError("Persistence not based on same input as model")
    has_guidance=np.isfinite(a["nbm"]).any(axis=1)
    if np.any(has_guidance & ((a["nbm_run"]>a["nbm_posted"]) | (a["nbm_posted"]>a["issue"]))):
        raise ValueError("NOAA broadcast not eligible")
    completed=np.isfinite(a["y"]) & np.isfinite(a["nbm"]) & np.isfinite(a["persistence"][:,None])
    latency=(received[present]-observed[present])/60
    return dict(rows=len(expected),sites=len(sites),matched_by_lead=completed.sum(0).tolist(),
                six_hour_matched_by_site={s:int(completed[a["station"]==s,-1].sum()) for s in sites},
                token_available_fraction=float(np.mean(present)),token_receipt_lag_min_p50_p95=np.percentile(latency,[50,95]).tolist(),
                npz_sha256=hashlib.sha256(p.read_bytes()).hexdigest())


if __name__=="__main__":
    out={s:audit(s) for s in SPLITS}
    (DATA/"panel_audit.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    for s,v in out.items():
        print(s,v["rows"],v["matched_by_lead"])
