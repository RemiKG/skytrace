"""Build a portable Parquet benchmark from the fixed decision-time joins."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from network_layout import ROOT


def main():
    histories=[]; targets=[]
    for split in ("train","dev","test"):
        with np.load(ROOT/"data"/(split+".npz")) as raw:
            stations,issue=raw["station"],raw["issue"]
            # Each (station, cutoff) reappears in multiple target networks. Deduplicate after concatenation.
            n=len(issue)
            node=np.broadcast_to(raw["node"][:,:,None],(n,5,4)).reshape(-1)
            cutoff=np.broadcast_to(issue[:,None,None]+np.array([-6,-3,-1,0])[None,None,:]*3600,(n,5,4)).reshape(-1)
            h=pd.DataFrame(raw["x"].reshape(-1,8),columns=["temperature_c","dewpoint_c","east_wind_ms","north_wind_ms","altimeter_hpa","visibility_km","cloud_fraction","age_min"])
            h["node"],h["cutoff"],h["split"]=node,cutoff,split
            h["observed"],h["received"]=raw["clocks"][...,0].ravel(),raw["clocks"][...,1].ravel()
            histories.append(h.drop_duplicates(["node","cutoff"]))
            t=pd.DataFrame({"split":split,"station":np.repeat(stations,3),"issue":np.repeat(issue,3),
                "lead_hours":np.tile([1,3,6],n),"observed_c":raw["y"].ravel(),
                "nbm_c":raw["nbm"].ravel(),"nbm_posted":np.repeat(raw["nbm_posted"],3),
                "last_c":np.repeat(raw["persistence"],3)})
            targets.append(t)
    folder=ROOT/"data"/"tables";folder.mkdir(exist_ok=True)
    pd.concat(histories,ignore_index=True).to_parquet(folder/"reports.parquet",compression="zstd",index=False)
    pd.concat(targets,ignore_index=True).to_parquet(folder/"targets.parquet",compression="zstd",index=False)
    preds=pd.read_csv(ROOT/"results"/"predictions.csv.gz")
    preds.to_parquet(folder/"forecasts.parquet",compression="zstd",index=False)

if __name__=="__main__":main()
