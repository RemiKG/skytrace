"""Canonical station geometry, report decoding and clock selection for replay and live use."""
import csv
import math
import re
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STATIONS = {r["station"]: dict(lat=float(r["lat"]), lon=float(r["lon"]), role=r["role"])
            for r in csv.DictReader((ROOT / "stations.csv").open())}
FEATURES = ["temp_c","dewpoint_c","wind_east_ms","wind_north_ms","pressure_hpa","visibility_km","cloud_cover","age_min"]
OFFSETS = [-6,-3,-1,0]
HORIZONS = [1,3,6]
CLOUD = {"FEW":2/8,"SCT":4/8,"BKN":7/8,"OVC":1,"VV":1}


def decode_metar(raw):
    """Return the seven physical features in model order, using only original bulletin text."""
    body = raw.split(" RMK ")[0]
    temp = dew = np.nan
    fine = re.search(r"\bT([01])(\d{3})([01])(\d{3})\b", raw)
    coarse = re.search(r"\b(M?\d{2})/(M?\d{2})\b", body)
    if fine:
        temp = int(fine[2]) / (10 if fine[1] == "0" else -10)
        dew = int(fine[4]) / (10 if fine[3] == "0" else -10)
    elif coarse:
        temp,dew = (float(x.replace("M","-")) for x in coarse.groups())
    east = north = np.nan
    wind = re.search(r"\b(\d{3}|VRB)(\d{2,3})(?:G\d{2,3})?KT\b", body)
    if wind and wind[1] != "VRB":
        angle = math.radians(float(wind[1]))
        speed = float(wind[2])*1852/3600
        east,north = -speed*math.sin(angle), -speed*math.cos(angle)
    alt = re.search(r"\bA(\d{4})\b", body)
    pressure = int(alt[1])*0.3386389 if alt else np.nan
    vis = re.search(r"\s(?:(\d+) )?[MP]?(\d+/\d+|\d+)SM\b", body)
    visibility = (float(vis[1] or 0) + float(Fraction(vis[2])))*1.609344 if vis else np.nan
    layers = re.findall(r"\b(FEW|SCT|BKN|OVC|VV)(?:\d{3}|///)", body)
    cover = max((CLOUD[k] for k in layers),default=0 if re.search(r"\b(CLR|SKC|NSC|NCD)\b",body) else np.nan)
    return [temp,dew,east,north,pressure,visibility,cover]


def geometry(site):
    """Target first, then four closest development sites. x/y are east/north displacements in km."""
    lat1,lon1 = map(math.radians,(STATIONS[site]["lat"],STATIONS[site]["lon"]))
    offsets = {}
    for other, row in STATIONS.items():
        if row["role"]=="test" or other==site:
            continue
        lat2,lon2=map(math.radians,(row["lat"],row["lon"]))
        a = math.sin((lat2-lat1)/2)**2+math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
        dist = 12742*math.asin(math.sqrt(a))
        angle = math.atan2(math.sin(lon2-lon1)*math.cos(lat2),math.cos(lat1)*math.sin(lat2)-math.sin(lat1)*math.cos(lat2)*math.cos(lon2-lon1))
        offsets[other]=(dist,dist*math.sin(angle),dist*math.cos(angle))
    nearest = sorted(offsets,key=lambda s:(offsets[s][0],s))[:4]
    return [site,*nearest],np.asarray([[0,0],*[offsets[s][1:] for s in nearest]],dtype="float32")


def tokenize(reports, site, issue):
    """reports maps station to iterable of (observed UNIX sec, received UNIX sec, raw METAR)."""
    nodes,xy=geometry(site)
    x=np.full((5,4,8),np.nan,dtype="float32")
    for i,node in enumerate(nodes):
        for j,lag in enumerate(OFFSETS):
            cutoff=issue+3600*lag
            eligible=[r for r in reports.get(node,[]) if cutoff-7200<=r[0]<=r[1]<=cutoff]
            if eligible:
                ob,rec,raw=max(eligible,key=lambda r:(r[0],r[1],r[2]))
                x[i,j]=[*decode_metar(raw),(cutoff-ob)/60]
    return x,xy
