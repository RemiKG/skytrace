"""HTTP inference and read-only access to published forecast cases."""
import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from network_layout import STATIONS, tokenize
from sky_model import Forecaster
from discussions import passages
from text_encoder import encode

ROOT=Path(__file__).resolve().parent
app=FastAPI(title="Skytrace airport forecasts",version="1.0.0")

class Report(BaseModel):
    station:str=Field(pattern=r"^K[A-Z0-9]{3}$")
    observed_at:datetime
    received_at:datetime
    raw:str=Field(min_length=10,max_length=1200)

class Guidance(BaseModel):
    run:datetime
    published_at:datetime
    temperature_c:list[float|None]=Field(min_length=3,max_length=3)

class Discussion(BaseModel):
    office:str=Field(pattern=r"^[A-Z]{3}$")
    issued_at:datetime
    received_at:datetime
    text:str=Field(min_length=20,max_length=25000)

class Query(BaseModel):
    station:str
    issue:datetime
    reports:list[Report]=Field(min_length=1,max_length=512)
    guidance:Guidance|None=None
    discussion:Discussion|None=None

def epoch(t):
    if t.utcoffset() is None:
        raise ValueError("Timestamps require an explicit timezone")
    return t.timestamp()

def inputs(q):
    import csv
    issue=epoch(q.issue)
    if q.station not in STATIONS:raise ValueError("Station is outside the released roster")
    reports={}
    for row in q.reports:
        ob,received=epoch(row.observed_at),epoch(row.received_at)
        if ob>received or received>issue:raise ValueError("Observation clock exceeds receipt or decision")
        fields=row.raw.split()
        if row.station not in fields[:3]:raise ValueError("Report station disagrees with header")
        reports.setdefault(row.station,[]).append((ob,received,row.raw))
    x,xy=tokenize(reports,q.station,issue)
    if not np.isfinite(x[0,-1,0]):raise ValueError("Missing eligible target thermometer in the last 120 minutes")
    nbm=None
    if q.guidance:
        g=q.guidance
        if not epoch(g.run)<=epoch(g.published_at)<=issue:raise ValueError("Invalid guidance clock")
        nbm=np.array([g.temperature_c],dtype=np.float32)
        if np.any(np.isinf(nbm)):raise ValueError("Nonfinite guidance")
    text=None
    if q.discussion:
        d=q.discussion
        if not epoch(d.issued_at)<=epoch(d.received_at)<=issue:raise ValueError("Invalid discussion clock")
        with (ROOT/"offices.csv").open() as f:
            offices={r["station"]:r["office"] for r in csv.DictReader(f)}
        if d.office!=offices[q.station]:raise ValueError("Discussion belongs to another office")
        text=encode(passages(d.text))[None]
    site=STATIONS[q.station]
    return x[None],xy[None],[issue],[site["lat"]],[site["lon"]],[x[0,-1,0]],nbm,text

@lru_cache(maxsize=1)
def model():
    return Forecaster(ROOT/"artifacts")

@app.get("/health")
def health():
    model()
    return {"status":"ready","horizons_hours":[1,3,6]}

@app.post("/v1/forecast")
def forecast(query:Query):
    """Guidance values must target issue +1, +3 and +6 hours, in that order."""
    try:
        a=inputs(query)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    pred=model().predict(*a)
    return {"station":query.station,"issue":query.issue.isoformat(),"horizons_hours":[1,3,6],
            **{k:[round(float(t),5) if np.isfinite(t) else None for t in v[0]] for k,v in pred.items()}}

@app.get("/v1/stations/{station}/latest")
def latest(station:str):
    path=ROOT/"docs"/"data"/"feed.json"
    if not path.exists():raise HTTPException(404,"No feed published")
    cases=[r for r in json.loads(path.read_text(encoding="utf-8"))["cases"] if r["station"]==station and r.get("mode")=="live"]
    if not cases:raise HTTPException(404,"No live lock for this station")
    return max(cases,key=lambda r:r["issue"])
