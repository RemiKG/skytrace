"""Recompute the published forecast metrics from individual rows, then render the paper figure."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SCORE_COLS={"corrected":"bust_probability","climatology":"climatology_bust_probability",
            "sensor_correction":"sensor_bust_probability","disagreement":"disagreement_bust_probability",
            "null_text":"null_text_bust_probability","shuffled_text":"shuffled_text_bust_probability"}
NAMES={"persistence":"Current temperature","ridge":"Linear model","obs":"Observation transformer",
       "nbm":"NOAA National Blend","lamp":"NOAA LAMP¹","sensor_correction":"NBM + sensors","corrected":"NBM + sensors + text"}


def checked_rows(folder,data):
    pred=pd.read_csv(folder/"predictions.csv.gz")
    pred=pred.set_index(["issue","station","horizon"]).sort_index()
    if not pred.index.is_unique:
        raise ValueError("Duplicate forecast key")
    with np.load(data/"test.npz",allow_pickle=False) as raw:
        keys=pd.MultiIndex.from_arrays([np.repeat(raw["issue"],3),np.repeat(raw["station"],3),
                            np.tile([1,3,6],len(raw["issue"]))],names=pred.index.names)
        if len(keys)!=6912 or set(keys)!=set(pred.index):
            raise ValueError("Forecast rows differ from frozen schedule")
        for name,field in [("y","truth_c"),("nbm","nbm_c")]:
            np.testing.assert_allclose(pred.loc[keys,field],raw[name].ravel(),atol=1e-5,rtol=0,equal_nan=True)
    pred=pred.reset_index()
    pred["event"]=(pred["nbm_c"].astype("float32")-pred["truth_c"].astype("float32")).abs()>=2
    matched=pred.dropna(subset=["nbm_c","obs_c","corrected_c","truth_c"]).copy()
    matched["week"]=(matched["issue"]+3*86400)//604800
    return pred,matched


def audit(folder,matched):
    metrics=pd.read_csv(folder/"metrics.csv")
    headline=metrics[(metrics["group"]=="all") & (metrics["value"]=="all")]
    risk=pd.read_csv(folder/"risk.csv")
    independent=[];risk_scores=[]
    for row in headline.itertuples():
        cases=matched.loc[matched.horizon==row.horizon,["truth_c",row.method+"_c"]].dropna()
        value=np.mean(np.abs(cases.iloc[:,1]-cases.iloc[:,0]))
        if len(cases)!=row.matched or not np.isclose(value,row.mae,atol=2e-6,rtol=1e-6):
            raise ValueError(f"MAE disagrees {row.method} h={row.horizon}")
        independent.append(dict(horizon=row.horizon,method=row.method,n=len(cases),mae=value))
    for row in risk.itertuples():
        cases=matched.loc[matched.horizon==row.horizon,["event",SCORE_COLS[row.reference]]].dropna()
        p=cases.iloc[:,1].to_numpy()
        if not np.all((p>=0)&(p<=1)):raise ValueError("Unbounded risk")
        bs=np.mean((p-cases["event"])**2)
        if len(cases)!=row.count or not np.isclose(bs,row.brier,atol=2e-6,rtol=1e-6):
            raise ValueError(f"Brier score disagrees {row.reference} h={row.horizon}")
        risk_scores.append(dict(horizon=row.horizon,source=row.reference,n=len(cases),brier=bs))
    return independent,risk_scores


def bins(frame,probability):
    """Quantile-bin grouping never splits equal forecast probabilities."""
    s=frame[probability]
    edges=np.unique(np.quantile(s,np.arange(6)/5))
    if len(edges)<2:
        return [(s.mean(),frame.event.mean())]
    group=np.searchsorted(edges[1:-1],s,side="right")
    return [(v[probability].mean(),v.event.mean()) for _,v in frame.groupby(group)]


def figure(matched,rows,risks,path):
    six=matched[matched.horizon==6]
    values={r["method"]:r["mae"] for r in rows if r["horizon"]==6}
    brier={r["source"]:r["brier"] for r in risks if r["horizon"]==6}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#a3aeb2","text.color":"#152d37","axes.labelcolor":"#203b45","xtick.color":"#37525c","ytick.color":"#263e47"})
    fig,(a,b)=plt.subplots(1,2,figsize=(11.6,5.75),dpi=155,gridspec_kw={"width_ratios":[1.16,1]})
    fig.subplots_adjust(left=.23,right=.97,top=.73,bottom=.22,wspace=.4)
    fig.text(.035,.93,"How far off was the six-hour forecast?",fontsize=22,weight="bold")
    fig.text(.035,.868,f"12 unseen US airports   •   2025   •   {len(six):,} matched forecasts",fontsize=12,color="#41616c")
    methods=[k for k in NAMES if k in values]
    for j,k in enumerate(methods):
        color={"obs":"#178278","sensor_correction":"#577198","corrected":"#147673","nbm":"#355777","lamp":"#355777"}.get(k,"#94a4ac")
        a.barh(j,values[k],height=.59,color=color)
        a.text(values[k]+.06,j,f"{values[k]:.3f}°",va="center",ha="left",fontsize=11,weight="bold" if values[k]==min(values[m] for m in methods) else "normal")
    a.set_yticks(range(len(methods)),[NAMES[k] for k in methods]);a.invert_yaxis()
    a.set_xlim(0,max(values[k] for k in methods)*1.17);a.set_xlabel("Mean absolute error (°C)")
    a.set_title("Temperature accuracy",loc="left",pad=14,weight="bold",fontsize=14)
    a.grid(axis="x",alpha=.17);a.set_axisbelow(True)
    sets=[("corrected","Sensors + text","#147673","o"),("sensor_correction","Sensors only","#577198","^"),
          ("disagreement","Model disagreement","#a75b38","s"),
          ("climatology","Historical miss rate","#3a5374","D")]
    points={}
    for source,_,_,_ in sets:
        points[source]=bins(six,SCORE_COLS[source])
    bound=max(.20,np.ceil(max(max(x,y) for pts in points.values() for x,y in pts)*10)/10)
    b.plot([0,bound],[0,bound],ls="--",lw=1,color="#9aa8ad",zorder=1)
    for key,label,color,marker in sets:
        x,y=zip(*points[key])
        b.plot(x,y,color=color,lw=1.8,marker=marker,ms=6,label=f"{label}  {brier[key]:.3f}")
    b.set_xlim(0,bound*1.02);b.set_ylim(0,bound*1.02)
    b.xaxis.set_major_formatter(PercentFormatter(1,decimals=0));b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    b.set_xlabel("Predicted chance");b.set_ylabel("Observed miss frequency")
    b.set_title("Chance NOAA misses by ≥2°C",loc="left",pad=14,weight="bold",fontsize=14)
    b.grid(alpha=.17);b.legend(loc="upper left",frameon=False,fontsize=8,title="Brier score  ·  lower is better",title_fontsize=8)
    fig.text(.035,.09,"Calibration points group similar predicted risks. The dashed line marks exact agreement.",fontsize=9,color="#526971")
    fig.text(.035,.045,"¹ LAMP uses its archived nominal issue time. National Blend availability uses original publication times.",fontsize=9,color="#526971")
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,facecolor="white");plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--data",type=Path,default=ROOT/"data")
    parser.add_argument("--output",type=Path,default=ROOT/"docs"/"assets"/"benchmark.png")
    args=parser.parse_args()
    pred,matched=checked_rows(args.results,args.data)
    rows,risks=audit(args.results,matched)
    out=dict(scheduled_forecast_rows=len(pred),matched_by_horizon=matched.groupby("horizon").size().to_dict(),mae=rows,brier=risks)
    (args.results/"independent_audit.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    figure(matched,rows,risks,args.output)
    print(args.output,len(rows),"MAEs",len(risks),"Brier scores")


if __name__=="__main__":
    main()
