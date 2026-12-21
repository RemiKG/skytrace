"""Independently verify forecast values and clocks from the original bulletin text."""
import hashlib
import json
from collections import Counter
from datetime import datetime,timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

from archive_data import DATA,HORIZONS,UTC,cycles,load,nbm_rows,object_url,session


def original_fields(card,run,issue):
    header,clock,temperature=card.splitlines()[:3]
    tokens=header.split()
    if tokens[-1]!="UTC" or datetime.strptime(tokens[-3]+tokens[-2],"%m/%d/%Y%H%M").replace(tzinfo=UTC)!=run:
        raise ValueError("Original dates differ")
    hours=list(map(int,clock.split()[1:]))
    if not all((run.hour+k+1)%24==hour for k,hour in enumerate(hours)):
        raise ValueError("Irregular UTC column labels")
    # NBH temperatures have three-character cells starting at byte five.
    # The identifier and lead are located by walking the clock, not by column searching.
    valid={run+timedelta(hours=i+1):temperature[5+i*3:8+i*3].strip() for i in range(len(hours))}
    out=[]
    for lead in HORIZONS:
        field=valid.get(issue+timedelta(hours=lead),"")
        value=int(field) if field else 999
        out.append((value-32)/1.8 if -115<=value<=145 else None)
    return tokens[0],out


def same(values,other):
    return all((a is None and b is None) or (a is not None and b is not None and abs(a-b)<1e-7) for a,b in zip(values,other))


def newer_formats():
    samples=[]
    for run,offset in [(datetime(2026,6,1,23,tzinfo=UTC),11691317),(datetime(2026,11,15,23,tzinfo=UTC),11608268)]:
        url=object_url("nbm",run)
        r=session().get(url,headers={"Range":f"bytes={offset}-{offset+300}"},timeout=35)
        if r.status_code!=206 or not r.content.startswith(b" KBUF "):
            raise ValueError("Sample card changed")
        issue=run+timedelta(hours=1)
        posted=parsedate_to_datetime(r.headers["Last-Modified"])
        if not run<=posted<=issue:
            raise ValueError("Sample was published after issue")
        card=r.content.decode("ascii").splitlines()[:3]
        site,vals=original_fields("\n".join(card),run,issue)
        parsed=nbm_rows(r.content,run,issue)
        if len(parsed)!=1 or parsed[0][0]!=site or not same(vals,parsed[0][1:]):
            raise ValueError("Current-format check failed")
        samples.append(dict(url=url,offset=offset,etag=r.headers["ETag"],sha256=hashlib.sha256(r.content).hexdigest(),
                 site=site,run=run.isoformat(),posted=posted.isoformat(),valid_leads_hours=HORIZONS,temperatures_c=vals,header=card[0].strip()))
    return samples


def main():
    versions=Counter();n=0
    for year in range(2022,2026):
        for issue in cycles(year):
            d=load("nbm",issue)
            if not d["rows"]:continue
            run=datetime.fromtimestamp(d["run"],UTC)
            if not run.timestamp()<=d["posted"]<=issue.timestamp():raise ValueError("Guidance clock mismatch")
            if "cards" not in d:raise ValueError("Run range collector to enable original-card audit")
            expected={s:values for s,*values in d["rows"]}
            for site,offset,card in d["cards"]:
                key,values=original_fields(card,run,issue)
                if key!=site or not same(values,expected[site]):
                    raise ValueError(f"Forecast value mismatch {year} {site} {issue}")
                label=card.split("NBM",1)[1].split("NBH",1)[0].strip() or "unversioned header"
                versions[label]+=1;n+=3
    report=dict(verified_temperatures=n,bulletins_by_header_version=versions,newer_format_spot_checks=newer_formats())
    (DATA/"nbm_audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(n,versions)


if __name__=="__main__":
    main()
