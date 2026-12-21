"""Export one reproducible API request from scheduled archive inputs."""
import gzip
import json
from datetime import datetime,timedelta,timezone
from pathlib import Path
from network_layout import ROOT,geometry
from embed_discussions import prepared


def main():
    docs,witness,joins=prepared()
    a=ROOT/"data"/"archive"
    for row in joins:
        if row["station"]!="KORD":continue
        t=int(row["issue"]);date=datetime.fromtimestamp(t,timezone.utc)
        doc=docs.get(row["sha256"])
        if not doc:continue
        proof=witness.get(doc["pid"])
        if not proof or proof["posted"]>t:continue
        nodes=set(geometry("KORD")[0])
        records=set()
        for k in range(-8,1):
            f=a/"metar"/((date+timedelta(hours=k)).strftime("%Y%m%d%H")+".json.gz")
            if not f.exists():continue
            j=json.loads(gzip.decompress(f.read_bytes()))
            for station,o,r,raw in j["rows"]:
                if station in nodes and 0<o<=r<=t:
                    records.add((station,o,r,raw))
        p=a/"nbm"/(date.strftime("%Y%m%d%H")+".json.gz")
        if not p.exists():continue
        j=json.loads(gzip.decompress(p.read_bytes()))
        g=next((v[1:] for v in j["rows"] if v[0]=="KORD"),None)
        if not g or not any(s=="KORD" and o>=t-7200 for s,o,_,_ in records):continue
        def iso(t):return datetime.fromtimestamp(t,timezone.utc).isoformat()
        q=dict(station="KORD",issue=iso(t),reports=[dict(station=s,observed_at=iso(o),received_at=iso(r),raw=raw) for s,o,r,raw in sorted(records)],
               guidance=dict(run=iso(j["run"]),published_at=iso(j["posted"]),temperature_c=g),
               discussion=dict(office=doc["office"],issued_at=iso(doc["epoch"]),received_at=iso(proof["posted"]),
                               text="\n.DISCUSSION..."+doc["parts"][0]+"\n&&"+("\n.AVIATION..."+doc["parts"][1]+"\n&&" if len(doc["parts"])>1 else "")))
        folder=ROOT/"examples";folder.mkdir(exist_ok=True)
        (folder/"ohare.json").write_text(json.dumps(q,indent=2),encoding="utf8")
        (folder/"source.json").write_text(json.dumps(dict(pid=doc["pid"],excerpt_sha256_source=doc["sha256"],record=proof["uri"],nbm_url=j["url"],nbm_etag=j["etag"]),indent=2),encoding="utf8")
        print("Example",q["station"],q["issue"],len(records));return
    raise RuntimeError("No eligible example")
if __name__=="__main__":main()
