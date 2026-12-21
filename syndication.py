"""Verify held-out discussion IDs against the issuing office's public syndication feed."""
import json
import gzip
from datetime import datetime,timedelta,timezone
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse,parse_qs
from discussions import ROOT,sites,office_mapping,http,UTC

ALPHA="234567abcdefghijklmnopqrstuvwxyz"

def tid(t):
    value=int(t.timestamp()*1_000_000)<<10
    return "".join(ALPHA[(value>>5*i)&31] for i in range(12,-1,-1))

def identity(office):
    handle=office.lower()+".weather.im"
    r=http().get("https://bsky.social/xrpc/com.atproto.identity.resolveHandle",params={"handle":handle},timeout=30)
    r.raise_for_status()
    did=r.json()["did"]
    r=http().get("https://plc.directory/"+did,timeout=30)
    r.raise_for_status()
    host=next(s["serviceEndpoint"] for s in r.json()["service"] if s["type"]=="AtprotoPersonalDataServer")
    return did,host

def evidence(args):
    office,start,did,host=args
    cache=ROOT/".cache"/"syndication"/f"{office}-{start:%Y%m%d}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cursor=tid(start+timedelta(days=1))
    minimum=start-timedelta(days=1)
    result=[]
    while cursor:
        r=http().get(host+"/xrpc/com.atproto.repo.listRecords",params={"repo":did,"collection":"app.bsky.feed.post","limit":100,"cursor":cursor},timeout=30)
        r.raise_for_status()
        records=r.json()["records"]
        if not records:break
        for post in records:
            rec=post["value"];t=datetime.fromisoformat(rec["createdAt"].replace("Z","+00:00"))
            if t<minimum:continue
            if "Area Forecast Discussion" not in rec.get("text",""):continue
            for facet in rec.get("facets",[]):
                for entry in facet.get("features",[]):
                    u=urlparse(entry.get("uri",""))
                    pid=parse_qs(u.query).get("pid",[""])[0]
                    if u.hostname in ("mesonet.agron.iastate.edu","www.mesonet.agron.iastate.edu","iem.weather.im") and ("-AFD"+office) in pid:
                        result.append(dict(pid=pid,posted=int(t.timestamp())+1,uri=post["uri"],cid=post["cid"]))
        if datetime.fromisoformat(records[-1]["value"]["createdAt"].replace("Z","+00:00"))<minimum:break
        cursor=r.json().get("cursor")
    cache.parent.mkdir(parents=True,exist_ok=True);cache.write_text(json.dumps(result))
    return result

def main():
    mapping=office_mapping()
    offices=sorted({mapping[s["station"]] for s in sites() if s["role"]=="test"})
    ids=dict(zip(offices,ThreadPoolExecutor(4).map(identity,offices)))
    tasks=[(o,datetime(2025,m,d,tzinfo=UTC),*ids[o]) for o in offices for m in range(1,13) for d in (1,8,15,22)]
    records=[row for group in ThreadPoolExecutor(8).map(evidence,tasks) for row in group]
    with gzip.open(ROOT/"data"/"syndication.jsonl.gz","wt",encoding="utf-8") as f:
        for r in records:f.write(json.dumps(r)+"\n")
    print(len(records),"public AFD announcements",flush=True)
if __name__=="__main__":main()
