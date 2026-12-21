"""Retain only exact AT record CIDs that were independently indexed before issue."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import json
import hashlib
from discussions import ROOT,http


def fetch(group):
    cache=ROOT/".cache"/"index"/(hashlib.sha256("|".join(r["uri"] for r in group).encode()).hexdigest()+".json")
    if cache.exists():
        return json.loads(cache.read_text())
    r=http().get("https://public.api.bsky.app/xrpc/app.bsky.feed.getPosts",
                 params=[("uris",p["uri"]) for p in group],timeout=40)
    r.raise_for_status()
    keys={p["uri"]:p for p in group}
    result=[]
    for post in r.json()["posts"]:
        original=keys[post["uri"]]
        if post["cid"]==original["cid"]:
            indexed=1+int(datetime.fromisoformat(post["indexedAt"].replace("Z","+00:00")).timestamp())
            result.append(dict(original,bot_posted=original["posted"],indexed=indexed,
                               posted=max(indexed,original["posted"])))
    cache.parent.mkdir(exist_ok=True,parents=True);cache.write_text(json.dumps(result))
    return result


def main():
    d=ROOT/"data"
    with gzip.open(d/"syndication.jsonl.gz","rt") as f:
        rows={r["uri"]:r for l in f if (r:=json.loads(l))}
    records=list(rows.values());groups=[records[i:i+24] for i in range(0,len(records),24)]
    result=[r for grp in ThreadPoolExecutor(5).map(fetch,groups) for r in grp]
    tmp=d/"verified_syndication.partial.gz"
    with gzip.open(tmp,"wt") as f:
        for p in result:f.write(json.dumps(p)+"\n")
    tmp.replace(d/"verified_syndication.jsonl.gz")
    print(len(result),"/",len(rows),"public record hashes and independent indexing clocks")

if __name__=="__main__":main()
