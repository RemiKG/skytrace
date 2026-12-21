"""Build aligned two-passage embeddings. Held-out discussions require independent syndication."""
import argparse
import csv
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
from text_encoder import ROOT, CACHE, tokens


def bert_model(device):
    import torch
    from transformers import BertConfig, BertModel
    opts=dict(hidden_size=384,intermediate_size=1536,num_attention_heads=12,num_hidden_layers=6)
    model=BertModel(BertConfig(**opts),add_pooling_layer=False)
    with np.load(CACHE/"minilm.npz") as z:
        model.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return model.to(device).eval()


def embedding(model,passages,device):
    import torch
    from torch.nn.functional import normalize
    inputs={k:torch.from_numpy(a).to(device) for k,a in tokens(passages).items()}
    with torch.inference_mode():
        seq=model(**inputs).last_hidden_state
        mask=inputs["attention_mask"][...,None]
        return normalize((seq*mask).sum(1)/mask.sum(1).clamp(min=1)).cpu().numpy()


def prepared():
    d=ROOT/"data"
    with gzip.open(d/"afd_documents.jsonl.gz","rt") as f:
        docs={r["sha256"]:r for line in f if (r:=json.loads(line))}
    with gzip.open(d/"verified_syndication.jsonl.gz","rt") as f:
        proof={}
        for line in f:
            r=json.loads(line)
            if r["pid"] not in proof or r["posted"]<proof[r["pid"]]["posted"]:proof[r["pid"]]=r
    with gzip.open(d/"afd_join.csv.gz","rt") as f:
        joins=list(csv.DictReader(f))
    return docs,proof,joins


def main():
    import torch
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=bert_model(device)
    docs,proof,joins=prepared()
    target=ROOT/"data"/"text"
    target.mkdir(parents=True,exist_ok=True)
    for split in ("train","dev","test"):
        keys=[];ids={};parts=[];report=[]
        for row in joins:
            s,t,sha=row["station"],int(row["issue"]),row["sha256"]
            yr=int(np.datetime64(t,"s").astype("datetime64[Y]").astype(int))+1970
            if split!=("test" if yr==2025 else "dev" if yr==2024 else "train"):continue
            doc=docs.get(sha)
            witness=proof.get(doc["pid"]) if doc else None
            if split=="test" and (not witness or witness["posted"]>t):doc=None
            indices=[]
            if doc:
                for p in doc["parts"][:2]:
                    if p not in ids:
                        ids[p]=len(parts);parts.append(p)
                    indices.append(ids[p])
            keys.append((s,t,(indices+[-1,-1])[:2]))
            report.append([s,t,sha if doc else "",(witness or {}).get("posted",""),(witness or {}).get("uri","")])
        print(split,len(keys),len(parts),"unique passages",flush=True)
        vectors=[]
        for i in range(0,len(parts),64):
            vectors.append(embedding(model,parts[i:i+64],device).astype(np.float16))
        out=target/(split+".npz");tmp=out.with_suffix(".partial.npz")
        np.savez_compressed(tmp,station=np.array([k[0] for k in keys]),issue=np.array([k[1] for k in keys],np.int64),index=np.array([k[2] for k in keys],np.int32),emb=np.concatenate(vectors))
        tmp.replace(out)
        with gzip.open(target/(split+"_audit.csv.gz"),"wt",newline="") as f:
            w=csv.writer(f);w.writerow(["station","issue","document_sha256","syndicated_epoch","public_record"]);w.writerows(report)
        print("built",out.name,flush=True)

if __name__=="__main__":main()

