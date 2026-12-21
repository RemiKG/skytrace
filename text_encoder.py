"""Encode discussion passages with pinned all-MiniLM-L6-v2, 64 wordpieces per passage."""
import hashlib
import io
import os
import tarfile
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
URL="https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
CHECKSUM="913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
CACHE=Path(os.environ.get("SKYTRACE_TEXT_CACHE",ROOT/".cache"/"textmodel"))
MAX_TOKENS=64


def model_files():
    paths=[CACHE/"onnx"/n for n in ("model.onnx","tokenizer.json")]
    if not all(p.exists() for p in paths):
        import requests
        r=requests.get(URL,timeout=120)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest()!=CHECKSUM:
            raise ValueError("Unexpected encoder bundle digest")
        with tarfile.open(fileobj=io.BytesIO(r.content)) as archive:
            for p in paths:
                p.parent.mkdir(parents=True,exist_ok=True)
                tmp=p.with_suffix(".part")
                tmp.write_bytes(archive.extractfile("onnx/"+p.name).read())
                tmp.replace(p)
    return paths


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(model_files()[1]))
    tok.enable_truncation(max_length=MAX_TOKENS)
    tok.enable_padding()
    return tok


def tokens(passages):
    batch=tokenizer().encode_batch(list(passages))
    return {"input_ids":np.array([b.ids for b in batch],np.int64),
            "attention_mask":np.array([b.attention_mask for b in batch],np.int64),
            "token_type_ids":np.array([b.type_ids for b in batch],np.int64)}


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    return ort.InferenceSession(str(model_files()[0]),opt,providers=["CPUExecutionProvider"])


def encode(passages):
    if not len(passages):return np.empty((0,384),np.float32)
    inp=tokens(passages)
    seq=session().run(None,inp)[0]
    mask=inp["attention_mask"][...,None].astype(np.float32)
    pooled=(seq*mask).sum(1)/mask.sum(1).clip(1)
    return pooled/np.maximum(1e-10,np.linalg.norm(pooled,axis=1,keepdims=True))
