"""Build the downloadable benchmark from an explicit list of public derivatives."""
import hashlib
import json
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    paths=["data/"+f for f in ("afd_documents.jsonl.gz","afd_join.csv.gz","verified_syndication.jsonl.gz","syndication.jsonl.gz","panel_audit.json","thermometer_audit.json","nbm_audit.json","test_lamp.csv","lamp_sources.json")]
    for s in ("train","dev","test"):
        paths.extend([f"data/{s}.npz",f"data/{s}_sources.json.gz",f"data/{s}_coverage.json",
                      f"data/text/{s}.npz",f"data/text/{s}_audit.csv.gz"])
    paths+=["data/tables/"+s+".parquet" for s in ("reports","targets","forecasts")]
    files={str(p):hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
    out=ROOT/".cache"/"release"/"benchmark.zip"
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as archive:
        for path in paths:archive.write(ROOT/path,path)
        archive.writestr("data/checksums.json",json.dumps(files,indent=2))
    print(out.name,out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=="__main__":main()
