"""Capture six-hour public weather forecasts and verify prior prospective locks."""

import argparse
import gzip
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from archive_data import CARD, decode, nbm_rows, object_url
from discussions import office_mapping, passages
from network_layout import ROOT, STATIONS, decode_metar, geometry, tokenize

UTC = timezone.utc
TARGETS = sorted(station for station, s in STATIONS.items() if s["role"] == "test")
LEDGER = ROOT / "ledger"
DOCS = ROOT / "docs" / "data"
USER_AGENT = "Skytrace airport verification (github.com/RemiKG/skytrace)"
MAX_AFD_AGE = timedelta(hours=24)
MAX_RETRIES = timedelta(days=14)


def iso(instant):
    return (
        instant.astimezone(UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def parse(value):
    instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if instant.utcoffset() is None:
        raise ValueError("Weather clocks must include an offset")
    return instant.astimezone(UTC)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def request(url, **kwargs):
    with requests.Session() as client:
        client.headers["User-Agent"] = USER_AGENT
        retry = Retry(
            total=3, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504)
        )
        client.mount("https://", HTTPAdapter(max_retries=retry))
        response = client.get(url, timeout=(8, 55), **kwargs)
        response.raise_for_status()
        return response


def server_now():
    # Random S3 prefixes avoid intermediary HTTP caches. Returning a server date
    # also works if the local workstation clock is in the wrong time zone.
    r = request(
        "https://noaa-nbm-grib2-pds.s3.amazonaws.com/",
        params={"list-type": "2", "max-keys": 1, "prefix": "clock-" + uuid4().hex},
    )
    return parsedate_to_datetime(r.headers["Date"]).astimezone(UTC)


def stamp(instant):
    return instant.strftime("%Y%m%dT%H%MZ")


def choose_issue(now):
    hour = now.replace(minute=0, second=0, microsecond=0)
    issue = hour + timedelta(hours=1)
    # Leave time for encoding, inference and remote timestamping.
    return issue if issue - now >= timedelta(minutes=7) else issue + timedelta(hours=1)


def write_json(path, obj, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = (
        json.dumps(
            obj,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode()
    if path.suffix == ".gz":
        blob = gzip.compress(blob, mtime=0)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(blob)
        tmp = Path(f.name)
    try:
        if immutable:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def read_json(path):
    blob = path.read_bytes()
    return json.loads(gzip.decompress(blob) if path.suffix == ".gz" else blob)


def metars(stations, fetched_before):
    reports = defaultdict(list)
    metadata = []
    for start in range(0, len(stations), 6):
        batch = stations[start : start + 6]
        r = request(
            "https://aviationweather.gov/api/data/metar",
            params={"ids": ",".join(batch), "format": "json", "hours": 10},
        )
        rows = [] if r.status_code == 204 else r.json()
        if len(rows) >= 400:
            raise ValueError("AWC response reached record cap")
        metadata.append(
            {
                "url": r.url,
                "sha256": digest(r.content),
                "server_date": r.headers.get("Date"),
            }
        )
        for row in rows:
            if (
                not row.get("rawOb")
                or not row.get("receiptTime")
                or not row.get("obsTime")
            ):
                continue
            obs, receipt = row["obsTime"], parse(row["receiptTime"]).timestamp()
            if (
                row["icaoId"] in batch
                and 0 < obs <= receipt <= fetched_before.timestamp()
            ):
                reports[row["icaoId"]].append([obs, receipt, row["rawOb"]])
    return dict(reports), metadata


def latest_nbm(issue, cutoff):
    for lag in range(1, 5):
        run = issue - timedelta(hours=lag)
        if run >= cutoff:
            continue
        url = object_url("nbm", run)
        try:
            r = request(url)
        except requests.HTTPError as exc:
            if exc.response.status_code == 404:
                continue
            raise
        posted = parsedate_to_datetime(r.headers["Last-Modified"])
        if not run <= posted <= cutoff:
            continue
        rows = {s: values for s, *values in nbm_rows(r.content, run, issue)}
        cards = {
            m[1].decode(): m[0].decode("ascii")
            for m in CARD.finditer(r.content)
            if m[1].decode() in TARGETS
        }
        return rows, {
            "url": url,
            "run": iso(run),
            "posted": iso(posted),
            "sha256": digest(r.content),
            "etag": r.headers.get("ETag"),
            "cards": cards,
        }
    return {}, {"note": "No NBM found published before capture"}


def discussion(office, cutoff):
    index = request("https://api.weather.gov/products/types/AFD/locations/" + office)
    docs = []
    for row in index.json().get("@graph", []):
        issued = parse(row["issuanceTime"])
        if cutoff - MAX_AFD_AGE <= issued <= cutoff:
            docs.append((issued, row["id"]))
    if not docs:
        return None
    issued = max(t for t, _ in docs)
    ids = {ident for t, ident in docs if t == issued}
    if len(ids) != 1:
        return None
    response = request("https://api.weather.gov/products/" + ids.pop())
    row = response.json()
    if row["productCode"] != "AFD" or parse(row["issuanceTime"]) != issued:
        raise ValueError("NWS discussion identity mismatch")
    raw = row["productText"]
    return {
        "office": office,
        "issued_at": iso(issued),
        "id": row["id"],
        "url": response.url,
        "raw": raw,
        "parts": passages(raw.replace("\r", "")),
        "sha256": digest(response.content),
        "text_sha256": digest(raw.encode()),
        "server_date": response.headers.get("Date"),
    }


def clean_number(number):
    return round(float(number), 6) if np.isfinite(number) else None


def actions_output(key, value):
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf8") as out:
            out.write(f"{key}={value}\n")


def capture():
    from sky_model import Forecaster
    from text_encoder import encode

    d = ROOT / "artifacts"
    manifest_bytes = (d / "freeze.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    required = ("weather.npz", "fusion.npz", "calibration.json")
    frozen = {key: manifest["files"].get(key) for key in required}
    if not all(frozen.values()) or any(
        digest((d / key).read_bytes()) != value for key, value in frozen.items()
    ):
        raise ValueError(
            "A matching frozen weather, fusion and calibration release is required"
        )
    model = Forecaster(d)
    start = server_now()
    issue = choose_issue(start)
    key = stamp(issue)
    # Keep local dry runs outside the public ledger so they cannot suppress
    # a separately timestamped Actions run for the same nominal issue.
    folder = (
        LEDGER / "locks"
        if os.getenv("GITHUB_ACTIONS") == "true"
        else ROOT / ".cache" / "local-locks"
    )
    out = folder / (key + ".json.gz")
    if out.exists():
        print("Existing immutable lock", key)
        actions_output("created", "false")
        return
    inputs = sorted({node for site in TARGETS for node in geometry(site)[0]})
    mapping = office_mapping()
    offices = sorted({mapping[site] for site in TARGETS})
    # Receive proof uses both AWC receiptTime and independent retrieval before issue.
    with ThreadPoolExecutor(5) as pool:
        met = pool.submit(metars, inputs, start)
        nb = pool.submit(latest_nbm, issue, start)
        raw = dict(
            zip(
                offices,
                pool.map(
                    lambda office: discussion(
                        office, min(start, issue - timedelta(minutes=30))
                    ),
                    offices,
                ),
            )
        )
        reports, met_meta = met.result()
        guidance, nb_meta = nb.result()
    fetched = server_now()
    if fetched >= issue:
        raise RuntimeError(
            "Input acquisition crossed the issue cutoff; rerun at the next issue"
        )
    issue_s = int(issue.timestamp())
    arrays = [tokenize(reports, site, issue_s) for site in TARGETS]
    x, xy = (np.stack(a) for a in zip(*arrays))
    lat = np.array([STATIONS[s]["lat"] for s in TARGETS])
    lon = np.array([STATIONS[s]["lon"] for s in TARGETS])
    nbm = np.asarray([guidance.get(s, [None] * 3) for s in TARGETS], dtype=np.float32)
    texts = np.full((len(TARGETS), 2, 384), np.nan, dtype=np.float32)
    part_list = sorted({s for a in raw.values() if a for s in a["parts"][:2]})
    embeddings = (
        dict(zip(part_list, encode(part_list))) if part_list and model.with_text else {}
    )
    for i, site in enumerate(TARGETS):
        doc = raw[mapping[site]]
        if doc and embeddings:
            for j, part in enumerate(doc["parts"][:2]):
                texts[i, j] = embeddings[part]
    pred = model.predict(
        x, xy, np.full(len(x), issue_s), lat, lon, x[:, 0, -1, 0], nbm=nbm, text=texts
    )
    cases = []
    fields = {
        "model_c": "obs_c",
        "low_c": "obs_lo",
        "high_c": "obs_hi",
        "corrected_c": "corrected_c",
        "corrected_low_c": "corrected_lo",
        "corrected_high_c": "corrected_hi",
        "bust_probability": "bust_probability",
    }
    for i, site in enumerate(TARGETS):
        site_reports = [
            (o, rec, raw_text)
            for o, rec, raw_text in reports.get(site, [])
            if o <= rec <= issue_s
        ]
        history = {}
        for o, rec, raw_text in sorted(site_reports, key=lambda r: (r[0], r[1], r[2])):
            val = decode_metar(raw_text)[0]
            if np.isfinite(val):
                history[o] = {
                    "time": iso(datetime.fromtimestamp(o, UTC)),
                    "temp_c": float(val),
                }
        afd = raw[mapping[site]]
        card = {k: afd[k] for k in ("office", "issued_at", "url")} if afd else None
        if card:
            card["excerpt"] = " ".join(afd["parts"][:1])[:550]
        cases.append(
            {
                "station": site,
                "issue": iso(issue),
                "valid": iso(issue + timedelta(hours=6)),
                "mode": "live",
                "horizon_hours": 6,
                "noaa_c": clean_number(nbm[i, 2]),
                "observed_c": None,
                "afd": card,
                "history": list(history.values()),
                "bust_threshold_c": 2,
                **{k: clean_number(pred[field][i, 2]) for k, field in fields.items()},
            }
        )
    clock = server_now()
    if clock >= issue:
        raise RuntimeError("Inference crossed issue cutoff. Discarded forecasts.")
    if (d / "freeze.json").read_bytes() != manifest_bytes:
        raise ValueError("Model release changed during inference; discarded lock")
    weights = {**frozen, "freeze.json": digest(manifest_bytes)}
    record = {
        "schema": 1,
        "issue": iso(issue),
        "locked_at": iso(clock),
        "cutoff": iso(start),
        "received_inputs_by": iso(fetched),
        "clock_source": "NOAA public S3 HTTP Date",
        "actions_run_id": os.getenv("GITHUB_RUN_ID"),
        "actions_run_attempt": os.getenv("GITHUB_RUN_ATTEMPT"),
        "git_revision": os.getenv("GITHUB_SHA"),
        "weight_sha256": weights,
        "nbm": nb_meta,
        "awc_sources": met_meta,
        "metar_reports": reports,
        "afd_documents": raw,
        "cases": cases,
    }
    write_json(out, record, immutable=True)
    actions_output("lock", str(out.relative_to(ROOT)).replace("\\", "/"))
    actions_output("key", key)
    actions_output("created", "true")
    print(
        "Captured",
        len(cases),
        "rows;",
        sum(r["corrected_c"] is not None for r in cases),
        "paired;",
        key,
        digest(out.read_bytes()),
    )


def attest(artifact_id, key):
    # GitHub v4 creates immutable upload artifacts. The Actions job passes the ID
    # returned by upload-artifact after uploading this single, previously locked file.
    repo = os.environ["GITHUB_REPOSITORY"]
    run = os.environ["GITHUB_RUN_ID"]
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
    }
    lock = LEDGER / "locks" / (key + ".json.gz")
    rec = read_json(lock)
    if (
        rec["actions_run_id"] != run
        or rec["actions_run_attempt"] != os.environ["GITHUB_RUN_ATTEMPT"]
    ):
        raise ValueError("Lock does not belong to this Actions run and attempt")
    artifact = request(
        f"https://api.github.com/repos/{repo}/actions/artifacts/{artifact_id}",
        headers=headers,
    ).json()
    expected = f"forecast-{key}-{run}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    if (
        artifact["name"] != expected
        or str(artifact["workflow_run"]["id"]) != run
        or artifact["expired"]
    ):
        raise ValueError("Remote artifact identity mismatch")
    if max(parse(artifact["created_at"]), parse(artifact["updated_at"])) >= parse(
        rec["issue"]
    ):
        print("Artifact arrived after issue and will not count in the public trial")
        return
    # Verify the archived bytes now so a wrongly configured upload path fails closed.
    import io
    import zipfile

    archive = request(
        f"https://api.github.com/repos/{repo}/actions/artifacts/{artifact_id}/zip",
        headers=headers,
    )
    if artifact.get("digest") != "sha256:" + digest(archive.content):
        raise ValueError("GitHub artifact digest mismatch")
    with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
        if len(z.namelist()) != 1 or z.read(z.namelist()[0]) != lock.read_bytes():
            raise ValueError("Archived lock differs from ledger file")
    proof = {
        "key": key,
        "lock_sha256": digest(lock.read_bytes()),
        "artifact_id": artifact_id,
        "artifact_sha256": digest(archive.content),
        "github_created_at": artifact["created_at"],
        "github_updated_at": artifact["updated_at"],
        "run_url": f"https://github.com/{repo}/actions/runs/{run}",
        "artifact_url": f"https://github.com/{repo}/actions/runs/{run}/artifacts/{artifact_id}",
    }
    path = LEDGER / "proofs" / (key + ".json")
    if not path.exists():
        write_json(path, proof, immutable=True)
    print(
        "Independent pre-issue timestamp", proof["github_updated_at"], proof["run_url"]
    )


def latest_attested():
    for path in sorted((LEDGER / "proofs").glob("*.json")):
        lock = LEDGER / "locks" / (path.stem + ".json.gz")
        proof = read_json(path)
        if proof["lock_sha256"] != digest(lock.read_bytes()):
            raise ValueError("Lock digest differs from public timestamp")
        rec = read_json(lock)
        if parse(proof["github_updated_at"]) >= parse(rec["issue"]):
            raise ValueError("Public timestamp crosses forecast issue")
        yield path.stem, rec, proof


def verifying_readings(valid):
    # The rotating operational directory receives the file first; daily archive
    # directories can remain empty for several days.
    name = f"{valid:%Y%m%d_%H}00.gz"
    live_url = (
        "https://madis-data.ncep.noaa.gov/madisPublic1/data/LDAD/hfmetar/netCDF/" + name
    )
    sources = [live_url, object_url("truth", valid)]
    for url in sources:
        try:
            response = request(url)
        except requests.HTTPError as exc:
            if exc.response.status_code == 404:
                continue
            raise
        try:
            rows = decode("truth", response.content, valid)
        except (EOFError, gzip.BadGzipFile):
            continue
        return rows, {
            "url": url,
            "sha256": digest(response.content),
            "last_modified": response.headers.get("Last-Modified"),
        }
    return [], {"sources_checked": sources, "status": "pending archive"}


def score():
    now = server_now()
    for key, rec, _ in latest_attested():
        valid = parse(rec["cases"][0]["valid"])
        if now < valid + timedelta(minutes=20):
            continue
        out = LEDGER / "outcomes" / (key + ".json")
        if out.exists():
            continue
        pending = now - valid < MAX_RETRIES
        rows, meta = verifying_readings(valid)
        readings = defaultdict(set)
        for site, c, flag in rows:
            if site in TARGETS:
                readings[site].add(c)
        unique = {
            site: next(iter(values))
            for site, values in readings.items()
            if len(values) == 1
        }
        # Publish available thermometers immediately, and retry missing sites until
        # the archive closes. Each individual outcome remains immutable.
        for site, value in unique.items():
            one = LEDGER / "observations" / key / (site + ".json")
            if not one.exists():
                write_json(
                    one,
                    dict(
                        valid=iso(valid), temp_c=value, source=meta, checked_at=iso(now)
                    ),
                    immutable=True,
                )
        if len(unique) == len(TARGETS) or not pending:
            recorded = {
                site
                for site in TARGETS
                if (LEDGER / "observations" / key / (site + ".json")).exists()
            }
            write_json(
                out,
                dict(
                    valid=iso(valid),
                    checked_at=iso(now),
                    matched=len(recorded),
                    unavailable=sorted(set(TARGETS) - recorded),
                ),
                immutable=True,
            )


def refresh_readings():
    """Append late-arriving intermediate METARs for display only. Predictions stay frozen."""
    now = server_now()
    active = [
        (key, rec)
        for key, rec, _ in latest_attested()
        if parse(rec["issue"])
        < now
        < parse(rec["cases"][0]["valid"]) + timedelta(hours=8)
    ]
    if not active:
        return
    current = now.replace(minute=0, second=0, microsecond=0)
    pending = [
        (key, rec, LEDGER / "updates" / key / (stamp(current) + ".json.gz"))
        for key, rec in active
    ]
    if all(path.exists() for _, _, path in pending):
        return
    reports, sources = metars(TARGETS, now)
    for key, rec, path in pending:
        if path.exists():
            continue
        lower, upper = (
            parse(rec["locked_at"]).timestamp(),
            parse(rec["cases"][0]["valid"]).timestamp(),
        )
        # The verifying clock itself is excluded from the interactive history.
        rows = [
            [s, ob, receipt, raw]
            for s, site_reports in reports.items()
            for ob, receipt, raw in site_reports
            if lower < ob < upper and receipt <= now.timestamp()
        ]
        write_json(
            path,
            {"fetched": iso(now), "sources": sources, "reports": rows},
            immutable=True,
        )


def history_updates(key):
    history = defaultdict(dict)
    for path in sorted((LEDGER / "updates" / key).glob("*.json.gz")):
        for s, ob, receipt, raw in read_json(path)["reports"]:
            val = decode_metar(raw)[0]
            if np.isfinite(val) and receipt >= history[s].get(ob, (-1,))[0]:
                history[s][ob] = (receipt, val)
    return {
        s: [
            {"time": iso(datetime.fromtimestamp(ob, UTC)), "temp_c": float(val)}
            for ob, (_, val) in sorted(rows.items())
        ]
        for s, rows in history.items()
    }


def make_feed():
    replay = DOCS / "replay.json"
    source = read_json(replay) if replay.exists() else {"airports": [], "cases": []}
    if any(c.get("mode") != "replay" for c in source["cases"]):
        raise ValueError("Archive source contains rows with another mode")
    airports = {a["id"]: a for a in source["airports"]}
    for site in TARGETS:
        airports.setdefault(
            site,
            {
                "id": site,
                "name": site,
                "lat": STATIONS[site]["lat"],
                "lon": STATIONS[site]["lon"],
            },
        )
    cases = list(source["cases"])
    live_count = 0
    for key, rec, proof in latest_attested():
        updates = history_updates(key)
        for orig in rec["cases"]:
            c = {
                **orig,
                "locked_at": rec["locked_at"],
                "proof_url": proof["run_url"],
                "public_at": proof["github_updated_at"],
            }
            c["history"] = orig.get("history", []) + updates.get(c["station"], [])
            truth = LEDGER / "observations" / key / (c["station"] + ".json")
            if truth.exists():
                observation = read_json(truth)
                c.update(
                    observed_c=observation["temp_c"], observed_at=observation["valid"]
                )
            cases.append(c)
            live_count += 1
    write_json(
        DOCS / "feed.json",
        {
            **source,
            "airports": list(airports.values()),
            "cases": cases,
            "updated_at": iso(server_now()),
        },
    )
    print(
        "UI feed:",
        len(source["cases"]),
        "archived;",
        live_count,
        "public prospective cases",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("capture", "score", "feed", "readings"):
        sub.add_parser(command)
    proof = sub.add_parser("attest")
    proof.add_argument("artifact_id", type=int)
    proof.add_argument("key")
    args = parser.parse_args()
    if args.command == "attest":
        attest(args.artifact_id, args.key)
    elif args.command == "capture":
        capture()
    elif args.command == "score":
        score()
    elif args.command == "readings":
        refresh_readings()
    else:
        make_feed()
