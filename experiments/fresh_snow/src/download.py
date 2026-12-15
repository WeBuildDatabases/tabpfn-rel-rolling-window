"""Download NOAA GHCN-Daily data (Parquet, by year and element) plus station metadata.

Source: s3://noaa-ghcn-pds (AWS Open Data, public domain). Files are cached under
data/raw and skipped if already present, so reruns are cheap.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import re
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

BUCKET = "https://noaa-ghcn-pds.s3.amazonaws.com"
META_FILES = ["ghcnd-stations.txt", "ghcnd-inventory.txt", "readme.txt"]


def _get(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def _list_keys(prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={prefix}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        body = urllib.request.urlopen(url, timeout=60).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", body)
        m = re.search(r"<NextContinuationToken>([^<]+)<", body)
        if not m:
            return keys
        token = m.group(1)


def main() -> None:
    import urllib.parse  # noqa: F401  (used in _list_keys)

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--first-year", type=int)
    ap.add_argument("--last-year", type=int)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    raw = Path(cfg["paths"]["raw"])
    first = args.first_year or cfg["data"]["first_year"]
    last = args.last_year or cfg["data"]["last_year"]

    jobs = [(f"{BUCKET}/{m}", raw / m) for m in META_FILES]
    for year in range(first, last + 1):
        for el in cfg["data"]["elements"]:
            prefix = f"parquet/by_year/YEAR={year}/ELEMENT={el}/"
            for key in _list_keys(prefix):
                jobs.append((f"{BUCKET}/{key}", raw / key.removeprefix("parquet/")))
    print(f"{len(jobs)} files ({first}-{last})")
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: _get(*j), jobs))
    print("done")


if __name__ == "__main__":
    import urllib.parse  # noqa: F401

    main()
