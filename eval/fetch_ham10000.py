"""
Download the melanoma and nevus images of HAM10000 from the ISIC Archive,
with per-image metadata (diagnosis, lesion_id, confirmation type, license).

    python eval/fetch_ham10000.py eval/data

Images are CC-BY-NC (ISIC Archive, HAM10000 collection) and are not
committed to this repo. Re-running skips files that already exist.
"""

from __future__ import annotations

import json
import ssl
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.isic-archive.com/api/v2/images/search/"
HAM10000_COLLECTION = 212
CLASSES = {"melanoma": '"Melanoma, NOS"', "nevus": "Nevus"}

try:  # python.org builds on macOS ship without a CA bundle
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl.create_default_context()


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60, context=SSL_CTX) as r:
        return json.load(r)


def list_class(label: str, diagnosis: str) -> list[dict]:
    params = {"collections": HAM10000_COLLECTION, "query": f"diagnosis_3:{diagnosis}", "limit": 100}
    url, rows = f"{API}?{urllib.parse.urlencode(params)}", []
    while url:
        page = get_json(url)
        for r in page["results"]:
            c = r["metadata"]["clinical"]
            rows.append({
                "isic_id": r["isic_id"],
                "label": label,
                "lesion_id": c.get("lesion_id") or r["isic_id"],
                "diagnosis": c.get("diagnosis_3"),
                "confirm_type": c.get("diagnosis_confirm_type"),
                "license": r["copyright_license"],
                "attribution": r["attribution"],
                "url": r["files"]["full"]["url"],
            })
        url = page.get("next")
        print(f"\r{label}: {len(rows)}/{page['count']}", end="", flush=True)
    print()
    return rows


def download(row: dict, out: Path) -> None:
    path = out / f"{row['isic_id']}.jpg"
    if path.exists() and path.stat().st_size > 0:
        return
    with urllib.request.urlopen(row["url"], timeout=60, context=SSL_CTX) as r:
        data = r.read()
    path.write_bytes(data)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "eval/data")
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = [row for label, dx in CLASSES.items() for row in list_class(label, dx)]
    (out / "metadata.json").write_text(json.dumps(rows, indent=1))

    done = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        for _ in pool.map(lambda r: download(r, out / "images"), rows):
            done += 1
            if done % 250 == 0 or done == len(rows):
                print(f"\rdownloaded {done}/{len(rows)}", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
