"""Download the public Hugging Face files listed in configs/phase1.json into data/raw/.

Gated or unlicensed sources are skipped. Set HF_TOKEN to use an authenticated account.
Writes reports/download_manifest.json with size and SHA-256 for every file.
"""
import argparse
import concurrent.futures as cf
import fnmatch
import hashlib
import json
import os
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def _open(url):
    headers = {"User-Agent": "tts-darija-phase1"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def list_files(repo, include):
    """The tree API pages at 1000 entries; follow the Link header until the last page."""
    url, files = API.format(repo=repo), []
    while url:
        with _open(url) as r:
            tree = json.load(r)
            link = r.headers.get("Link", "")
        files += [f for f in tree if f["type"] == "file"
                  and any(fnmatch.fnmatch(f["path"], pat) for pat in include)]
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return files


def fetch(repo, entry, dest_root):
    dest = dest_root / entry["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == entry["size"]:
        return _record(entry, dest, skipped=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    sha = hashlib.sha256()
    with _open(RESOLVE.format(repo=repo, path=entry["path"])) as r, open(tmp, "wb") as f:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)
            sha.update(chunk)
    tmp.replace(dest)
    return _record(entry, dest, skipped=False)


def _record(entry, dest, skipped):
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": entry["path"], "bytes": dest.stat().st_size, "sha256": h.hexdigest(),
            "reused_existing": skipped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "phase1.json"))
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="", help="comma-separated source ids to fetch (default: all)")
    ap.add_argument("--report", default=str(ROOT / "reports" / "download_manifest.json"))
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    only = set(filter(None, args.only.split(",")))
    report = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(), "sources": {}}
    for sid, src in cfg["sources"].items():
        if only and sid not in only:
            continue
        if src.get("gated") or src.get("license") in (None, "", "unknown"):
            report["sources"][sid] = {"status": "skipped", "reason": "gated or no license"}
            continue
        root = Path(args.raw) / sid
        files = list_files(src["repo"], src["include"])
        print(f"[{sid}] {len(files)} files, {sum(f['size'] for f in files) / 1e6:.1f} MB")
        with cf.ThreadPoolExecutor(args.workers) as ex:
            recs = list(ex.map(lambda e: fetch(src["repo"], e, root), files))
        report["sources"][sid] = {"status": "ok", "repo": src["repo"], "license": src["license"],
                                  "files": recs}
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
