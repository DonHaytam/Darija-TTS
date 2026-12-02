"""Sonde : que contiennent réellement les pages de licence ?

Usage : python scripts/probe_license_pages.py <url> [<url> ...]
"""
import re
import sys

import requests

UA = {"User-Agent": "darija-tts-dataset/0.1"}
PATTERNS = ["cc by-sa 4.0", "cc by 4.0", "cc by-nc-nd 4.0", "cc0", "mit license",
            "apache", "non-commercial", "research use only", "odc-by",
            "creativecommons", "public domain"]


def clean(html: str) -> str:
    html = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


for url in sys.argv[1:]:
    print("=" * 100)
    print(url)
    try:
        r = requests.get(url, timeout=20, headers=UA)
        print("  HTTP", r.status_code, "| len", len(r.text))
        txt = clean(r.text).lower()
        found = [p for p in PATTERNS if p in txt]
        print("  motifs:", found or "aucun")
        m = re.search(r"<title[^>]*>(.*?)</title>", r.text, re.S | re.I)
        if m:
            print("  titre:", re.sub(r"\s+", " ", m.group(1)).strip()[:120])
        for p in found[:3]:
            i = txt.find(p)
            print(f"    ...{txt[max(0, i-120):i+120]}...")
    except Exception as exc:
        print("  ERREUR", type(exc).__name__, exc)
