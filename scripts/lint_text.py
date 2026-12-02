"""Vérifie qu'il ne reste pas de caractères parasites (CJK, cyrillique) dans
les fichiers texte du projet."""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BAD = re.compile(r"[\u0400-\u04ff\u4e00-\u9fff\u3000-\u303f]+")

bad = []
for path in list(ROOT.rglob("*.md")) + list(ROOT.rglob("*.py")) + list(ROOT.rglob("*.yaml")) + list(ROOT.rglob("*.csv")):
    if any(part in {".git", "__pycache__", ".pytest_cache", "data"} for part in path.parts):
        continue
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        continue
    for i, line in enumerate(text.splitlines(), 1):
        m = BAD.search(line)
        if m:
            bad.append((path.relative_to(ROOT), i, m.group(0), line.strip()[:100]))

for b in bad:
    print(f"{b[0]}:{b[1]}  [{b[2]}]  {b[3]}")
print(f"\n{len(bad)} ligne(s) suspecte(s)")
sys.exit(1 if bad else 0)
