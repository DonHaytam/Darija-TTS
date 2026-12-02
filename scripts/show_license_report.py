"""Affiche le rapport de vérification automatique des licences."""
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/reports/license_verification.csv")
rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
print(f"{'source_id':26} {'status':11} {'declared':20} {'api_license':18} {'gated':6} detected")
print("-" * 120)
for r in rows:
    det = (r["detected_licenses"] or "")[:34]
    print(f"{r['source_id']:26} {r['status']:11} {r['declared_license']:20} "
          f"{r['api_license']:18} {r['gated']:6} {det}")
print("-" * 120)
print(f"{len(rows)} sources contrôlées")
for r in rows:
    if r.get("access_note"):
        print(f"\n! {r['source_id']} : {r['access_note']}")
