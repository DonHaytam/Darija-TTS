"""Build the canonical final TTS dataset from the validated metadata."""
from __future__ import annotations
import csv, json, os, shutil, hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "data" / "processed" / "metadata.csv"
OUT = ROOT / "outputs" / "tts_final"
AUDIO_OUT = OUT / "audio"
SPLITS_IN = ROOT / "outputs" / "splits"
SPLITS_OUT = ROOT / "outputs" / "splits"

NEW_COLS = [
 "sample_id","audio_path","source","source_id","dataset_split",
 "text_original","text_normalized","text_tts","text_arabizi","language","dialect",
 "text_verified","transcription_status",
 "audio_format","sample_rate","channels","duration_seconds","audio_quality",
 "audio_quality_status","audio_status",
 "speaker_id","speaker_description","speaker_gender","speaker_age_range",
 "speaker_accent","speaker_region","speaker_voice_characteristics","speaker_metadata_status",
 "source_name","source_url","license","license_status","attribution","collection_date",
 "review_status","quality_flags","duplicate_status","tts_ready","exclusion_reason",
]

def gender_from_id(spk):
    if spk.startswith("doda_f"): return "female"
    if spk.startswith("doda_m"): return "male"
    return "unknown"

def speaker_desc(spk):
    if spk.startswith("doda_"):
        g = "female" if spk.startswith("doda_f") else "male"
        return "Moroccan Darija speaker (DODa/AtlasIA), %s, region/accent not documented" % g
    return "unknown"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    AUDIO_OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(META, encoding="utf-8-sig")))
    usable = [r for r in rows if r.get("review_status")=="approved" and (r.get("tts_ready") or "").lower()!="false"
              and (r.get("text_normalized") or "").strip() and (r.get("audio_path") or "").strip()]
    # verify audio exists
    final_rows = []
    for r in usable:
        src_audio = ROOT / "data" / r["audio_path"]
        if not src_audio.exists():
            continue
        # duration check
        try:
            dur = float(r.get("duration") or 0)
        except ValueError:
            continue
        if dur <= 0 or dur > 20:
            continue
        final_rows.append(r)

    # copy audio
    for r in final_rows:
        src = ROOT / "data" / r["audio_path"]
        dst = AUDIO_OUT / (r["id"] + ".wav")
        if not dst.exists():
            shutil.copy2(src, dst)

    # build metadata
    out_rows = []
    for r in final_rows:
        spk = (r.get("speaker_id") or "").strip() or "unknown"
        if spk == "":
            spk = "unknown"
        # dvoice has no speaker id
        if r.get("source") == "dvoice_darija":
            spk = "unknown"
            smd = "not_provided"
            desc = "unknown"
            gender = "unknown"
        else:
            smd = "partial"
            desc = speaker_desc(spk)
            gender = gender_from_id(spk)
        lic_status = "confirmed" if str(r.get("license_verified","")).lower()=="true" else "pending"
        out_rows.append({
            "sample_id": r["id"],
            "audio_path": "outputs/tts_final/audio/%s.wav" % r["id"],
            "source": r.get("source",""),
            "source_id": r.get("source_detail","") or r["id"],
            "dataset_split": r.get("split",""),
            "text_original": r.get("text_original",""),
            "text_normalized": r.get("text_normalized",""),
            "text_tts": r.get("text_tts",""),
            "text_arabizi": r.get("text_arabizi",""),
            "language": r.get("language",""),
            "dialect": r.get("dialect",""),
            "text_verified": "true" if r.get("transcription_status")=="verified" else "false",
            "transcription_status": r.get("transcription_status",""),
            "audio_format": "wav",
            "sample_rate": r.get("sample_rate",""),
            "channels": r.get("channels",""),
            "duration_seconds": r.get("duration",""),
            "audio_quality": r.get("audio_quality",""),
            "audio_quality_status": r.get("audio_quality",""),
            "audio_status": r.get("audio_status",""),
            "speaker_id": spk,
            "speaker_description": desc,
            "speaker_gender": gender,
            "speaker_age_range": "unknown",
            "speaker_accent": "unknown",
            "speaker_region": "unknown",
            "speaker_voice_characteristics": "unknown",
            "speaker_metadata_status": smd,
            "source_name": r.get("source",""),
            "source_url": r.get("source_url",""),
            "license": r.get("license",""),
            "license_status": lic_status,
            "attribution": r.get("attribution_text","") or ("AtlasIA — Moroccan Darija Speech Dataset (DODa-audio-dataset), 2025" if r.get("source")=="doda_audio" else ""),
            "collection_date": "",
            "review_status": r.get("review_status",""),
            "quality_flags": r.get("review_flags",""),
            "duplicate_status": "unique",
            "tts_ready": r.get("tts_ready",""),
            "exclusion_reason": "",
        })

    # write metadata.csv
    with open(OUT/"metadata.csv","w",encoding="utf-8-sig",newline="") as fh:
        w=csv.DictWriter(fh, fieldnames=NEW_COLS)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    # speakers.csv
    spk_agg = defaultdict(lambda: {"n":0,"dur":0.0,"gender":"unknown","desc":"unknown","status":"not_provided"})
    for r in out_rows:
        s=r["speaker_id"]; a=spk_agg[s]
        a["n"]+=1
        try: a["dur"]+=float(r["duration_seconds"])
        except: pass
        if a["desc"]=="unknown" and r["speaker_description"]!="unknown":
            a["desc"]=r["speaker_description"]
            a["gender"]=r["speaker_gender"]
            a["status"]=r["speaker_metadata_status"]
    spk_cols=["speaker_id","speaker_description","speaker_gender","speaker_age_range","speaker_accent","speaker_region","speaker_voice_characteristics","num_utterances","total_duration_seconds","metadata_status"]
    with open(OUT/"speakers.csv","w",encoding="utf-8-sig",newline="") as fh:
        w=csv.DictWriter(fh, fieldnames=spk_cols)
        w.writeheader()
        for sid,a in spk_agg.items():
            w.writerow({
                "speaker_id": sid,
                "speaker_description": a["desc"],
                "speaker_gender": a["gender"],
                "speaker_age_range": "unknown",
                "speaker_accent": "unknown",
                "speaker_region": "unknown",
                "speaker_voice_characteristics": "unknown",
                "num_utterances": a["n"],
                "total_duration_seconds": round(a["dur"],3),
                "metadata_status": a["status"],
            })

    # manifest.jsonl
    with open(OUT/"manifest.jsonl","w",encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps({
                "sample_id": r["sample_id"],
                "audio": r["audio_path"],
                "text": r["text_tts"] or r["text_normalized"],
                "text_original": r["text_original"],
                "text_normalized": r["text_normalized"],
                "speaker_id": r["speaker_id"],
                "duration": r["duration_seconds"],
                "source": r["source"],
                "license": r["license"],
                "license_status": r["license_status"],
                "split": r["dataset_split"],
            }, ensure_ascii=False) + "\n")

    # statistics.json
    total_dur = sum(float(r["duration_seconds"]) for r in out_rows)
    spk_counts = Counter(r["speaker_id"] for r in out_rows)
    src_counts = Counter(r["source"] for r in out_rows)
    stats = {
        "total_utterances": len(out_rows),
        "total_duration_seconds": round(total_dur,3),
        "total_duration_hours": round(total_dur/3600,3),
        "total_audio_bytes": sum(os.path.getsize(AUDIO_OUT/(r["sample_id"]+".wav")) for r in out_rows),
        "num_speakers": len(spk_counts),
        "num_sources": len(src_counts),
        "num_unique_texts": len(set(r["text_normalized"] for r in out_rows)),
        "avg_duration": round(total_dur/len(out_rows),3),
        "min_duration": round(min(float(r["duration_seconds"]) for r in out_rows),3),
        "max_duration": round(max(float(r["duration_seconds"]) for r in out_rows),3),
        "speakers": {k: {"utterances": v, "duration": round(sum(float(r["duration_seconds"]) for r in out_rows if r["speaker_id"]==k),3)} for k,v in spk_counts.items()},
        "sources": {k: {"utterances": v, "duration": round(sum(float(r["duration_seconds"]) for r in out_rows if r["source"]==k),3)} for k,v in src_counts.items()},
        "splits": {},
    }
    for split in ["train","validation","test"]:
        sr=[r for r in out_rows if r["dataset_split"]==split]
        stats["splits"][split]={"count": len(sr), "duration_hours": round(sum(float(r["duration_seconds"]) for r in sr)/3600,3)}
    with open(OUT/"statistics.json","w",encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    # splits
    for split in ["train","validation","test"]:
        subset=[r for r in out_rows if r["dataset_split"]==split]
        with open(SPLITS_OUT/(split+".csv" if split!="validation" else "validation.csv"),"w",encoding="utf-8-sig",newline="") as fh:
            # map sample_id back? use NEW_COLS subset? keep canonical metadata columns
            w=csv.DictWriter(fh, fieldnames=NEW_COLS)
            w.writeheader()
            for r in subset:
                w.writerow(r)
    # rename validation file name consistency: keep validation.csv
    print("usable samples:", len(out_rows))
    print("speakers:", len(spk_counts))
    print("hours:", round(total_dur/3600,3))

if __name__=="__main__":
    main()