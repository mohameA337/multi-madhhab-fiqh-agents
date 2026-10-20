import json
import os

INPUT   = r"D:\Nu\semteer 8\N;p App\project\Data\data\master\masail_all4schools.jsonl"
OUT_DIR = r"D:\Nu\semteer 8\N;p App\project\Data\data\finetune"

SCHOOLS = ["hanafi", "maliki", "shafii", "hanbali"]

os.makedirs(OUT_DIR, exist_ok=True)

counts  = {s: 0 for s in SCHOOLS}
skipped = {s: 0 for s in SCHOOLS}

files = {
    s: open(os.path.join(OUT_DIR, f"train_{s}.jsonl"), "w", encoding="utf-8")
    for s in SCHOOLS
}


def _filled(val) -> bool:
    """True if value is a non-empty string or non-empty list."""
    if isinstance(val, list):
        return len(val) > 0
    return bool(str(val or "").strip())


with open(INPUT, "r", encoding="utf-8") as fin:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)

        question = str(rec.get("masala_ar") or "").strip()
        if not question:
            continue

        positions = rec.get("positions") or {}

        for school in SCHOOLS:
            pos = positions.get(school) or {}

            # Skip if no clear position
            if pos.get("position_status", "no_clear_position") == "no_clear_position":
                skipped[school] += 1
                continue

            hukm      = str(pos.get("hukm")      or "").strip()
            istidlal  = str(pos.get("istidlal")  or "").strip()

            # Quality gate: must have BOTH hukm and istidlal
            # Samples with empty istidlal teach the model to output empty reasoning
            if not hukm or not istidlal:
                skipped[school] += 1
                continue

            # Build output — keep all fields the model should generate at inference
            # (dalil is kept: structured evidence citation is the project's core output)
            output = {
                "hukm":             hukm,
                "istidlal":         istidlal,
                "dalil":            pos.get("dalil")      or [],
                "conditions":       pos.get("conditions") or [],
                "ikhtilaf_root":    str(rec.get("ikhtilaf_root") or ""),
            }

            example = {
                "instruction": question,   # neutral — no school mentioned
                "output":      output,
                "metadata": {
                    "masala_id":  rec.get("id"),
                    "madhhab":    school,          # added: useful for tracking/debugging
                    "chapter":    rec.get("chapter"),
                    "subchapter": rec.get("subchapter"),
                    "source":     rec.get("source"),
                }
            }

            files[school].write(json.dumps(example, ensure_ascii=False) + "\n")
            counts[school] += 1

for f in files.values():
    f.close()

print("Fine-tune datasets saved to:", OUT_DIR)
print()
print(f"  {'School':<10}  {'Saved':>6}  {'Skipped':>7}")
print(f"  {'-'*27}")
for school in SCHOOLS:
    print(f"  {school:<10}  {counts[school]:>6}  {skipped[school]:>7}")
print()
print("Note: samples skipped = no_clear_position OR missing hukm/istidlal")
