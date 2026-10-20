"""
build_training_data.py
======================
Single script: reads masail_master.jsonl, applies strict quality filter,
outputs 4 ready-to-use training files (one per Madhhab) for LoRA fine-tuning.

Quality requirements per school position:
  - hukm        : must be non-empty
  - istidlal    : must be non-empty  (reasoning — core training signal)
  - dalil       : at least one entry with non-empty 'text' field

Output format per record:
  {
    "instruction": "<neutral Arabic question>",
    "output": {
      "hukm": "...",
      "istidlal": "...",
      "dalil": [{"type": "...", "text": "...", "support": "..."}],
      "conditions": [...],
      "ikhtilaf_root": "..."
    },
    "metadata": {
      "masala_id": "...",
      "madhhab": "hanafi|maliki|shafii|hanbali",
      "chapter": "...",
      "subchapter": "...",
      "source": {...}
    }
  }

The Colab fine-tuning notebook converts this to chat format automatically.
"""

import json
import os

# ── Paths ──────────────────────────────────────────────────────────────────
INPUT   = r"D:\Nu\semteer 8\N;p App\project\Data\data\master\masail_master.jsonl"
OUT_DIR = r"D:\Nu\semteer 8\N;p App\project\Data\data\finetune"

SCHOOLS = ["hanafi", "maliki", "shafii", "hanbali"]

os.makedirs(OUT_DIR, exist_ok=True)

# ── Quality helpers ────────────────────────────────────────────────────────

def _filled_str(val) -> bool:
    """Non-empty string."""
    return bool(str(val or "").strip())

def _clean_dalil(raw) -> list:
    """
    Returns a cleaned dalil list.
    Keeps only entries that have a non-empty 'text' field.
    Fills missing 'type' or 'support' with empty string instead of crashing.
    """
    if not isinstance(raw, list):
        return []
    cleaned = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").strip()
        if not text:
            continue                          # drop entries with no text
        cleaned.append({
            "type":    str(entry.get("type")    or "").strip(),
            "text":    text,
            "support": str(entry.get("support") or "").strip(),
        })
    return cleaned

def _is_training_ready(pos: dict) -> bool:
    """
    Returns True only if this school position has all 3 required fields:
      hukm, istidlal, and at least one dalil with text.
    """
    if pos.get("position_status", "no_clear_position") == "no_clear_position":
        return False
    if not _filled_str(pos.get("hukm")):
        return False
    if not _filled_str(pos.get("istidlal")):
        return False
    dalil = _clean_dalil(pos.get("dalil"))
    if not dalil:
        return False
    return True

# ── Main build ─────────────────────────────────────────────────────────────

counts  = {s: 0 for s in SCHOOLS}
skipped = {s: {"no_position": 0, "missing_hukm": 0,
               "missing_istidlal": 0, "missing_dalil": 0} for s in SCHOOLS}

files = {
    s: open(os.path.join(OUT_DIR, f"train_{s}.jsonl"), "w", encoding="utf-8")
    for s in SCHOOLS
}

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

            # ── Track skip reason ────────────────────────────────────────
            if pos.get("position_status", "no_clear_position") == "no_clear_position":
                skipped[school]["no_position"] += 1
                continue
            if not _filled_str(pos.get("hukm")):
                skipped[school]["missing_hukm"] += 1
                continue
            if not _filled_str(pos.get("istidlal")):
                skipped[school]["missing_istidlal"] += 1
                continue
            dalil = _clean_dalil(pos.get("dalil"))
            if not dalil:
                skipped[school]["missing_dalil"] += 1
                continue

            # ── Build output — only fields the model should generate ─────
            output = {
                "hukm":          str(pos.get("hukm")         or "").strip(),
                "istidlal":      str(pos.get("istidlal")      or "").strip(),
                "dalil":         dalil,
                "conditions":    [str(c) for c in (pos.get("conditions") or []) if str(c or "").strip()],
                "ikhtilaf_root": str(rec.get("ikhtilaf_root") or "").strip(),
            }

            example = {
                "instruction": question,
                "output":      output,
                "metadata": {
                    "masala_id":  rec.get("id"),
                    "madhhab":    school,
                    "chapter":    rec.get("chapter"),
                    "subchapter": rec.get("subchapter"),
                    "source":     rec.get("source"),
                },
            }

            files[school].write(json.dumps(example, ensure_ascii=False) + "\n")
            counts[school] += 1

for f in files.values():
    f.close()

# ── Report ─────────────────────────────────────────────────────────────────

print("=" * 65)
print("Training files saved to:", OUT_DIR)
print("=" * 65)
print()
print(f"  {'School':<10}  {'Saved':>6}  {'no_pos':>7}  {'no_hukm':>8}  {'no_istidlal':>12}  {'no_dalil':>9}")
print(f"  {'-'*58}")
for s in SCHOOLS:
    sk = skipped[s]
    print(
        f"  {s:<10}  {counts[s]:>6}"
        f"  {sk['no_position']:>7}"
        f"  {sk['missing_hukm']:>8}"
        f"  {sk['missing_istidlal']:>12}"
        f"  {sk['missing_dalil']:>9}"
    )
print()
print("Files generated:")
for s in SCHOOLS:
    path = os.path.join(OUT_DIR, f"train_{s}.jsonl")
    print(f"  train_{s}.jsonl  ->  {counts[s]} examples")
print()
print("Next step: upload these 4 files to Google Drive at:")
print("  MyDrive/masail_project/data/finetune/train_hanafi.jsonl")
print("  MyDrive/masail_project/data/finetune/train_maliki.jsonl")
print("  MyDrive/masail_project/data/finetune/train_shafii.jsonl")
print("  MyDrive/masail_project/data/finetune/train_hanbali.jsonl")
print("Then run colab_finetune.ipynb.")
