import json

INPUT        = r"D:\Nu\semteer 8\N;p App\project\Data\data\master\masail_master.jsonl"
OUTPUT_20    = r"D:\Nu\semteer 8\N;p App\project\Data\data\master\masail_quality20plus.jsonl"
OUTPUT_4SCH  = r"D:\Nu\semteer 8\N;p App\project\Data\data\master\masail_all4schools.jsonl"
OUTPUT_COMP  = r"D:\Nu\semteer 8\N;p App\project\Data\data\master\masail_complete.jsonl"

FOUR_SCHOOLS = ["hanafi", "maliki", "shafii", "hanbali"]

def _filled(val):
    """True if value is a non-empty string."""
    return bool(str(val or "").strip())


def all_four_present(rec):
    """All 4 schools have a real position (not no_clear_position)."""
    positions = rec.get("positions") or {}
    return all(
        positions.get(s, {}).get("position_status", "no_clear_position") != "no_clear_position"
        for s in FOUR_SCHOOLS
    )


def is_completely_filled(rec):
    """
    Every single field is filled for all 4 schools:
      - hukm, hukm_support, istidlal, istidlal_support all non-empty
      - at least one dalil, each dalil has type + text + support
      - position_status is established or inferred_by_analogy
    Global:
      - masala_ar, masala_en filled
      - ikhtilaf_root filled
    """
    if not _filled(rec.get("masala_ar")):
        return False
    if not _filled(rec.get("masala_en")):
        return False
    if not _filled(rec.get("ikhtilaf_root")):
        return False

    positions = rec.get("positions") or {}
    for school in FOUR_SCHOOLS:
        pos = positions.get(school) or {}

        if pos.get("position_status", "no_clear_position") == "no_clear_position":
            return False
        if not _filled(pos.get("hukm")):
            return False
        if not _filled(pos.get("hukm_support")):
            return False
        if not _filled(pos.get("istidlal")):
            return False
        if not _filled(pos.get("istidlal_support")):
            return False

        dalil_list = pos.get("dalil") or []
        if not dalil_list:
            return False
        for dalil in dalil_list:
            if not isinstance(dalil, dict):
                return False
            if not _filled(dalil.get("type")):
                return False
            if not _filled(dalil.get("text")):
                return False
            if not _filled(dalil.get("support")):
                return False

    return True


count_20   = 0
count_4sch = 0
count_comp = 0

with open(INPUT, "r", encoding="utf-8") as fin, \
     open(OUTPUT_20,   "w", encoding="utf-8") as f20, \
     open(OUTPUT_4SCH, "w", encoding="utf-8") as f4sch, \
     open(OUTPUT_COMP, "w", encoding="utf-8") as fcomp:

    for line in fin:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        score = rec.get("quality_score", 0)

        # Filter 1: score >= 20
        if score >= 20:
            f20.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count_20 += 1

        # Filter 2: score >= 20 AND all 4 schools have a real position
        if score >= 20 and all_four_present(rec):
            f4sch.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count_4sch += 1

        # Filter 3: every single field filled for all 4 schools
        if is_completely_filled(rec):
            fcomp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count_comp += 1

print(f"score >= 20                      : {count_20:>5} records  ->  {OUTPUT_20}")
print(f"score >= 20 + all 4 schools      : {count_4sch:>5} records  ->  {OUTPUT_4SCH}")
print(f"completely filled (every field)  : {count_comp:>5} records  ->  {OUTPUT_COMP}")
