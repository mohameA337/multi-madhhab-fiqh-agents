import json
import os
import sys
import traceback
from collections import Counter
from difflib import SequenceMatcher
from openai import OpenAI

# ==========================================
# Configuration
# ==========================================
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == "YOUR_OPENROUTER_API_KEY":
    print("[Error] Missing OpenRouter API Key.")
    sys.exit(1)

MODEL_NAME  = "qwen/qwen3-235b-a22b-2507"

INPUT_FILE  = r"D:\Nu\semteer 8\N;p App\project\Data\data\raw\zuhayli_chunks.jsonl"
OUTPUT_FULL = r"D:\Nu\semteer 8\N;p App\project\Data\data\master\masail_master.jsonl"
OUTPUT_TOP  = r"D:\Nu\semteer 8\N;p App\project\Data\data\master\masail_top500.jsonl"
DONE_FILE   = r"D:\Nu\semteer 8\N;p App\project\Data\data\master\masail_master_done.txt"
TOP_N       = 500

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)


# ==========================================
# 1. Pre-Filter  (zero API cost)
# ==========================================
def is_likely_fiqh(text, chapter="", subchapter=""):
    ignore_words = ["مقدمة", "تمهيد", "خاتمة", "فهرس", "تاريخ", "مصادر", "مراجع", "تعريف"]
    combined = (str(chapter) + " " + str(subchapter))
    if any(w in combined for w in ignore_words):
        return False
    score = 0
    fiqh_indicators = {
        "اختلف": 3, "الجمهور": 2, "ذهب الحنفية": 3, "ذهب المالكية": 3,
        "الشافعية": 2, "الحنابلة": 2, "استدل": 2, "دليلهم": 2,
        "الراجح": 2, "حكم": 1, "يجوز": 1, "يحرم": 1, "يكره": 1,
    }
    for word, points in fiqh_indicators.items():
        if word in text:
            score += points
    return score >= 3


# ==========================================
# 2. Quality Score  (for top-N selection)
# ==========================================
def quality_score(masala: dict) -> float:
    score = 0.0
    positions = masala.get("positions") or {}
    schools_with_data = 0

    for school in ["hanafi", "maliki", "shafii", "hanbali"]:
        pos = positions.get(school) or {}
        status = pos.get("position_status", "no_clear_position")

        if status == "established":
            score += 3
            schools_with_data += 1
        elif status == "inferred_by_analogy":
            score += 1
            schools_with_data += 1

        if str(pos.get("hukm_support")     or "").strip(): score += 1.5
        if str(pos.get("istidlal_support") or "").strip(): score += 1.0
        if str(pos.get("hukm")             or "").strip(): score += 0.5
        if str(pos.get("istidlal")         or "").strip(): score += 0.5

        for dalil in (pos.get("dalil") or []):
            if not isinstance(dalil, dict):
                continue
            if str(dalil.get("support") or "").strip():
                score += 0.5
            elif str(dalil.get("text") or "").strip():
                score += 0.2

    if masala.get("ikhtilaf_root"):
        score += 3
    if schools_with_data < 2:
        score -= 5

    return score


# ==========================================
# 3. Deduplication  (online, checks last 200)
# ==========================================
def _similar(a, b):
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def is_duplicate(title: str, existing_records: list, threshold: float = 0.88) -> bool:
    for rec in reversed(existing_records[-200:]):
        if _similar(title, str(rec.get("masala_ar") or "")) > threshold:
            return True
    return False


# ==========================================
# 4. Acceptance Filter  (>=2 schools, >=1 quote)
# ==========================================
def is_valid_masala(item: dict) -> tuple[bool, str]:
    if not item or not isinstance(item, dict):
        return False, "Not a dict"
    if not str(item.get("masala_ar") or "").strip():
        return False, "Missing title (masala_ar)"

    schools_with_hukm = 0
    total_supports    = 0

    for pos in (item.get("positions") or {}).values():
        if not pos or not isinstance(pos, dict):
            continue
        if str(pos.get("hukm") or "").strip():
            schools_with_hukm += 1
        if str(pos.get("hukm_support") or "").strip() or str(pos.get("istidlal_support") or "").strip():
            total_supports += 1

    if schools_with_hukm < 2:
        return False, f"Only {schools_with_hukm} school(s) with a hukm — need >=2"
    if total_supports == 0:
        return False, "No support quotes found for any school"

    return True, "OK"


# ==========================================
# 5. Support-Span Verifier
# ==========================================
def verify_support_spans(record: dict, chunk_text: str) -> dict:
    """
    For every filled school:
      - quote must exist verbatim in the chunk
      - quote must be >=15 chars
    Also flags if any single quote is reused >3 times across schools.
    Sets record["validated"] and record["validation_notes"].
    Every field access is None-safe.
    """
    issues      = []
    chunk_clean = " ".join(chunk_text.split())
    all_quotes  = []

    for school, pos in (record.get("positions") or {}).items():
        if not pos or not isinstance(pos, dict):
            continue
        if pos.get("position_status") == "no_clear_position":
            continue

        for field in ("hukm_support", "istidlal_support"):
            raw   = pos.get(field)
            quote = " ".join(str(raw).strip().split()) if raw is not None else ""
            if not quote:
                continue
            if quote not in chunk_clean:
                issues.append(f"{school}.{field}: not found in text")
            elif len(quote) < 15:
                issues.append(f"{school}.{field}: too short ({len(quote)} chars)")
            else:
                all_quotes.append(quote)

        for dalil in (pos.get("dalil") or []):
            if not isinstance(dalil, dict):
                continue
            raw   = dalil.get("support")
            quote = " ".join(str(raw).strip().split()) if raw is not None else ""
            if not quote:
                continue
            if quote not in chunk_clean:
                issues.append(f"{school}.dalil.support: not found in text")
            elif len(quote) < 15:
                issues.append(f"{school}.dalil.support: too short")
            else:
                all_quotes.append(quote)

    for q, count in Counter(all_quotes).items():
        if count > 3:
            issues.append(f"Quote reused {count}x: {q[:40]}...")

    record["validated"]        = len(issues) == 0
    record["validation_notes"] = "PASSED" if not issues else "FAILED: " + " | ".join(issues)
    return record


# ==========================================
# 6. System Prompt
# ==========================================
SYSTEM_PROMPT = """
[ROLE & PERSONA]
You are a Master Scholar of Comparative Islamic Jurisprudence (الفقه المقارن) and a Strict AI Data Annotator.
We are building LoRA training data for Arabic fiqh LLMs. Accuracy and GROUNDING to the source text are mandatory.

[CRITICAL RULES]
1. THE ESCAPE HATCH: If the text has NO comparative fiqh ruling at all, output EXACTLY:
   {"masail": []}

2. MULTIPLE MASAIL: A single chunk may discuss several distinct fiqh questions.
   Extract EACH one as a separate object in the masail array.
   A new masala begins when the topic shifts (e.g. "المطلب الثاني", "ثانياً", a new ruling heading).

3. THE HONESTY RULE: If a school's position is NOT stated in the text, use:
   "position_status": "no_clear_position"
   and leave all fields as empty strings / empty lists.
   DO NOT fill positions from your training knowledge — only what the text says.

4. STRICT GROUNDING: For every hukm, istidlal, and dalil you write, include a "support"
   field with an EXACT WORD-FOR-WORD QUOTE from the text.
   If you cannot find an exact quote, leave the field as an empty string — do not guess.

[OUTPUT FORMAT — strict JSON]
{
  "masail": [
    {
      "masala_ar": "صياغة المسألة باللغة العربية؟",
      "masala_en": "English translation of the question?",
      "positions": {
        "hanafi": {
          "hukm": "الحكم الشرعي عند الحنفية",
          "hukm_support": "EXACT QUOTE FROM TEXT",
          "dalil": [
            {
              "type": "quran|sunnah|qiyas|ijma|istihsan|maslaha|urf|other",
              "text": "ملخص الدليل",
              "support": "EXACT QUOTE OF EVIDENCE FROM TEXT"
            }
          ],
          "istidlal": "وجه الاستدلال",
          "istidlal_support": "EXACT QUOTE FROM TEXT",
          "conditions": ["شرط أو قيد"],
          "position_status": "established|inferred_by_analogy|no_clear_position"
        },
        "maliki":  {"hukm": "", "hukm_support": "", "dalil": [], "istidlal": "", "istidlal_support": "", "conditions": [], "position_status": "no_clear_position"},
        "shafii":  {"hukm": "", "hukm_support": "", "dalil": [], "istidlal": "", "istidlal_support": "", "conditions": [], "position_status": "no_clear_position"},
        "hanbali": {"hukm": "", "hukm_support": "", "dalil": [], "istidlal": "", "istidlal_support": "", "conditions": [], "position_status": "no_clear_position"}
      },
      "ikhtilaf_root": "سبب الخلاف (فقط إذا ذُكر صراحةً في النص، وإلا null)"
    }
  ]
}
"""


# ==========================================
# 7. LLM Call
# ==========================================
def _clean_json(raw: str) -> str:
    s = str(raw or "").strip()
    if s.startswith("```json"):
        s = s[7:]
    elif s.startswith("```"):
        s = s[3:]
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()


def extract_masail_from_chunk(chunk_text: str, chunk_id) -> list | str:
    """
    Returns:
        []           -- LLM says no masail in this chunk
        [dict, ...]  -- one or more masala dicts
        "JSON_ERROR" -- response was not valid JSON  (mark done, skip)
        "API_ERROR"  -- network / auth / model error (do NOT mark done, retry next run)
    """
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": f"Text:\n\n{chunk_text}"},
            ],
            temperature=0.0,
            top_p=0.1,
            response_format={"type": "json_object"},
        )

        raw  = response.choices[0].message.content
        data = json.loads(_clean_json(raw))

        # Accept both "masail" and legacy "items" key in case of prompt drift
        masail = data.get("masail")
        if masail is None:
            masail = data.get("items")
        if masail is None:
            masail = []
        if not isinstance(masail, list):
            print(f"  [JSON Error] chunk {chunk_id}: 'masail' is not a list")
            return "JSON_ERROR"
        return masail

    except json.JSONDecodeError as e:
        print(f"  [JSON Error] chunk {chunk_id}: {e}")
        return "JSON_ERROR"
    except Exception as e:
        print(f"  [API Error] chunk {chunk_id}: {e}")
        return "API_ERROR"


# ==========================================
# 8. Persistence helpers  (crash-safe)
# ==========================================
def _append_record(record: dict):
    """Append ONE record immediately to disk. Safe after this call returns."""
    with open(OUTPUT_FULL, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _mark_done(chunk_id: str):
    with open(DONE_FILE, "a", encoding="utf-8") as f:
        f.write(str(chunk_id) + "\n")


def _rebuild_top_n(extracted_records: list) -> list:
    scored = sorted(extracted_records, key=lambda r: r.get("quality_score", 0), reverse=True)
    top    = [r for r in scored if r.get("quality_score", 0) > 0][:TOP_N]
    with open(OUTPUT_TOP, "w", encoding="utf-8") as f:
        for rec in top:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return top


# ==========================================
# 9. Main
# ==========================================
def main():
    os.makedirs(os.path.dirname(OUTPUT_FULL), exist_ok=True)

    # ── Resume: load what is already on disk ──────────────────────────────────
    extracted_records: list[dict] = []
    done_ids: set[str] = set()

    if os.path.exists(OUTPUT_FULL):
        with open(OUTPUT_FULL, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    extracted_records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        print(f"[Resume] Loaded {len(extracted_records)} existing records from disk")

    if os.path.exists(DONE_FILE):
        with open(DONE_FILE, "r", encoding="utf-8") as f:
            done_ids = {l.strip() for l in f if l.strip()}
        print(f"[Resume] {len(done_ids)} chunks already done — will skip them")

    masala_counter = len(extracted_records)

    stats = {
        "chunks_processed":         0,
        "chunks_skipped_resume":    len(done_ids),
        "chunks_skipped_prefilter": 0,
        "chunks_no_masail_llm":     0,
        "chunks_api_error":         0,
        "chunks_json_error":        0,
        "masail_raw_from_llm":      0,
        "masail_rejected_invalid":  0,
        "masail_rejected_dup":      0,
        "masail_accepted":          masala_counter,
        "verifier_passed":          0,
        "verifier_failed":          0,
    }

    print(f"\nModel : {MODEL_NAME}")
    print(f"Input : {INPUT_FILE}")

    if not os.path.exists(INPUT_FILE):
        print(f"[Error] Input file not found: {INPUT_FILE}")
        return

    try:
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            for line_index, line in enumerate(f):
                if not line.strip():
                    continue

                # ── Parse input line safely ───────────────────────────────────
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"[WARN] Line {line_index}: bad JSON in input — skipping ({e})")
                    continue

                chunk_id   = str(chunk.get("chunk_index") or chunk.get("id") or line_index)
                chunk_text = str(chunk.get("text")       or "")
                chapter    = str(chunk.get("chapter")    or "")
                subchapter = str(chunk.get("subchapter") or "")
                volume     = chunk.get("volume",     "?")
                page_range = chunk.get("page_range", chunk.get("page", "?"))

                # ── Resume skip ───────────────────────────────────────────────
                if chunk_id in done_ids:
                    continue

                stats["chunks_processed"] += 1

                # ── Pre-filter ────────────────────────────────────────────────
                if not is_likely_fiqh(chunk_text, chapter, subchapter):
                    stats["chunks_skipped_prefilter"] += 1
                    _mark_done(chunk_id)
                    done_ids.add(chunk_id)
                    continue

                word_count = len(chunk_text.split())
                print(f"\nChunk {chunk_id:>4} | {word_count:>5}w | {(subchapter or chapter or '?')[:50]}")

                # ── LLM call ──────────────────────────────────────────────────
                result = extract_masail_from_chunk(chunk_text, chunk_id)

                if result == "API_ERROR":
                    # Do NOT mark done — chunk will be retried on next run
                    stats["chunks_api_error"] += 1
                    continue

                if result == "JSON_ERROR":
                    # Mark done so we don't retry a broken response forever
                    stats["chunks_json_error"] += 1
                    _mark_done(chunk_id)
                    done_ids.add(chunk_id)
                    continue

                if len(result) == 0:
                    stats["chunks_no_masail_llm"] += 1
                    _mark_done(chunk_id)
                    done_ids.add(chunk_id)
                    print("  -> No masail (LLM)")
                    continue

                # ── Process each masala in the returned array ─────────────────
                new_this_chunk = 0
                for masala in result:

                    # Guard: every field access below uses str(x or "")
                    if not isinstance(masala, dict):
                        continue

                    stats["masail_raw_from_llm"] += 1

                    # Gate 1: must have >=2 schools with a hukm + >=1 support quote
                    valid, reason = is_valid_masala(masala)
                    if not valid:
                        stats["masail_rejected_invalid"] += 1
                        title_preview = str(masala.get("masala_ar") or "?")[:50]
                        print(f"  -> [REJECTED] {title_preview} | {reason}")
                        continue

                    title = str(masala.get("masala_ar") or "").strip()

                    # Gate 2: online deduplication against last 200 accepted records
                    if is_duplicate(title, extracted_records):
                        stats["masail_rejected_dup"] += 1
                        print(f"  -> [DUP] {title[:60]}")
                        continue

                    # Gate 3: support-span verification (None-safe)
                    masala = verify_support_spans(masala, chunk_text)
                    if masala["validated"]:
                        stats["verifier_passed"] += 1
                    else:
                        stats["verifier_failed"] += 1

                    # Attach metadata
                    masala_counter += 1
                    masala["id"]         = f"masala_{masala_counter:05d}"
                    masala["chapter"]    = chapter
                    masala["subchapter"] = subchapter
                    masala["source"]     = {
                        "primary":  f"الزحيلي جـ{volume} ص{page_range}",
                        "chunk_id": chunk_id,
                    }
                    masala["quality_score"] = quality_score(masala)

                    # ── WRITE TO DISK IMMEDIATELY ─────────────────────────────
                    # A crash after this line loses nothing for this record.
                    _append_record(masala)
                    extracted_records.append(masala)
                    new_this_chunk += 1
                    stats["masail_accepted"] += 1

                    v = "v+" if masala["validated"] else "v-"
                    print(f"  -> [#{masala_counter:05d}] q={masala['quality_score']:.1f} {v} | {title[:55]}")

                # Mark chunk done AFTER all its records are safely on disk
                _mark_done(chunk_id)
                done_ids.add(chunk_id)

                if new_this_chunk > 1:
                    print(f"  -> {new_this_chunk} masail extracted this chunk")

    except KeyboardInterrupt:
        print("\n[!] Interrupted — every accepted record was already written to disk.")
    except Exception as e:
        print(f"\n[CRITICAL] Unexpected crash: {e}")
        traceback.print_exc()
        print("[RECOVERY] Every accepted record was written immediately — no data lost.")

    # ── Rebuild top-N from the full in-memory list ─────────────────────────────
    top = _rebuild_top_n(extracted_records)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 52)
    print("EXTRACTION SUMMARY")
    print("=" * 52)
    for k, v in stats.items():
        print(f"  {k}: {v}")
    if extracted_records:
        scores = [r.get("quality_score", 0) for r in extracted_records]
        print(f"  avg_quality_score : {sum(scores) / len(scores):.2f}")
        print(f"  high_quality (>=10): {sum(1 for s in scores if s >= 10)}")
    print(f"\nFull    ({len(extracted_records):>5} records) -> {OUTPUT_FULL}")
    print(f"Top-{TOP_N}  ({len(top):>5} records) -> {OUTPUT_TOP}")


if __name__ == "__main__":
    main()
