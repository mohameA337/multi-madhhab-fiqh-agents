# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║            GEMINI LABELER — Multi-Madhhab Fiqh Extraction                  ║
║                                                                              ║
║  Extracts MasalaRecord objects from Zuhayli text chunks using Gemini 2.5 Pro║
║                                                                              ║
║  ►  STEP 1 — Put your Gemini API key below (line 24)                        ║
║     Get a free key at: https://aistudio.google.com                          ║
║                                                                              ║
║  ►  STEP 2 — Install dependencies (once):                                   ║
║     pip install google-genai orjson rich pydantic python-dotenv             ║
║                                                                              ║
║  ►  STEP 3 — Run:                                                            ║
║     # Test on 10 chunks (recommended first run):                             ║
║     python src/labeler_gemini.py --mode pilot --n 10                        ║
║                                                                              ║
║     # Label a single chunk by index:                                         ║
║     python src/labeler_gemini.py --mode single --index 120                  ║
║                                                                              ║
║     # Full bulk run (label everything):                                      ║
║     python src/labeler_gemini.py --mode bulk                                ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ┌─────────────────────────────────────────────────────────────────────────┐
# │  PUT YOUR API KEY HERE  ↓↓↓                                             │
# └─────────────────────────────────────────────────────────────────────────┘
GEMINI_API_KEY = ""   # ← paste your key between the quotes, e.g. "AIza..."
# ──────────────────────────────────────────────────────────────────────────
# If you prefer to keep the key in .env, leave the string above empty and
# set  GEMINI_API_KEY=your_key_here  in the .env file next to this script.
# ──────────────────────────────────────────────────────────────────────────

import argparse
import io
import json
import os
import re
import sys
import time
from pathlib import Path

# ── UTF-8 on Windows ──────────────────────────────────────────────────────
if sys.platform == "win32":
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── Try loading from .env if key not hardcoded above ──────────────────────
if not GEMINI_API_KEY:
    try:
        from dotenv import load_dotenv
        load_dotenv()
        GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    except ImportError:
        pass

try:
    import orjson
    def _json_loads(b): return orjson.loads(b)
    def _json_dumps(obj): return orjson.dumps(obj, option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS).decode()
except ImportError:
    def _json_loads(b): return json.loads(b)
    def _json_dumps(obj): return json.dumps(obj, ensure_ascii=False, indent=2)

try:
    from rich.console import Console
    from rich.syntax import Syntax
    from rich.table import Table
    console = Console(highlight=False)
    def rprint(*a, **kw): console.print(*a, **kw)
    def rprint_json(s): console.print(Syntax(s, "json", theme="monokai"))
except ImportError:
    def rprint(*a, **kw): print(*a)
    def rprint_json(s): print(s)

# ── Configuration ──────────────────────────────────────────────────────────
GEMINI_MODEL   = "gemini-2.5-pro"
TEMPERATURE    = 0.1
MAX_RETRIES    = 3
DELAY_BETWEEN  = 2.0   # seconds between API calls (free-tier safety)

CHUNKS_FILE    = Path("data/raw/zuhayli_chunks.jsonl")
OUT_DIR        = Path("data/extracted")

# ── Few-shot examples (hand-crafted, verified records) ────────────────────
# These are included inline so the script is fully self-contained.
# They show the model exactly what quality output looks like.

FEW_SHOT_EXAMPLES = """
=== مثال 1: مسألة الماء المستعمل ===
{
  "id": "masala_00001",
  "masala_ar": "ما حكم استعمال الماء المستعمل في الطهارة؟",
  "masala_en": "What is the ruling on using water that has already been used for ritual purification?",
  "chapter": "الطهارة",
  "subchapter": "أحكام المياه",
  "positions": {
    "hanafi": {
      "hukm": "الماء المستعمل طاهر غير مطهِّر، لا يجوز استخدامه لرفع الحدث ولا لإزالة النجاسة",
      "dalil": [{"type": "qiyas", "text": "قِيسَ على الماء المختلط بالطاهرات التي تسلب طهوريته، إذ لا يعقل اجتماع المُطَهِّر مع ما استُعمل في رفع حدث", "source": "بدائع الصنائع للكاساني"}],
      "istidlal": "الماء المستعمل انتقل إليه الحدث تقديراً فصار مانعاً من التطهير به",
      "conditions": ["أن يكون الاستعمال في طهارة شرعية كالوضوء والغسل"],
      "position_status": "established"
    },
    "maliki": {
      "hukm": "الماء المستعمل طاهر مطهِّر، يجوز التطهر به مطلقاً",
      "dalil": [{"type": "sunnah", "text": "أَنَّ النَّبِيَّ صَلَّى اللَّهُ عَلَيْهِ وَسَلَّمَ كَانَ يَغْتَسِلُ هُوَ وَعَائِشَةُ مِنْ إِنَاءٍ وَاحِدٍ", "source": "صحيح البخاري، كتاب الغسل"}],
      "istidlal": "الأصل في الماء الطهورية ولا يخرج عنها إلا بدليل صريح",
      "conditions": [],
      "position_status": "established"
    },
    "shafii": {
      "hukm": "الماء المستعمل في رفع الحدث طاهر غير مطهِّر",
      "dalil": [{"type": "qiyas", "text": "انتقال صفة الحدث إلى الماء قياساً على انتقال النجاسة إلى ما يلاقيها", "source": "المجموع للنووي"}],
      "istidlal": "الماء المستعمل في عبادة التطهير يأخذ حكم المستعمَل فيه فيصير دون درجة الطهور",
      "conditions": ["أن يكون الاستعمال في طهارة مفروضة أو مسنونة"],
      "position_status": "established"
    },
    "hanbali": {
      "hukm": "الماء المستعمل طاهر غير مطهِّر",
      "dalil": [{"type": "qiyas", "text": "لأن الطهارة قد استُعملت فيه فأشبه ما استُهلك في العبادة", "source": "المغني لابن قدامة"}],
      "istidlal": "الاستعمال في الطهارة الواجبة يُخرج الماء من كونه طهوراً إلى كونه طاهراً فقط",
      "conditions": [],
      "position_status": "established"
    }
  },
  "ikhtilaf_root": "الخلاف مبني على مسألة أصولية: هل رفع الحدث يوجب انتقاله إلى الماء؟",
  "source": {"primary": "الزحيلي جـ1 ص136-148"},
  "validated": false,
  "validation_notes": null
}

=== مثال 2: مسألة قراءة الفاتحة للمأموم ===
{
  "id": "masala_00002",
  "masala_ar": "ما حكم قراءة الفاتحة للمأموم خلف الإمام في الصلاة الجهرية؟",
  "masala_en": "Is it obligatory for the follower to recite al-Fatiha behind the imam in audible prayers?",
  "chapter": "الصلاة",
  "subchapter": "القراءة في الصلاة",
  "positions": {
    "hanafi": {
      "hukm": "لا تجب قراءة الفاتحة على المأموم خلف الإمام في الجهرية، بل يُكره له القراءة",
      "dalil": [{"type": "quran", "text": "وَإِذَا قُرِئَ الْقُرْآنُ فَاسْتَمِعُوا لَهُ وَأَنصِتُوا لَعَلَّكُمْ تُرْحَمُونَ", "source": "الأعراف: 204"}],
      "istidlal": "الآية أوجبت الإنصات عند قراءة القرآن، والإمام يتحمل القراءة عن المأموم",
      "conditions": [],
      "position_status": "established"
    },
    "maliki": {
      "hukm": "لا تجب قراءة الفاتحة على المأموم في الجهرية، ويُستحب له الإنصات",
      "dalil": [{"type": "sunnah", "text": "وَإِذَا قَرَأَ فَأَنْصِتُوا", "source": "صحيح مسلم"}],
      "istidlal": "في الجهرية وظيفة المأموم الاستماع والاقتداء",
      "conditions": [],
      "position_status": "established"
    },
    "shafii": {
      "hukm": "تجب قراءة الفاتحة على كل مصلٍّ إماماً كان أو مأموماً أو منفرداً",
      "dalil": [{"type": "sunnah", "text": "لَا صَلَاةَ لِمَنْ لَمْ يَقْرَأْ بِفَاتِحَةِ الْكِتَابِ", "source": "صحيح البخاري ومسلم"}],
      "istidlal": "الحديث نص صريح في نفي صحة الصلاة بدون الفاتحة وهو عام يشمل المأموم",
      "conditions": ["للمأموم أن يقرأها في سكتات الإمام"],
      "position_status": "established"
    },
    "hanbali": {
      "hukm": "تجب قراءة الفاتحة في السرية. أما الجهرية ففيها روايتان، الأشهر أنه لا يقرأ",
      "dalil": [{"type": "sunnah", "text": "لَا صَلَاةَ لِمَنْ لَمْ يَقْرَأْ بِفَاتِحَةِ الْكِتَابِ", "source": "صحيح البخاري"}],
      "istidlal": "يُجمع بين حديثي الفاتحة والإنصات: يقرأها في السرية ويُنصت في الجهرية",
      "conditions": [],
      "position_status": "disputed_within_school"
    }
  },
  "ikhtilaf_root": "الخلاف ناشئ عن تعارض ظاهري بين حديث 'لا صلاة لمن لم يقرأ بالفاتحة' وحديث 'إذا قرأ فأنصتوا'",
  "source": {"primary": "الزحيلي جـ1 ص778-795"},
  "validated": false,
  "validation_notes": null
}
"""

# ── JSON schema template shown in every prompt ────────────────────────────
SCHEMA_TEMPLATE = """{
  "id": "masala_XXXXX",
  "masala_ar": "<صياغة المسألة الفقهية بصيغة سؤال>",
  "masala_en": "<ترجمة اختيارية أو null>",
  "chapter": "<الباب الفقهي مثل الطهارة أو الصلاة>",
  "subchapter": "<الفصل الفرعي أو null>",
  "positions": {
    "hanafi": {
      "hukm": "<الحكم>",
      "dalil": [{"type": "quran|sunnah|ijma|qiyas|istihsan|istishab|maslaha|urf|other", "text": "<نص الدليل>", "source": "<المصدر أو null>"}],
      "istidlal": "<وجه الاستدلال>",
      "conditions": ["<شرط1>"],
      "position_status": "established|disputed_within_school|no_clear_position|inferred_by_analogy"
    },
    "maliki":  { "...مثل الحنفي..." },
    "shafii":  { "...مثل الحنفي..." },
    "hanbali": { "...مثل الحنفي..." }
  },
  "ikhtilaf_root": "<سبب الخلاف الأصولي أو null>",
  "source": {"primary": "<المصدر المُزوَّد>"},
  "validated": false,
  "validation_notes": null
}"""


def build_prompt(chunk: dict) -> str:
    """Build the full Arabic extraction prompt for a single text chunk."""
    vol = chunk.get("volume", "?")
    pgs = chunk.get("page_range", chunk.get("position_in_book", "?"))
    src = f"الزحيلي جـ{vol} ص{pgs}"
    text = chunk.get("text", "")

    return f"""أنت عالم فقيه ومتخصص في الفقه الإسلامي المقارن، كما أنك مساعد متقن لاستخراج البيانات المنظمة من النصوص العربية.

أنت تعمل على كتاب "الفقه الإسلامي وأدلته" للشيخ وهبة الزحيلي رحمه الله، وهو موسوعة فقهية مقارنة تعرض آراء المذاهب الأربعة (الحنفي، المالكي، الشافعي، الحنبلي) مع أدلتها.

══════════════════════════════════════
                مهمتك
══════════════════════════════════════

اقرأ المقطع النصي أدناه بعناية، ثم قرر:

▶ إذا كان المقطع يحتوي على مسألة فقهية مكتملة أو شبه مكتملة:
  — أي يذكر حكم مذهب واحد على الأقل مع دليله أو استدلاله —
  استخرج المسألة وأعدها بصيغة JSON دقيقة.

▶ إذا كان المقطع لا يحتوي على مسألة:
  — مقدمة، تعريف لغوي، ترجمة راوٍ، آية بلا فقه، إلخ —
  أعد فقط الكلمة:  null

══════════════════════════════════════
        قواعد صارمة لا استثناء فيها
══════════════════════════════════════

1. لا تخترع ولا تُكمل: لا تضف حكماً أو دليلاً أو استدلالاً لا يوجد صراحةً في النص.
2. موقف غير مذكور = no_clear_position:
   إذا لم يذكر النص موقف مذهب معين، اضبط:
   "position_status": "no_clear_position"  و  "hukm": ""  و  "istidlal": ""
3. مسألة واحدة فقط: استخرج المسألة الأكثر اكتمالاً في المقطع فقط.
4. JSON صرف: أعد JSON صالح فقط، بلا نص توضيحي قبله أو بعده، وبلا شرح.
5. لا markdown: لا تضع ``` أو أي علامات تنسيق حول الJSON.
6. اجعل id = "masala_XXXXX" (سيُعيَّن لاحقاً تلقائياً).
7. source.primary = "{src}" (المصدر مُزوَّد لك — استخدمه كما هو).
8. الأدلة بالعربية: نص الدليل (text) يجب أن يكون عربياً مقتبساً من النص قدر الإمكان.
9. نوع الدليل (type): اختر من القائمة المحددة: quran، sunnah، ijma، qiyas، istihsan، istishab، maslaha، urf، other.

══════════════════════════════════════
          هيكل JSON المطلوب
══════════════════════════════════════

{SCHEMA_TEMPLATE}

══════════════════════════════════════
    أمثلة على مخرجات صحيحة ومتقنة
══════════════════════════════════════

{FEW_SHOT_EXAMPLES}

══════════════════════════════════════
        المقطع النصي للاستخراج
══════════════════════════════════════

المصدر: {src}

{text}

══════════════════════════════════════

أعد JSON فقط، أو أعد الكلمة null إذا لم تجد مسألة. لا تكتب أي شيء آخر:"""


# ── Response parsing ──────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_NULL_RE   = re.compile(r"^\s*null\s*$", re.IGNORECASE)
_SCHOOLS   = {"hanafi", "maliki", "shafii", "hanbali"}

_EMPTY_POSITION = {
    "hukm": "", "dalil": [], "istidlal": "",
    "conditions": [], "position_status": "no_clear_position",
}


def parse_response(raw: str, chunk_index: int) -> dict | None:
    """Parse model response → validated dict or None."""
    raw = raw.strip()

    if _NULL_RE.match(raw):
        return None

    # Strip markdown fences if present
    m = _FENCE_RE.search(raw)
    if m:
        raw = m.group(1).strip()

    if _NULL_RE.match(raw):
        return None

    # Parse JSON
    data = None
    try:
        data = _json_loads(raw)
    except Exception:
        obj_match = re.search(r"\{[\s\S]+\}", raw)
        if obj_match:
            try:
                data = _json_loads(obj_match.group())
            except Exception:
                pass

    if data is None:
        return None

    # Assign ID
    if data.get("id") in (None, "masala_XXXXX", ""):
        data["id"] = f"masala_{chunk_index:05d}"

    # Ensure all four schools exist
    if "positions" not in data or not isinstance(data["positions"], dict):
        data["positions"] = {}
    for school in _SCHOOLS:
        if school not in data["positions"]:
            data["positions"][school] = dict(_EMPTY_POSITION)

    # Basic Pydantic validation (optional — skip if not installed)
    try:
        from pydantic import ValidationError
        from src.schema import MasalaRecord
        MasalaRecord.model_validate(data)
    except ImportError:
        pass
    except Exception as exc:
        rprint(f"[yellow]تحذير تحقق: {exc}[/yellow]")
        # Still return the data — it may be usable

    return data


# ── Gemini API call ───────────────────────────────────────────────────────

def call_gemini(prompt: str) -> tuple[str, int, int]:
    """Call Gemini API. Returns (text, input_tokens, output_tokens)."""
    key = GEMINI_API_KEY
    if not key:
        print("\n" + "="*60)
        print("  ERROR: GEMINI_API_KEY is empty.")
        print("  Open this file and set GEMINI_API_KEY = 'your-key'")
        print("  on line 24, then re-run.")
        print("="*60 + "\n")
        sys.exit(1)

    # Try new google-genai SDK first
    try:
        from google import genai as gai
        client = gai.Client(api_key=key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"temperature": TEMPERATURE, "max_output_tokens": 3000},
        )
        text    = response.text or ""
        in_tok  = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        out_tok = getattr(response.usage_metadata, "candidates_token_count", 0) or 0
        return text, in_tok, out_tok
    except ImportError:
        pass

    # Fallback: older google-generativeai SDK
    try:
        import google.generativeai as genai_old
        genai_old.configure(api_key=key)
        model = genai_old.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(
            prompt,
            generation_config={"temperature": TEMPERATURE, "max_output_tokens": 3000},
        )
        text    = response.text or ""
        in_tok  = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        out_tok = getattr(response.usage_metadata, "candidates_token_count", 0) or 0
        return text, in_tok, out_tok
    except ImportError:
        pass

    print("ERROR: Neither 'google-genai' nor 'google-generativeai' is installed.")
    print("Run:  pip install google-genai")
    sys.exit(1)


def label_one_chunk(chunk: dict, verbose: bool = True) -> dict | None:
    """Label a single chunk. Returns extracted record dict or None."""
    prompt = build_prompt(chunk)
    ci = chunk.get("chunk_index", 0)

    for attempt in range(MAX_RETRIES):
        try:
            text, in_tok, out_tok = call_gemini(prompt)
            if verbose:
                rprint(f"  [dim]رموز: {in_tok} دخل / {out_tok} خرج[/dim]")
            return parse_response(text, ci), in_tok, out_tok
        except Exception as exc:
            if attempt < MAX_RETRIES - 1:
                rprint(f"  [yellow]محاولة {attempt+1} فشلت: {exc} — إعادة بعد 5 ثوانٍ[/yellow]")
                time.sleep(5)
            else:
                rprint(f"  [red]فشل نهائي: {exc}[/red]")
                return None, 0, 0

    return None, 0, 0


def load_chunks(chunks_file: Path) -> list[dict]:
    lines = chunks_file.read_bytes().splitlines()
    chunks = []
    for i, line in enumerate(lines):
        if line.strip():
            try:
                c = _json_loads(line)
                if "chunk_index" not in c:
                    c["chunk_index"] = i
                chunks.append(c)
            except Exception:
                pass
    return chunks


# ── Modes ─────────────────────────────────────────────────────────────────

def mode_single(args):
    """Label one chunk by index and print the result."""
    chunks = load_chunks(CHUNKS_FILE)
    idx = args.index
    if idx >= len(chunks):
        print(f"Error: index {idx} is out of range (file has {len(chunks)} chunks)")
        sys.exit(1)

    chunk = chunks[idx]
    rprint(f"\n[bold cyan]جزء رقم {idx}[/bold cyan]  |  مجلد {chunk.get('volume','?')}  |  ص {chunk.get('page_range','?')}")
    rprint(f"[dim]{chunk.get('text','')[:300]}...[/dim]\n")

    record, in_tok, out_tok = label_one_chunk(chunk, verbose=True)

    if record:
        rprint("[bold green]✓ مسألة مستخرجة:[/bold green]")
        rprint_json(_json_dumps(record))
    else:
        rprint("[yellow]⊘ لا توجد مسألة مكتملة في هذا الجزء[/yellow]")


def mode_pilot(args):
    """Run on N evenly-spaced chunks, show summary, cost estimate, and compare vs Qwen."""
    chunks = load_chunks(CHUNKS_FILE)
    n = min(args.n, len(chunks))
    start = getattr(args, "start", 50)

    step = max(1, (len(chunks) - start) // n)
    indices = [start + i * step for i in range(n)]
    indices = [i for i in indices if i < len(chunks)]
    pilot_chunks = [chunks[i] for i in indices]

    out_dir = OUT_DIR / "pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Check for existing Qwen results on these same chunks ──────────────
    qwen_files = {int(f.stem.split("_")[1]): f
                  for f in out_dir.glob("chunk_*_qwen.json")}
    qwen_indices = set(qwen_files.keys())
    overlap = [ci for ci in indices if ci in qwen_indices]

    rprint(f"\n[bold cyan]الاختبار التجريبي — Gemini 2.5 Pro[/bold cyan]  ({len(pilot_chunks)} جزء)")
    rprint(f"الأجزاء: {indices}")
    if overlap:
        rprint(f"[green]✓ يوجد نتائج Qwen3 لـ {len(overlap)} جزء — سيتم المقارنة تلقائياً بعد الانتهاء[/green]")
    else:
        rprint("[dim]لا توجد نتائج Qwen3 بعد — شغّل labeler_qwen.py --mode pilot أولاً للمقارنة[/dim]")
    rprint()

    extracted = 0
    total_in = total_out = 0
    gemini_results: dict[int, dict | None] = {}

    for chunk in pilot_chunks:
        ci = chunk.get("chunk_index", 0)
        rprint(f"[bold]جزء {ci}[/bold]  مجلد {chunk.get('volume','?')}  ص {chunk.get('page_range','?')}")

        record, in_tok, out_tok = label_one_chunk(chunk, verbose=True)
        total_in  += in_tok
        total_out += out_tok
        gemini_results[ci] = record

        if record:
            extracted += 1
            rprint(f"  [green]✓ مسألة:[/green] {record.get('masala_ar','')[:70]}")
            out_file = out_dir / f"chunk_{ci:04d}_gemini.json"
            out_file.write_bytes(
                _json_dumps({"chunk_index": ci, "record": record}).encode("utf-8")
            )
        else:
            rprint("  [yellow]⊘ null — لا مسألة مكتملة[/yellow]")

        time.sleep(DELAY_BETWEEN)
        rprint()

    # ── Summary ───────────────────────────────────────────────────────────
    rprint("\n[bold]═══ ملخص Gemini ═══[/bold]")
    rprint(f"  مستخرج:         {extracted} / {len(pilot_chunks)}")
    rprint(f"  معدل الاستخراج: {100*extracted//len(pilot_chunks)}%")
    rprint(f"  رموز الدخل:     {total_in:,}")
    rprint(f"  رموز الخرج:     {total_out:,}")

    if total_in:
        cost_pilot    = (total_in / 1e6 * 1.25) + (total_out / 1e6 * 10.0)
        cost_full_est = cost_pilot * (len(chunks) / len(pilot_chunks))
        rprint(f"  تكلفة هذا الاختبار:    ${cost_pilot:.3f}")
        rprint(f"  تكلفة الكامل (تقدير):  ${cost_full_est:.1f}")
        if cost_full_est > 20:
            rprint("[yellow]⚠ التكلفة المتوقعة أعلى من $20. راجع طول المقاطع.[/yellow]")
        else:
            rprint("[green]✓ التكلفة معقولة للتشغيل الكامل.[/green]")

    # ── Comparison vs Qwen ────────────────────────────────────────────────
    if overlap:
        rprint(f"\n[bold]═══ مقارنة Gemini vs Qwen3 (على {len(overlap)} جزء مشترك) ═══[/bold]")
        agreements = exact_matches = 0
        for ci in overlap:
            q_data = _json_loads(qwen_files[ci].read_bytes())
            q_rec = q_data.get("record")
            g_rec = gemini_results.get(ci)

            both_null   = (g_rec is None) and (q_rec is None)
            both_found  = (g_rec is not None) and (q_rec is not None)

            if both_null or both_found:
                agreements += 1

            # Deeper check: same hukm for hanafi (canary field)
            if both_found:
                g_hukm = g_rec.get("positions", {}).get("hanafi", {}).get("hukm", "")
                q_hukm = q_rec.get("positions", {}).get("hanafi", {}).get("hukm", "")
                # Same if the first 15 chars overlap (paraphrase tolerance)
                if g_hukm[:15] and q_hukm[:15] and g_hukm[:15] == q_hukm[:15]:
                    exact_matches += 1

            status = "[green]اتفاق[/green]" if (both_null or both_found) else "[red]اختلاف[/red]"
            g_label = g_rec.get("masala_ar", "null")[:50] if g_rec else "null"
            q_label = q_rec.get("masala_ar", "null")[:50] if q_rec else "null"
            rprint(f"  جزء {ci:04d}: {status}")
            rprint(f"    Gemini → {g_label}")
            rprint(f"    Qwen3  → {q_label}")

        agreement_rate = agreements / len(overlap)
        rprint(f"\n[bold]نسبة الاتفاق:[/bold] {agreements}/{len(overlap)} ({int(100*agreement_rate)}%)")

        if agreement_rate >= 0.85:
            rprint("[bold green]✓ اتفاق ≥ 85% — Qwen3 كافٍ للاستخراج الكامل (مجاناً!)[/bold green]")
            rprint("  القرار: استخدم  python src/labeler_qwen.py --mode bulk")
        else:
            rprint("[bold yellow]⚠ اتفاق < 85% — استخدم Gemini للاستخراج الكامل[/bold yellow]")
            rprint("  القرار: استخدم  python src/labeler_gemini.py --mode bulk")
    else:
        rprint(f"\n[dim]للمقارنة مع Qwen3: شغّل  python src/labeler_qwen.py --mode pilot --n {args.n}  أولاً[/dim]")

    rprint(f"\nالملفات محفوظة في: {out_dir}")


def mode_bulk(args):
    """Label the entire chunks file, with auto-resume support."""
    chunks = load_chunks(CHUNKS_FILE)
    start_from = getattr(args, "start_from", 0)
    limit      = getattr(args, "limit", 0)

    out_file = OUT_DIR / getattr(args, "out", "gemini_extracted.jsonl")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Resume: find already-processed chunk indices
    done: set[int] = set()
    if out_file.exists():
        for line in out_file.read_bytes().splitlines():
            try:
                r = _json_loads(line)
                done.add(r.get("_chunk_index", -1))
            except Exception:
                pass
        if done:
            rprint(f"[dim]استئناف: {len(done)} جزء معالج مسبقاً[/dim]")

    n_extracted = n_null = n_error = 0
    total_in = total_out = 0

    with open(out_file, "ab") as f:
        for idx, chunk in enumerate(chunks):
            if idx < start_from:
                continue
            if limit and idx >= start_from + limit:
                break
            if idx in done:
                continue

            try:
                record, in_tok, out_tok = label_one_chunk(chunk, verbose=False)
                total_in  += in_tok
                total_out += out_tok

                if record:
                    row = record.copy()
                    row["_chunk_index"] = idx
                    f.write(_json_dumps(row).encode("utf-8").replace(b"\n", b" ") + b"\n")
                    f.flush()
                    n_extracted += 1
                    rprint(f"[green]{idx:4d}[/green] ✓ {record.get('masala_ar','')[:65]}")
                else:
                    # Write marker to skip on resume
                    f.write(_json_dumps({"_chunk_index": idx, "_result": "null"}).encode("utf-8").replace(b"\n", b" ") + b"\n")
                    f.flush()
                    n_null += 1
                    rprint(f"[dim]{idx:4d}[/dim] ⊘ null")

            except Exception as exc:
                n_error += 1
                rprint(f"[red]{idx:4d}[/red] ✗ {exc}")

            time.sleep(DELAY_BETWEEN)

    rprint(f"\n[bold]══ اكتمل الاستخراج ══[/bold]")
    rprint(f"  مستخرج: {n_extracted}  |  null: {n_null}  |  خطأ: {n_error}")
    rprint(f"  رموز:   {total_in:,} دخل / {total_out:,} خرج")
    if total_in:
        cost = (total_in / 1e6 * 1.25) + (total_out / 1e6 * 10.0)
        rprint(f"  التكلفة: ${cost:.2f}")
    rprint(f"\nالملف: {out_file}")


# ── Entry point ───────────────────────────────────────────────────────────

def main():
    global CHUNKS_FILE
    default_chunks = str(CHUNKS_FILE)

    parser = argparse.ArgumentParser(
        description="Gemini 2.5 Pro Fiqh Labeler",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
أمثلة على الاستخدام:
  python src/labeler_gemini.py --mode pilot --n 10
  python src/labeler_gemini.py --mode single --index 120
  python src/labeler_gemini.py --mode bulk
  python src/labeler_gemini.py --mode bulk --start-from 500
  python src/labeler_gemini.py --mode bulk --limit 100
        """,
    )
    parser.add_argument(
        "--mode", choices=["pilot", "single", "bulk"],
        default="pilot",
        help="pilot: test on N chunks | single: label one chunk | bulk: label all",
    )
    parser.add_argument("--n",    type=int, default=10,  help="عدد الأجزاء في وضع pilot")
    parser.add_argument("--start",type=int, default=50,  help="رقم الجزء الأول في pilot (تخطي المقدمات)")
    parser.add_argument("--index",type=int, default=0,   help="رقم الجزء في وضع single")
    parser.add_argument("--start-from", type=int, default=0,   dest="start_from", help="استأنف من هذا الرقم في bulk")
    parser.add_argument("--limit",       type=int, default=0,   help="أقصى عدد أجزاء في bulk (0 = كل شيء)")
    parser.add_argument("--out",  default="gemini_extracted.jsonl", help="اسم ملف الإخراج في bulk")
    parser.add_argument(
        "--chunks-file", default=default_chunks,
        help=f"ملف الأجزاء (default: {default_chunks})"
    )
    args = parser.parse_args()

    CHUNKS_FILE = Path(args.chunks_file)

    if not CHUNKS_FILE.exists():
        print(f"Error: chunks file not found: {CHUNKS_FILE}")
        sys.exit(1)

    if args.mode == "pilot":
        mode_pilot(args)
    elif args.mode == "single":
        mode_single(args)
    elif args.mode == "bulk":
        mode_bulk(args)


if __name__ == "__main__":
    main()
