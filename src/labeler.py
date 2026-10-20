# -*- coding: utf-8 -*-
"""
src/labeler.py — Extract MasalaRecord objects from Zuhayli text chunks.

Two model backends:
  --model gemini   → Gemini 2.5 Pro via google-genai SDK  (GEMINI_API_KEY)
  --model qwen3    → Qwen3-235B via OpenRouter             (OPENROUTER_API_KEY)

Usage:
    # Pilot: test both models on 10 sample chunks and compare
    python -m src.labeler pilot --n 10

    # Label a single chunk (by chunk_index in zuhayli_chunks.jsonl)
    python -m src.labeler label --chunk-index 120

    # Bulk: label entire dataset with chosen model
    python -m src.labeler run --model gemini --out data/extracted/gemini_run1.jsonl

    # Bulk with Qwen3 (free tier, slower)
    python -m src.labeler run --model qwen3  --out data/extracted/qwen3_run1.jsonl
"""

from __future__ import annotations

import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import click
import httpx
import orjson
from dotenv import load_dotenv
from pydantic import ValidationError
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table

from src.schema import MasalaRecord

# ── UTF-8 on Windows ──────────────────────────────────────────────────────────
if sys.platform == "win32":
    if hasattr(sys.stdout, "buffer") and not isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "buffer") and not isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

load_dotenv()
console = Console(highlight=False)

# ── Paths ─────────────────────────────────────────────────────────────────────
CHUNKS_FILE   = Path("data/raw/zuhayli_chunks.jsonl")
EXTRACTED_DIR = Path("data/extracted")
SAMPLES_FILE  = Path("data/master/sample_records.jsonl")

# ── Model config ──────────────────────────────────────────────────────────────
GEMINI_MODEL     = "gemini-2.5-pro"
QWEN3_MODEL      = "qwen/qwen3-235b-a22b:free"   # free tier on OpenRouter
OPENROUTER_URL   = "https://openrouter.ai/api/v1/chat/completions"
TEMPERATURE      = 0.1   # low for deterministic JSON extraction
MAX_RETRIES      = 2


# ── Prompt construction ───────────────────────────────────────────────────────

_SCHEMA_TEMPLATE = """{
  "id": "masala_XXXXX",
  "masala_ar": "<صياغة المسألة الفقهية بصيغة سؤال>",
  "masala_en": "<ترجمة اختيارية أو null>",
  "chapter": "<الباب الفقهي مثل الطهارة أو الصلاة>",
  "subchapter": "<الفصل الفرعي أو null>",
  "positions": {
    "hanafi":  {"hukm": "...", "dalil": [{"type": "quran|sunnah|ijma|qiyas|...", "text": "...", "source": "..."}], "istidlal": "...", "conditions": [], "position_status": "established|disputed_within_school|no_clear_position|inferred_by_analogy"},
    "maliki":  {"hukm": "...", "dalil": [...], "istidlal": "...", "conditions": [], "position_status": "..."},
    "shafii":  {"hukm": "...", "dalil": [...], "istidlal": "...", "conditions": [], "position_status": "..."},
    "hanbali": {"hukm": "...", "dalil": [...], "istidlal": "...", "conditions": [], "position_status": "..."}
  },
  "ikhtilaf_root": "<سبب الخلاف الأصولي أو null>",
  "source": {"primary": "الزحيلي جـ X ص Y"},
  "validated": false,
  "validation_notes": null
}"""

def _load_fewshot_examples() -> str:
    """Load the 3 hand-crafted sample records as few-shot examples."""
    if not SAMPLES_FILE.exists():
        return ""
    examples = []
    lines = SAMPLES_FILE.read_bytes().splitlines()
    for line in lines:
        if line.strip():
            try:
                r = orjson.loads(line)
                # Compact but readable
                examples.append(orjson.dumps(r, option=orjson.OPT_INDENT_2).decode())
            except Exception:
                pass
    return "\n\n---\n\n".join(examples)


def build_prompt(chunk: dict) -> str:
    """Build the full extraction prompt for a single chunk."""
    fewshot = _load_fewshot_examples()
    vol  = chunk.get("volume", "?")
    pgs  = chunk.get("page_range", "?")
    src  = f"الزحيلي جـ{vol} ص{pgs}"
    text = chunk.get("text", "")

    fewshot_section = ""
    if fewshot:
        fewshot_section = f"""
## أمثلة على المخرجات المطلوبة

فيما يلي ثلاثة أمثلة على السجلات المستخرجة بشكل صحيح. استعملها مرجعاً للصيغة والمستوى المطلوب:

{fewshot}

---
"""

    return f"""أنت عالم متخصص في الفقه الإسلامي المقارن ومساعد استخراج بيانات. تعمل على كتاب "الفقه الإسلامي وأدلته" للزحيلي.

## مهمتك

اقرأ المقطع النصي أدناه وقرر:

**إذا كان المقطع يحتوي على مسألة فقهية مكتملة** — أي يذكر حكم المسألة مع دليله واستدلاله لمذهب واحد على الأقل من المذاهب الأربعة — فاستخرج المسألة الأكثر اكتمالاً وأعدها بصيغة JSON وفق الهيكل أدناه.

**إذا كان المقطع لا يحتوي على مسألة مكتملة** (مقدمة، تعريفات، نقاش أصولي بحت، إلخ) — أعد فقط الكلمة:
null

## قواعد صارمة

1. **لا تخترع** حكماً أو دليلاً أو استدلالاً غير موجود في النص.
2. إذا لم يذكر النص موقف مذهب معين، اضبط: `"position_status": "no_clear_position"` واجعل `hukm` و`istidlal` فارغَين (`""`).
3. استخرج مسألة **واحدة فقط** — الأكثر اكتمالاً في المقطع.
4. أعد **JSON فقط** بدون أي نص توضيحي أو markdown.
5. تأكد أن المخرج JSON صالح قابل للتحليل.
6. اجعل `id` = `"masala_XXXXX"` (سيُعيَّن لاحقاً).
7. اجعل `source.primary` = `"{src}"`.

## هيكل JSON المطلوب

{_SCHEMA_TEMPLATE}
{fewshot_section}
## المقطع النصي للاستخراج

المصدر: {src}

```
{text}
```

أعد JSON فقط أو null:"""


# ── Response parsing ──────────────────────────────────────────────────────────

_JSON_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_LEADING_NULL = re.compile(r"^\s*null\s*$", re.IGNORECASE)


def _extract_json_from_response(raw: str) -> dict | None:
    """Strip markdown fences, detect null, parse JSON."""
    raw = raw.strip()

    # Model said no masala
    if _LEADING_NULL.match(raw):
        return None

    # Strip ```json ... ``` fences if present
    fence_match = _JSON_FENCE.search(raw)
    if fence_match:
        raw = fence_match.group(1).strip()

    # If still starts with "null" after stripping, it's null
    if _LEADING_NULL.match(raw):
        return None

    try:
        return orjson.loads(raw)
    except Exception:
        # Last resort: find the first { ... } block
        m = re.search(r"\{[\s\S]+\}", raw)
        if m:
            try:
                return orjson.loads(m.group())
            except Exception:
                pass
    return None   # unparseable


def parse_response(raw: str, chunk_index: int) -> MasalaRecord | None:
    """Parse model response string into a validated MasalaRecord or None."""
    data = _extract_json_from_response(raw)
    if data is None:
        return None

    # Inject chunk_index into id if it's still the placeholder
    if data.get("id") in (None, "masala_XXXXX", ""):
        data["id"] = f"masala_{chunk_index:05d}"

    # Ensure all four schools present (model sometimes omits one)
    schools = {"hanafi", "maliki", "shafii", "hanbali"}
    if "positions" not in data:
        return None
    for school in schools:
        if school not in data["positions"]:
            data["positions"][school] = {
                "hukm": "", "dalil": [], "istidlal": "",
                "conditions": [], "position_status": "no_clear_position",
            }

    try:
        return MasalaRecord.model_validate(data)
    except ValidationError as exc:
        console.print(f"[yellow]تحذير: فشل التحقق من السجل: {exc}[/yellow]")
        return None


# ── Backend: Gemini ───────────────────────────────────────────────────────────

def call_gemini(prompt: str) -> tuple[str | None, int, int]:
    """Call Gemini API. Returns (raw_text, input_tokens, output_tokens)."""
    import os
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY غير مضبوط في .env")

    try:
        # Try new google-genai SDK (v1+)
        from google import genai as google_genai
        client = google_genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"temperature": TEMPERATURE, "max_output_tokens": 2048},
        )
        text = response.text or ""
        in_tok  = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        out_tok = getattr(response.usage_metadata, "candidates_token_count", 0) or 0
        return text, in_tok, out_tok

    except ImportError:
        pass

    try:
        # Fallback: older google-generativeai SDK
        import google.generativeai as genai_old
        genai_old.configure(api_key=api_key)
        model = genai_old.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(
            prompt,
            generation_config={"temperature": TEMPERATURE, "max_output_tokens": 2048},
        )
        text = response.text or ""
        in_tok  = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        out_tok = getattr(response.usage_metadata, "candidates_token_count", 0) or 0
        return text, in_tok, out_tok

    except ImportError:
        raise EnvironmentError(
            "لم يُعثر على حزمة google-genai أو google-generativeai.\n"
            "ثبّتها بـ:  pip install google-genai"
        )


# ── Backend: Qwen3 via OpenRouter ─────────────────────────────────────────────

def call_qwen3(prompt: str) -> tuple[str | None, int, int]:
    """Call Qwen3 via OpenRouter (OpenAI-compatible API).
    Returns (raw_text, input_tokens, output_tokens).
    """
    import os
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENROUTER_API_KEY غير مضبوط في .env")

    payload = {
        "model": QWEN3_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "max_tokens": 2048,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/multi-madhhab-fiqh",
    }

    resp = httpx.post(OPENROUTER_URL, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    text    = data["choices"][0]["message"]["content"] or ""
    usage   = data.get("usage", {})
    in_tok  = usage.get("prompt_tokens", 0)
    out_tok = usage.get("completion_tokens", 0)
    return text, in_tok, out_tok


# ── Core labeling function ────────────────────────────────────────────────────

def label_chunk(
    chunk: dict,
    model: str,
) -> tuple[MasalaRecord | None, str, int, int]:
    """Label one chunk. Returns (record_or_none, raw_response, in_tok, out_tok)."""
    prompt = build_prompt(chunk)
    chunk_index = chunk.get("chunk_index", 0)

    for attempt in range(MAX_RETRIES):
        try:
            if model == "gemini":
                raw, in_tok, out_tok = call_gemini(prompt)
            elif model == "qwen3":
                raw, in_tok, out_tok = call_qwen3(prompt)
            else:
                raise ValueError(f"نموذج غير معروف: {model}")

            record = parse_response(raw, chunk_index)
            return record, raw, in_tok, out_tok

        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429 and attempt < MAX_RETRIES - 1:
                console.print("[yellow]تحديد المعدل (429) — انتظار 10 ثوانٍ...[/yellow]")
                time.sleep(10)
            else:
                raise
        except Exception as exc:
            if attempt < MAX_RETRIES - 1:
                console.print(f"[yellow]محاولة {attempt+1} فشلت: {exc} — إعادة...[/yellow]")
                time.sleep(3)
            else:
                raise

    return None, "", 0, 0


# ── CLI ───────────────────────────────────────────────────────────────────────

@click.group()
def cli():
    """استخراج المسائل الفقهية من أجزاء النص باستخدام نماذج LLM."""


@cli.command("label")
@click.option("--chunk-index", type=int, required=True, help="رقم الجزء في ملف JSONL")
@click.option(
    "--model",
    type=click.Choice(["gemini", "qwen3"], case_sensitive=False),
    default="gemini",
    show_default=True,
)
@click.option(
    "--chunks-file", type=click.Path(path_type=Path),
    default=CHUNKS_FILE, show_default=True,
)
def label_cmd(chunk_index: int, model: str, chunks_file: Path):
    """استخرج مسألة من جزء واحد واطبع النتيجة."""
    lines = Path(chunks_file).read_bytes().splitlines()
    if chunk_index >= len(lines):
        console.print(f"[red]رقم الجزء {chunk_index} خارج النطاق ({len(lines)} جزء)[/red]")
        sys.exit(1)

    chunk = orjson.loads(lines[chunk_index])
    console.print(f"\n[bold]جزء {chunk_index} | مجلد {chunk['volume']} | ص {chunk['page_range']}[/bold]")
    console.print(f"[dim]{chunk['text'][:200]}...[/dim]\n")

    record, raw, in_tok, out_tok = label_chunk(chunk, model)

    console.print(f"[dim]رموز: {in_tok} دخل / {out_tok} خرج[/dim]")
    if record:
        console.print("[green]✓ مسألة مستخرجة:[/green]")
        console.print(
            Syntax(
                orjson.dumps(record.model_dump(), option=orjson.OPT_INDENT_2).decode(),
                "json", theme="monokai",
            )
        )
    else:
        console.print("[yellow]⊘ لا توجد مسألة مكتملة في هذا الجزء[/yellow]")
        console.print(f"[dim]الرد الخام: {raw[:300]}[/dim]")


@cli.command("pilot")
@click.option("--n", type=int, default=10, show_default=True,
              help="عدد الأجزاء للاختبار")
@click.option("--start", type=int, default=50, show_default=True,
              help="رقم الجزء الأول (تخطي المقدمات)")
@click.option(
    "--models",
    default="gemini,qwen3",
    show_default=True,
    help="النماذج للمقارنة (مفصولة بفاصلة)",
)
@click.option(
    "--chunks-file", type=click.Path(path_type=Path),
    default=CHUNKS_FILE, show_default=True,
)
@click.option(
    "--out-dir", type=click.Path(path_type=Path),
    default=Path("data/extracted/pilot"),
)
def pilot_cmd(n: int, start: int, models: str, chunks_file: Path, out_dir: Path):
    """اختبار مقارن: شغّل N جزء على نموذجين واعرض مقارنة الجودة.

    مثال:\n
        python -m src.labeler pilot --n 10 --models gemini,qwen3\n
        python -m src.labeler pilot --n 10 --models gemini
    """
    model_list = [m.strip() for m in models.split(",")]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = Path(chunks_file).read_bytes().splitlines()
    # Pick evenly spaced chunks across the dataset starting from `start`
    indices = [start + i * max(1, (len(lines) - start) // n) for i in range(n)]
    indices = [i for i in indices if i < len(lines)]
    chunks  = [orjson.loads(lines[i]) for i in indices]

    console.print(f"\n[bold cyan]الاختبار التجريبي:[/bold cyan] {n} جزء × {len(model_list)} نموذج")
    console.print(f"الأجزاء: {indices}\n")

    results: dict[str, list] = {m: [] for m in model_list}
    total_cost: dict[str, dict] = {m: {"in": 0, "out": 0} for m in model_list}

    for chunk in chunks:
        ci = chunk["chunk_index"]
        console.print(f"[bold]جزء {ci} | مجلد {chunk['volume']} | ص {chunk['page_range']}[/bold]")

        for model in model_list:
            try:
                record, raw, in_tok, out_tok = label_chunk(chunk, model)
                results[model].append(record)
                total_cost[model]["in"]  += in_tok
                total_cost[model]["out"] += out_tok

                status = "[green]✓ مسألة[/green]" if record else "[yellow]⊘ null[/yellow]"
                masala = record.masala_ar[:60] if record else "—"
                console.print(f"  {model:8s} {status}  {masala}")

                # Save raw output for inspection
                out_file = out_dir / f"chunk_{ci:04d}_{model}.json"
                out_file.write_bytes(
                    orjson.dumps(
                        {"chunk_index": ci, "model": model, "raw": raw,
                         "record": record.model_dump() if record else None},
                        option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS,
                    )
                )
            except Exception as exc:
                console.print(f"  {model:8s} [red]✗ خطأ: {exc}[/red]")
                results[model].append(None)
        console.print()

    # ── Summary table ─────────────────────────────────────────────────────────
    console.print("\n[bold]ملخص الاختبار التجريبي[/bold]")
    table = Table(header_style="bold cyan")
    table.add_column("النموذج")
    table.add_column("مسائل مستخرجة", justify="right")
    table.add_column("معدل الاستخراج", justify="right")
    table.add_column("رموز الدخل", justify="right")
    table.add_column("رموز الخرج", justify="right")
    table.add_column("تكلفة تقديرية ($)", justify="right")

    for model in model_list:
        extracted = sum(1 for r in results[model] if r is not None)
        rate = f"{extracted}/{len(chunks)} ({100*extracted//len(chunks)}%)"
        in_t  = total_cost[model]["in"]
        out_t = total_cost[model]["out"]
        # Gemini 2.5 Pro pricing: $1.25/M in, $10/M out
        # Qwen3 free tier: $0
        if model == "gemini":
            cost = (in_t / 1e6 * 1.25) + (out_t / 1e6 * 10.0)
            cost_str = f"${cost:.3f}"
            projected = cost * (len(lines) / len(chunks))
            cost_str += f" (→ ${projected:.1f} الكل)"
        else:
            cost_str = "مجاني"

        table.add_row(model, str(extracted), rate, str(in_t), str(out_t), cost_str)

    console.print(table)

    # Agreement check (if both models ran)
    if len(model_list) == 2:
        m1, m2 = model_list
        agreements = 0
        for r1, r2 in zip(results[m1], results[m2]):
            if (r1 is None) == (r2 is None):   # both extracted or both null
                agreements += 1
        console.print(
            f"\n[bold]اتفاق النموذجين:[/bold] {agreements}/{len(chunks)} "
            f"({100*agreements//len(chunks)}%)"
        )
        if agreements / len(chunks) >= 0.85:
            console.print(
                "[green]✓ اتفاق ≥ 85% — يمكن استخدام النموذج الأرخص للاستخراج الكامل[/green]"
            )
        else:
            console.print(
                "[yellow]⚠ اتفاق < 85% — استخدم Gemini للاستخراج الكامل[/yellow]"
            )

    console.print(f"\nالملفات محفوظة في: {out_dir}")


@cli.command("run")
@click.option(
    "--model",
    type=click.Choice(["gemini", "qwen3"], case_sensitive=False),
    required=True,
)
@click.option(
    "--out", type=click.Path(path_type=Path),
    default=Path("data/extracted/master_extracted.jsonl"),
    show_default=True,
    help="ملف الإخراج JSONL",
)
@click.option(
    "--chunks-file", type=click.Path(path_type=Path),
    default=CHUNKS_FILE, show_default=True,
)
@click.option("--start-from", type=int, default=0,
              help="استأنف من رقم الجزء هذا (للاستئناف بعد انقطاع)")
@click.option("--limit", type=int, default=0,
              help="أقصى عدد من الأجزاء للمعالجة (0 = كل شيء)")
def run_cmd(model: str, out: Path, chunks_file: Path, start_from: int, limit: int):
    """استخراج المسائل من كامل ملف الأجزاء النصية.

    يدعم الاستئناف: إذا انقطع التشغيل، أعد تشغيله بنفس --out وسيتخطى
    الأجزاء المعالجة مسبقاً تلقائياً.

    مثال:\n
        python -m src.labeler run --model gemini\n
        python -m src.labeler run --model qwen3  --start-from 500
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Resume: find already-processed chunk indices
    done_indices: set[int] = set()
    if out.exists():
        with open(out, "rb") as f:
            for line in f:
                try:
                    r = orjson.loads(line)
                    done_indices.add(r.get("_chunk_index", -1))
                except Exception:
                    pass
        console.print(f"[dim]استئناف: {len(done_indices)} جزء مكتمل مسبقاً[/dim]")

    lines = Path(chunks_file).read_bytes().splitlines()
    total   = len(lines)
    n_extracted = 0
    n_null      = 0
    n_error     = 0
    total_in = total_out = 0

    with open(out, "ab") as out_f:
        for idx, line in enumerate(lines):
            if idx < start_from:
                continue
            if limit and idx >= start_from + limit:
                break
            if idx in done_indices:
                continue

            chunk = orjson.loads(line)
            try:
                record, _, in_tok, out_tok = label_chunk(chunk, model)
                total_in  += in_tok
                total_out += out_tok

                if record:
                    row = record.model_dump()
                    row["_chunk_index"] = idx
                    out_f.write(orjson.dumps(row, option=orjson.OPT_NON_STR_KEYS))
                    out_f.write(b"\n")
                    out_f.flush()
                    n_extracted += 1
                    console.print(
                        f"[green]{idx:4d}[/green] ✓ {record.masala_ar[:60]}"
                    )
                else:
                    # Write a null marker so we don't reprocess on resume
                    null_row = {"_chunk_index": idx, "_result": "null"}
                    out_f.write(orjson.dumps(null_row))
                    out_f.write(b"\n")
                    out_f.flush()
                    n_null += 1
                    console.print(f"[dim]{idx:4d}[/dim] ⊘ null")

            except Exception as exc:
                n_error += 1
                console.print(f"[red]{idx:4d}[/red] ✗ {exc}")
                # Don't write error — will retry on resume

            # Small delay to respect free tier rate limits
            if model == "qwen3":
                time.sleep(1.5)

    console.print(f"\n[bold]اكتمل الاستخراج[/bold]")
    console.print(f"  مستخرج: {n_extracted}  |  null: {n_null}  |  خطأ: {n_error}")
    console.print(f"  رموز: {total_in:,} دخل / {total_out:,} خرج")
    if model == "gemini" and total_in:
        cost = (total_in / 1e6 * 1.25) + (total_out / 1e6 * 10.0)
        console.print(f"  التكلفة: ${cost:.2f}")


if __name__ == "__main__":
    cli()
