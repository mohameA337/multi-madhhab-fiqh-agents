"""
Parse 4 classical fiqh books + al-Zuhayli from Shamela HTM format into JSONL chunks.

Each book uses a different structural boundary signal:
  Hanafi  (Bada'i al-Sana'i)  — فَصْلٌ in title spans / inline
  Maliki  (al-Mudawwana)      — [bracketed topic] in title spans
  Shafi'i (al-Umm)            — بَابُ in data-type=title spans
  Hanbali (al-Mughni)         — numbered مَسْأَلَةٌ in title spans
  Zuhayli (al-Fiqh al-Islami) — مبحث / مطلب headings, sliding window

Run:
    python -m src.htm_to_chunks

Outputs to Data/chunks/:
    hanafi_chunks.jsonl
    maliki_chunks.jsonl
    shafii_chunks.jsonl
    hanbali_chunks.jsonl

Outputs to Data/raw/:
    zuhayli_chunks.jsonl
"""

from __future__ import annotations
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).parent.parent
RAW  = ROOT / "Data" / "raw"
OUT  = ROOT / "Data" / "chunks"

BOOKS: dict[str, str] = {
    "hanafi":  "بدائع الصنائع في ترتيب الشرائع",
    "maliki":  "المدونة",
    "shafii":  "الأم للشافعي - ط الفكر",
    "hanbali": "المغني لابن قدامة - ت التركي",
}

ZUHAYLI_DIR = "الفقه الإسلامي وأدلته للزحيلي"

BOOK_IDS: dict[str, str] = {
    "hanafi":  "bada'i_al_sana'i",
    "maliki":  "al_mudawwana",
    "shafii":  "al_umm",
    "hanbali": "al_mughni",
}

# ── Arabic normalisation ───────────────────────────────────────────────────────

_TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟ]")
_ALEF     = re.compile(r"[أإآٱ]")
_ZWJ      = re.compile(r"[​-‏‪-‮﻿]")


def normalize_ar(text: str) -> str:
    text = _TASHKEEL.sub("", text)
    text = _ALEF.sub("ا", text)
    text = text.replace("ى", "ي")
    text = _ZWJ.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


# ── HTML → pages ──────────────────────────────────────────────────────────────

def parse_htm(path: Path) -> list[dict]:
    """
    Parse one Shamela HTM volume.

    Returns a list of page dicts:
        {page_num: int|None, body: str}

    Title spans (both class='title' and data-type='title') are replaced
    with ⟪title text⟫ markers so chunkers can detect structural boundaries
    without another DOM traversal.
    """
    html = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    pages: list[dict] = []
    for div in soup.find_all("div", class_="PageText"):
        pn_tag   = div.find(class_="PageNumber")
        page_num = None
        if pn_tag:
            m = re.search(r"\d+", pn_tag.get_text())
            if m:
                page_num = int(m.group())

        # Parse a fresh copy so we can mutate freely
        copy = BeautifulSoup(str(div), "html.parser").find("div", class_="PageText")

        for tag in copy.find_all(class_=["PageHead", "footnote", "PageNumber", "PartName"]):
            tag.decompose()

        for span in copy.find_all("span", class_="title"):
            t = _ZWJ.sub("", span.get_text()).strip()
            if t:
                span.replace_with(f"\n⟪{t}⟫\n")

        for span in copy.find_all("span", attrs={"data-type": "title"}):
            t = _ZWJ.sub("", span.get_text()).strip()
            if t:
                span.replace_with(f"\n⟪{t}⟫\n")

        body = copy.get_text(separator="\n")
        body = body.replace("&nbsp;", " ").replace("\xa0", " ")
        body = _ZWJ.sub("", body)
        body = re.sub(r"\n{3,}", "\n\n", body).strip()

        if body:
            pages.append({"page_num": page_num, "body": body})

    return pages


# ── Chunk emitter ─────────────────────────────────────────────────────────────
# 200-word max keeps chunks within BGE-M3's 512-token limit for Arabic text.
# 30-word overlap (~2 sentences) prevents ruling+dalil splits at boundaries.
MAX_WORDS = 200
OVERLAP   = 30

def _emit(buf: list[str], meta: dict, chunks: list[dict]) -> None:
    text  = " ".join(buf).strip()
    words = text.split()
    if len(words) < 15:
        return
    if len(words) <= MAX_WORDS:
        chunks.append({**meta, "text": text, "text_normalized": normalize_ar(text)})
        return
    # Split long chunks into overlapping sub-chunks
    i = 0
    sub = 0
    while i < len(words):
        window   = words[i : i + MAX_WORDS]
        sub_text = " ".join(window)
        chunks.append({**meta, "text": sub_text,
                        "text_normalized": normalize_ar(sub_text),
                        "sub_chunk": sub})
        sub += 1
        i   += MAX_WORDS - OVERLAP


# ── Per-book chunkers ─────────────────────────────────────────────────────────

# Match after normalize_ar: tashkeel stripped, أ→ا  → "NUMBER - مسالة"
_MASALA_RE = re.compile(r"(\d+)\s*[-–]\s*مسالة")
_BAB_RE    = re.compile(r"بَابُ|بَابٌ|باب")
_KITAB_RE  = re.compile(r"كِتَابُ|كتاب")
_FASL_RE   = re.compile(r"فَصْلٌ|^\[فَصْلٌ|^\(فَصْلٌ|^فصل")


def chunk_hanbali(pages: list[dict], vol: int) -> list[dict]:
    """al-Mughni: one chunk per numbered مَسْأَلَةٌ title span."""
    chunks: list[dict] = []
    base = {"madhhab": "hanbali", "book": "al_mughni", "vol": vol}
    cur_bab: str | None   = None
    cur_title: str | None = None
    cur_num: int | None   = None
    cur_page: int | None  = None
    buf: list[str]        = []

    for page in pages:
        for line in page["body"].splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("⟪") and line.endswith("⟫"):
                title      = line[1:-1]
                title_norm = normalize_ar(title)   # strips tashkeel, normalises alef → ا
                m = _MASALA_RE.search(title_norm)
                if m:
                    if buf and cur_title:
                        _emit(buf, {**base, "chapter": cur_bab,
                                    "unit_title": cur_title, "masala_num": cur_num,
                                    "page_start": cur_page}, chunks)
                    cur_num   = int(m.group(1))
                    cur_title = normalize_ar(title)
                    buf       = [title]
                    cur_page  = page["page_num"]
                elif _BAB_RE.search(title_norm):
                    cur_bab = title_norm
            elif cur_title:
                buf.append(line)

    if buf and cur_title:
        _emit(buf, {**base, "chapter": cur_bab, "unit_title": cur_title,
                    "masala_num": cur_num, "page_start": cur_page}, chunks)
    return chunks


def chunk_maliki(pages: list[dict], vol: int) -> list[dict]:
    """al-Mudawwana: one chunk per [bracketed topic] title span."""
    chunks: list[dict] = []
    base = {"madhhab": "maliki", "book": "al_mudawwana", "vol": vol}
    cur_kitab: str | None = None
    cur_topic: str | None = None
    cur_page: int | None  = None
    buf: list[str]        = []

    for page in pages:
        for line in page["body"].splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("⟪") and line.endswith("⟫"):
                raw = line[1:-1]
                # A single span can contain multiple [part1] [part2] groups
                parts = re.findall(r"\[([^\[\]]+)\]", raw)
                if not parts:
                    # Handle spans like "text]" (opening bracket was on previous span)
                    stripped = raw.lstrip("[").rstrip("]").strip()
                    if stripped:
                        parts = [stripped]
                for part in parts:
                    part = part.strip()
                    if not part:
                        continue
                    if _KITAB_RE.search(part):
                        cur_kitab = normalize_ar(part)
                    else:
                        if buf and cur_topic:
                            _emit(buf, {**base, "chapter": cur_kitab,
                                        "unit_title": cur_topic,
                                        "page_start": cur_page}, chunks)
                        cur_topic = normalize_ar(part)
                        buf       = [part]
                        cur_page  = page["page_num"]
            elif cur_topic:
                buf.append(line)

    if buf and cur_topic:
        _emit(buf, {**base, "chapter": cur_kitab, "unit_title": cur_topic,
                    "page_start": cur_page}, chunks)
    return chunks


def chunk_shafii(pages: list[dict], vol: int) -> list[dict]:
    """al-Umm: one chunk per بَابُ in data-type=title spans.
    فَصْلٌ sub-headings are embedded as [text] inside their parent بَابُ chunk.
    """
    chunks: list[dict] = []
    base = {"madhhab": "shafii", "book": "al_umm", "vol": vol}
    cur_kitab: str | None = None
    cur_bab: str | None   = None
    cur_page: int | None  = None
    buf: list[str]        = []

    for page in pages:
        for line in page["body"].splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("⟪") and line.endswith("⟫"):
                title = line[1:-1]
                if _KITAB_RE.search(title):
                    cur_kitab = normalize_ar(title)
                elif _BAB_RE.search(title):
                    if buf and cur_bab:
                        _emit(buf, {**base, "chapter": cur_kitab,
                                    "unit_title": cur_bab,
                                    "page_start": cur_page}, chunks)
                    cur_bab  = normalize_ar(title)
                    buf      = [title]
                    cur_page = page["page_num"]
                elif cur_bab:
                    # فَصْلٌ or other sub-heading: embed as inline label
                    buf.append(f"[{title}]")
            elif cur_bab:
                buf.append(line)

    if buf and cur_bab:
        _emit(buf, {**base, "chapter": cur_kitab, "unit_title": cur_bab,
                    "page_start": cur_page}, chunks)
    return chunks


def chunk_hanafi(pages: list[dict], vol: int) -> list[dict]:
    """Bada'i al-Sana'i: one chunk per فَصْلٌ boundary.
    Very short فَصْلٌ (<50 words) are merged into the previous chunk
    because Kasani uses them as transitional pivots, not new topics.
    """
    chunks: list[dict] = []
    base = {"madhhab": "hanafi", "book": "bada'i_al_sana'i", "vol": vol}
    cur_kitab: str | None = None
    cur_bab: str | None   = None
    cur_fasl: str | None  = None
    cur_page: int | None  = None
    buf: list[str]        = []

    for page in pages:
        for line in page["body"].splitlines():
            line = line.strip()
            if not line:
                continue

            is_heading = line.startswith("⟪") and line.endswith("⟫")
            title      = line[1:-1] if is_heading else line

            if is_heading and _KITAB_RE.search(title):
                cur_kitab = normalize_ar(title)
            elif is_heading and _BAB_RE.search(title) and not _FASL_RE.search(title):
                cur_bab = normalize_ar(title)
            elif (is_heading and _FASL_RE.search(title)) or (
                not is_heading and _FASL_RE.match(line)
            ):
                # Merge short transitional فصل into previous chunk
                if buf and cur_fasl and len(" ".join(buf).split()) < 50:
                    buf.append(title)
                else:
                    if buf and cur_fasl:
                        _emit(buf, {**base, "chapter": cur_kitab, "section": cur_bab,
                                    "unit_title": cur_fasl,
                                    "page_start": cur_page}, chunks)
                    cur_fasl = normalize_ar(title)
                    buf      = [title]
                    cur_page = page["page_num"]
            else:
                if cur_fasl:
                    buf.append(line)
                elif len(line) > 20:
                    cur_fasl = "مقدمة"
                    buf      = [line]
                    cur_page = page["page_num"]

    if buf and cur_fasl:
        _emit(buf, {**base, "chapter": cur_kitab, "section": cur_bab,
                    "unit_title": cur_fasl, "page_start": cur_page}, chunks)
    return chunks


CHUNKERS = {
    "hanafi":  chunk_hanafi,
    "maliki":  chunk_maliki,
    "shafii":  chunk_shafii,
    "hanbali": chunk_hanbali,
}


# ── Zuhayli chunker ───────────────────────────────────────────────────────────

_MABHATH_RE = re.compile(r"^(المبحث|مبحث|المطلب|مطلب)")

def chunk_zuhayli(pages: list[dict], vol: int) -> list[dict]:
    """al-Fiqh al-Islami wa-Adillatuh: sliding-window chunks capped at MAX_WORDS.

    Tracks باب / فصل / مبحث headings for metadata only.
    Emits a new chunk on every مبحث/مطلب heading, or whenever the
    buffer would exceed MAX_WORDS (handled inside _emit).
    No madhhab field — Zuhayli covers all four schools and is used
    as a shared fallback corpus.
    """
    chunks: list[dict] = []
    base = {"book": "al_zuhayli", "vol": vol}

    cur_bab:    str | None = None
    cur_fasl:   str | None = None
    cur_mabhath: str | None = None
    cur_page:   int | None = None
    buf: list[str] = []

    for page in pages:
        for line in page["body"].splitlines():
            line = line.strip()
            if not line:
                continue

            is_heading = line.startswith("⟪") and line.endswith("⟫")
            title      = line[1:-1] if is_heading else line

            if is_heading:
                title_norm = normalize_ar(title)
                if _KITAB_RE.search(title_norm) or _BAB_RE.search(title_norm):
                    cur_bab = title_norm
                elif _FASL_RE.search(title_norm):
                    cur_fasl = title_norm
                elif _MABHATH_RE.search(title_norm):
                    # New مبحث → emit whatever we have, start fresh
                    if buf:
                        _emit(buf, {**base,
                                    "chapter":    cur_bab or cur_fasl,
                                    "subchapter": cur_mabhath,
                                    "page_start": cur_page}, chunks)
                    cur_mabhath = title_norm
                    buf         = [title]
                    cur_page    = page["page_num"]
                else:
                    # Minor heading — embed as inline label
                    buf.append(f"[{title}]")
            else:
                # Body text — accumulate
                if cur_mabhath is None:
                    # Text before first مبحث heading
                    cur_mabhath = "مقدمة"
                    cur_page    = page["page_num"]
                buf.append(line)

    if buf:
        _emit(buf, {**base,
                    "chapter":    cur_bab or cur_fasl,
                    "subchapter": cur_mabhath,
                    "page_start": cur_page}, chunks)
    return chunks


# ── Orchestrator ──────────────────────────────────────────────────────────────

def process_book(madhhab: str) -> int:
    book_dir  = RAW / BOOKS[madhhab]
    htm_files = sorted(book_dir.glob("*.htm"))
    if not htm_files:
        print(f"  [WARNING] No .htm files in {book_dir}")
        return 0

    all_chunks: list[dict] = []
    for vol_i, path in enumerate(htm_files, 1):
        print(f"  vol {vol_i:02d}/{len(htm_files)}: {path.name} ...", end=" ", flush=True)
        pages  = parse_htm(path)
        chunks = CHUNKERS[madhhab](pages, vol_i)
        all_chunks.extend(chunks)
        print(f"{len(chunks)} chunks")

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{madhhab}_chunks.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"  → {len(all_chunks)} total  →  {out_path.relative_to(ROOT)}")
    return len(all_chunks)


def process_zuhayli() -> int:
    book_dir  = RAW / ZUHAYLI_DIR
    htm_files = sorted(book_dir.glob("*.htm"))
    if not htm_files:
        print(f"  [WARNING] No .htm files in {book_dir}")
        return 0

    all_chunks: list[dict] = []
    for vol_i, path in enumerate(htm_files, 1):
        print(f"  vol {vol_i:02d}/{len(htm_files)}: {path.name} ...", end=" ", flush=True)
        pages  = parse_htm(path)
        chunks = chunk_zuhayli(pages, vol_i)
        all_chunks.extend(chunks)
        print(f"{len(chunks)} chunks")

    out_path = RAW / "zuhayli_chunks.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"  → {len(all_chunks)} total  →  {out_path.relative_to(ROOT)}")
    return len(all_chunks)


def main() -> None:
    print("Parsing classical fiqh books...\n")
    totals: dict[str, int] = {}
    for madhhab in BOOKS:
        print(f"[{madhhab.upper()}]  {BOOKS[madhhab]}")
        totals[madhhab] = process_book(madhhab)
        print()

    print("[ZUHAYLI]  " + ZUHAYLI_DIR)
    totals["zuhayli"] = process_zuhayli()
    print()

    print("=" * 40)
    print("Summary")
    print("=" * 40)
    for m, n in totals.items():
        print(f"  {m:8s}  {n:5d} chunks")
    print(f"  {'TOTAL':8s}  {sum(totals.values()):5d} chunks")
    print("\nNext: upload all JSONL files to Google Drive, then run the notebook.")


if __name__ == "__main__":
    main()
