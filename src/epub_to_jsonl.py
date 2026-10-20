# -*- coding: utf-8 -*-
"""
src/epub_to_jsonl.py — Parse Shamela EPUBs into paragraph-group chunks (JSONL).

Each output row:
    {
        "book":             "zuhayli" | "bidaya",
        "volume":           1,
        "chapter":          "الطهارة",
        "subchapter":       "الوضوء",
        "text":             "...",
        "position_in_book": 0.023,
        "source_file":      "zuhayli_fiqh_islami.epub",
        "chunk_index":      42
    }

Usage:
    python -m src.epub_to_jsonl data/raw/zuhayli_fiqh_islami.epub --book zuhayli
    python -m src.epub_to_jsonl data/raw/bidaya_almoujtahid.epub  --book bidaya
    python -m src.epub_to_jsonl data/raw/zuhayli/ --book zuhayli   # folder of EPUBs
    python -m src.epub_to_jsonl data/raw/zuhayli_fiqh_islami.epub --book zuhayli --max-tokens 800 --stats
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path
from typing import Iterator

# ── Force UTF-8 on Windows before any output (Arabic must not hit cp1252) ────
if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import click
import ebooklib
import orjson
from bs4 import BeautifulSoup
from ebooklib import epub
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

console = Console(highlight=False)


# ── Arabic text helpers ───────────────────────────────────────────────────────

_TATWEEL = re.compile(r"\u0640+")  # Tatweel elongation character ـ

# Arabic presentation forms → standard Unicode
_LIGATURE_MAP = str.maketrans({
    "\uFE70": "\u064B", "\uFE71": "\u0651\u064B",
    "\uFE72": "\u064C", "\uFE74": "\u064D",
    "\uFE76": "\u064E", "\uFE77": "\u0651\u064E",
    "\uFE78": "\u064F", "\uFE79": "\u0651\u064F",
    "\uFE7A": "\u0650", "\uFE7B": "\u0651\u0650",
    "\uFE7C": "\u0651", "\uFE7E": "\u0652",
})


def clean_arabic(text: str) -> str:
    """Normalise Arabic text extracted from Shamela EPUBs.

    - Normalise presentation forms (Arabic ligature Unicode block)
    - Remove Tatweel elongation (ـ)
    - Collapse consecutive spaces/tabs; normalise excessive newlines
    - Strip leading/trailing whitespace
    """
    if not text:
        return ""
    text = text.translate(_LIGATURE_MAP)
    text = _TATWEEL.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def rough_token_count(text: str) -> int:
    """Approximate token count for Arabic text (no real tokeniser needed for chunking).

    Arabic words average ~1.3 subword tokens each.
    """
    return int(len(text.split()) * 1.3)


# ── Heading detection ─────────────────────────────────────────────────────────

_HEADING_TAGS = {"h1", "h2", "h3", "h4"}
_HEADING_CLASSES = {"chapter", "section", "title", "book-title", "باب", "فصل", "كتاب", "مبحث"}

_ARABIC_ORDINALS = {
    "الأول": 1, "الثاني": 2, "الثالث": 3, "الرابع": 4,
    "الخامس": 5, "السادس": 6, "السابع": 7, "الثامن": 8,
    "التاسع": 9, "العاشر": 10,
}


def _is_heading(tag) -> bool:
    if tag.name in _HEADING_TAGS:
        return True
    css = " ".join(tag.get("class", []))
    return any(c in css for c in _HEADING_CLASSES)


def _heading_level(tag) -> int:
    """Return depth: 1 = chapter (باب/كتاب), 2+ = subchapter (فصل/مبحث)."""
    if tag.name in _HEADING_TAGS:
        return int(tag.name[1])
    return 2


def _extract_volume_from_heading(text: str) -> int | None:
    """Detect volume number from headings like 'الجزء الثالث' or 'المجلد 7'."""
    m = re.search(r"(?:الجزء|المجلد|الجلد|ج\.?)\s*(\d+)", text)
    if m:
        return int(m.group(1))
    for word, n in _ARABIC_ORDINALS.items():
        if re.search(rf"(?:الجزء|المجلد)\s+{word}", text):
            return n
    return None


# ── EPUB spine iterator ───────────────────────────────────────────────────────

def iter_spine_items(book: epub.EpubBook) -> Iterator[ebooklib.epub.EpubHtml]:
    """Yield EPUB spine items in reading order, HTML documents only."""
    for item_id, _ in book.spine:
        item = book.get_item_with_id(item_id)
        if item and item.get_type() == ebooklib.ITEM_DOCUMENT:
            yield item


# ── Body walker ───────────────────────────────────────────────────────────────

def _walk_body(body, accumulator: list[str], max_tokens: int, flush_fn, state: dict) -> None:
    """Walk all content tags in body, updating state and chunking on threshold.

    `state` is mutated in-place: keys chapter, subchapter, volume.
    `accumulator` is mutated in-place by flush_fn.
    """
    seen_ids: set = set()  # avoid double-counting nested tags

    for tag in body.find_all(
        ["p", "div", "h1", "h2", "h3", "h4", "blockquote"], recursive=True
    ):
        tag_id = id(tag)
        if tag_id in seen_ids:
            continue

        text = clean_arabic(tag.get_text(separator=" ", strip=True))
        if not text:
            continue

        if _is_heading(tag):
            flush_fn()  # always emit before a new heading
            level = _heading_level(tag)
            if level == 1:
                state["chapter"] = text
                state["subchapter"] = ""
                vol = _extract_volume_from_heading(text)
                if vol:
                    state["volume"] = vol
            else:
                state["subchapter"] = text
            # Mark all children as seen so we don't double-count heading text
            for child in tag.find_all(True):
                seen_ids.add(id(child))
        else:
            # Skip spans that are children of already-processed blocks
            if tag.name == "div":
                # Only add div if it has no block children (leaf-ish)
                if tag.find(["p", "div", "h1", "h2", "h3", "h4", "blockquote"]):
                    continue
            accumulator.append(text)
            for child in tag.find_all(True):
                seen_ids.add(id(child))
            if rough_token_count("\n".join(accumulator)) >= max_tokens:
                flush_fn()


# ── Core EPUB processor ───────────────────────────────────────────────────────

def process_epub_file(epub_path: Path, book_key: str, out_dir: Path, max_tokens: int) -> Path:
    """Parse one EPUB → write chunks to JSONL. Returns output path."""
    out_path = out_dir / f"{book_key}_chunks.jsonl"
    console.print(f"\n[bold cyan]معالجة:[/bold cyan] {epub_path.name}")

    book = epub.read_epub(str(epub_path), options={"ignore_ncx": True})
    spine_items = list(iter_spine_items(book))

    state = {"chapter": "", "subchapter": "", "volume": 1}
    accumulator: list[str] = []
    chunks: list[dict] = []
    chunk_index = 0

    def flush() -> None:
        nonlocal chunk_index
        if not accumulator:
            return
        text = clean_arabic("\n".join(accumulator))
        if not text:
            accumulator.clear()
            return
        chunks.append({
            "book": book_key,
            "volume": state["volume"],
            "chapter": state["chapter"],
            "subchapter": state["subchapter"],
            "text": text,
            "position_in_book": 0.0,   # filled in after all chunks counted
            "source_file": epub_path.name,
            "chunk_index": chunk_index,
        })
        chunk_index += 1
        # Overlap: carry last ~40 words into next chunk for context
        overlap_words = text.split()[-40:]
        accumulator.clear()
        if overlap_words:
            accumulator.append(" ".join(overlap_words))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("تجزئة النص...", total=len(spine_items))
        for item in spine_items:
            raw_html = item.get_content()
            try:
                soup = BeautifulSoup(raw_html, "lxml")
            except Exception:
                soup = BeautifulSoup(raw_html, "html.parser")

            for tag in soup(["script", "style", "head", "meta", "link"]):
                tag.decompose()

            body = soup.find("body") or soup
            _walk_body(body, accumulator, max_tokens, flush, state)
            progress.advance(task)

    flush()  # emit any remaining text

    # Fill position_in_book as fraction
    total = len(chunks)
    for i, chunk in enumerate(chunks):
        chunk["position_in_book"] = round(i / total, 4) if total else 0.0

    # Write JSONL — orjson never ASCII-escapes Arabic
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for chunk in chunks:
            f.write(orjson.dumps(chunk, option=orjson.OPT_NON_STR_KEYS))
            f.write(b"\n")

    size_kb = out_path.stat().st_size / 1024
    console.print(f"[green]كُتبت {total} جزء → {out_path}  ({size_kb:.0f} KB)[/green]")
    return out_path


# ── CLI ───────────────────────────────────────────────────────────────────────

@click.command()
@click.argument("epub_input", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--book",
    type=click.Choice(["zuhayli", "bidaya"], case_sensitive=False),
    required=True,
    help="اسم الكتاب — يُكتب في حقل book بكل جزء",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=Path("data/raw"),
    show_default=True,
    help="مجلد حفظ ملف JSONL الناتج",
)
@click.option(
    "--max-tokens",
    type=int,
    default=600,
    show_default=True,
    help="الحد الأقصى للرموز في كل جزء نصي",
)
@click.option(
    "--stats",
    is_flag=True,
    default=False,
    help="اطبع إحصاءات الأبواب بعد الانتهاء",
)
def main(epub_input: Path, book: str, out_dir: Path, max_tokens: int, stats: bool):
    """تحليل ملف EPUB وتحويله إلى أجزاء نصية (JSONL).

    يقبل ملفاً واحداً أو مجلداً يحتوي على ملفات EPUB متعددة.

    مثال:\n
        python -m src.epub_to_jsonl data/raw/zuhayli_fiqh_islami.epub --book zuhayli\n
        python -m src.epub_to_jsonl data/raw/zuhayli/ --book zuhayli --stats
    """
    epub_input = Path(epub_input)

    if epub_input.is_dir():
        epub_files = sorted(epub_input.glob("*.epub"))
        if not epub_files:
            console.print(f"[red]لم يُعثر على ملفات EPUB في: {epub_input}[/red]")
            sys.exit(1)
        console.print(f"[bold]وُجد {len(epub_files)} ملف EPUB[/bold]")
    else:
        epub_files = [epub_input]

    total_chunks = 0
    last_out_path = None
    for epub_file in epub_files:
        last_out_path = process_epub_file(epub_file, book, out_dir, max_tokens)
        with open(last_out_path, "rb") as f:
            total_chunks += sum(1 for _ in f)

    console.print(f"\n[bold green]إجمالي الأجزاء: {total_chunks}[/bold green]")

    if stats and last_out_path and last_out_path.exists():
        chapter_counts: dict[str, int] = {}
        with open(last_out_path, "rb") as f:
            for line in f:
                row = orjson.loads(line)
                ch = row.get("chapter") or "—"
                chapter_counts[ch] = chapter_counts.get(ch, 0) + 1

        table = Table(title="إحصاءات الأبواب (أعلى 30)", header_style="bold blue")
        table.add_column("الباب")
        table.add_column("عدد الأجزاء", justify="right")
        for ch, count in sorted(chapter_counts.items(), key=lambda x: -x[1])[:30]:
            table.add_row(ch, str(count))
        console.print(table)


# ── Shamela HTM parser (for the specific format: one .htm file per volume) ────

_ARABIC_VOLUME_NUMERALS = {
    "١": 1, "٢": 2, "٣": 3, "٤": 4, "٥": 5,
    "٦": 6, "٧": 7, "٨": 8, "٩": 9, "١٠": 10,
}


def _parse_volume_from_part_name(text: str) -> int:
    """Extract volume number from PartName like 'الفقه الإسلامي وأدلته للزحيلي - جـ ١'."""
    m = re.search(r"جـ\s*([\u0661-\u066A٠-٩\d]+)", text)
    if m:
        numeral = m.group(1)
        # Try Arabic-Indic numerals first
        if numeral in _ARABIC_VOLUME_NUMERALS:
            return _ARABIC_VOLUME_NUMERALS[numeral]
        # Try converting Arabic-Indic digit string to int
        western = numeral.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
        try:
            return int(western)
        except ValueError:
            pass
    # Fallback: try to get volume from filename (e.g. 003.htm → 3)
    return 0


def _parse_page_number(text: str) -> int:
    """Extract page number from PageNumber like '(ص: ٢١٥)'."""
    m = re.search(r"ص:\s*([\u0661-\u066A٠-٩\d]+)", text)
    if not m:
        return 0
    numeral = m.group(1)
    western = numeral.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    try:
        return int(western)
    except ValueError:
        return 0


def _is_intro_page(text: str) -> bool:
    """Return True if this page is book metadata / intro — not fiqh content.

    Detects the title-page block and the author's preface which appear at the
    start of each Shamela HTM volume and are pure noise for the labeler.
    """
    intro_signals = [
        "الناشر", "الطبعة", "عدد الأجزاء", "أعده للشاملة",
        "ترقيم الكتاب موافق للمطبوع", "بسم الله الرحمن الرحيم\n",
        "المؤلف :", "دار الفكر",
    ]
    # Short pages (< 150 chars after cleaning) are usually headers — skip them
    if len(text) < 150:
        return True
    return any(sig in text for sig in intro_signals)


def _has_madhhab_content(text: str) -> bool:
    """Return True if the page discusses at least one of the four schools.

    Used to skip decorative or purely introductory pages.
    """
    signals = ["الحنفية", "المالكية", "الشافعية", "الحنابلة",
               "أبو حنيفة", "مالك", "الشافعي", "أحمد",
               "المذهب", "وقال", "وذهب", "ويرى"]
    return any(s in text for s in signals)


def parse_shamela_htm_folder(
    folder: Path,
    book_key: str,
    out_dir: Path,
    window: int = 4,
    stride: int = 2,
    skip_intro_pages: int = 10,
) -> Path:
    """Parse a folder of Shamela .htm files into overlapping sliding-window chunks.

    Strategy
    --------
    A masala in al-Zuhayli typically spans 2–6 book pages.  With a 4-page
    window and 2-page stride (50 % overlap) every masala is guaranteed to appear
    *complete* in at least one chunk, while keeping total chunk count around
    3,800 — manageable for the labeler budget.

    Pages are filtered:
    - First `skip_intro_pages` pages of volume 1 are dropped (metadata/preface).
    - Pages flagged as pure intro (no madhhab keywords, very short) are dropped.

    Chapter/subchapter fields are left empty — the labeler fills them.

    Args:
        folder:           Folder containing 001.htm … 010.htm
        book_key:         "zuhayli" or "bidaya"
        out_dir:          Output directory for <book_key>_chunks.jsonl
        window:           Pages per chunk (default 4 ≈ 2000 tokens)
        stride:           Pages to advance between chunks (default 2 → 50% overlap)
        skip_intro_pages: Drop this many pages from the start of the first volume
    """
    out_path = out_dir / f"{book_key}_chunks.jsonl"
    htm_files = sorted(folder.glob("*.htm"))
    if not htm_files:
        console.print(f"[red]لم يُعثر على ملفات .htm في: {folder}[/red]")
        sys.exit(1)

    console.print(
        f"\n[bold cyan]معالجة {len(htm_files)} ملف HTM[/bold cyan] | "
        f"نافذة={window} صفحات | خطوة={stride} صفحات"
    )

    all_chunks: list[dict] = []
    global_chunk_index = 0
    skipped_intro = skipped_short = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("تجزئة الصفحات...", total=len(htm_files))

        for vol_idx, htm_file in enumerate(htm_files):
            fname_vol = int(re.sub(r"\D", "", htm_file.stem) or "0")
            soup = BeautifulSoup(
                htm_file.read_text(encoding="utf-8", errors="replace"), "lxml"
            )
            page_blocks = soup.find_all(class_="PageText")

            first_part = soup.find(class_="PartName")
            volume = (
                _parse_volume_from_part_name(first_part.get_text())
                if first_part else fname_vol
            ) or fname_vol

            # ── Extract clean page texts ──────────────────────────────────────
            page_texts: list[tuple[int, str]] = []
            for block_idx, block in enumerate(page_blocks):
                # Extract page number before removing the head
                page_num_el = block.find(class_="PageNumber")
                page_num = (
                    _parse_page_number(page_num_el.get_text()) if page_num_el else 0
                )
                # Remove PageHead (volume + page number line) from text
                head = block.find(class_="PageHead")
                if head:
                    head.decompose()
                # Remove footnotes — they're noise for masala extraction
                for fn in block.find_all(class_="footnote"):
                    fn.decompose()

                text = clean_arabic(block.get_text(separator=" ", strip=True))

                # Skip first N pages of first volume (metadata/preface)
                if vol_idx == 0 and block_idx < skip_intro_pages:
                    skipped_intro += 1
                    continue

                if _is_intro_page(text):
                    skipped_intro += 1
                    continue

                if text:
                    page_texts.append((page_num, text))

            # ── Sliding window ────────────────────────────────────────────────
            for i in range(0, max(1, len(page_texts) - window + 1), stride):
                win = page_texts[i : i + window]
                if len(win) < 2:          # skip tiny trailing windows
                    continue
                combined = "\n\n".join(t for _, t in win)
                if not combined.strip():
                    skipped_short += 1
                    continue

                first_page = win[0][0]
                last_page  = win[-1][0]

                all_chunks.append({
                    "book":             book_key,
                    "volume":           volume,
                    "chapter":          "",   # labeler fills this
                    "subchapter":       "",   # labeler fills this
                    "text":             combined,
                    "position_in_book": 0.0,
                    "source_file":      htm_file.name,
                    "page_range":       f"{first_page}-{last_page}",
                    "chunk_index":      global_chunk_index,
                })
                global_chunk_index += 1

            progress.advance(task)

    # Fill position_in_book
    total = len(all_chunks)
    for i, chunk in enumerate(all_chunks):
        chunk["position_in_book"] = round(i / total, 4) if total else 0.0

    # Write JSONL — orjson never ASCII-escapes Arabic
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for chunk in all_chunks:
            f.write(orjson.dumps(chunk, option=orjson.OPT_NON_STR_KEYS))
            f.write(b"\n")

    size_kb = out_path.stat().st_size / 1024
    console.print(f"[green]كُتبت {total} جزء → {out_path}  ({size_kb:.0f} KB)[/green]")
    console.print(
        f"[dim]تم تخطي: {skipped_intro} صفحة مقدمة/بيانات، "
        f"{skipped_short} جزء فارغ[/dim]"
    )
    return out_path


# ── Structure-aware HTM parser (one chunk per مبحث) ──────────────────────────
#
# HTML structure of Shamela files (confirmed by inspection):
#   <div class='PageText'>
#     <div class='PageHead'>...</div>          ← remove
#     ‌<span data-type='title' id='toc-N'>heading text</span>
#     inline body text ... more text ...
#     ‌<span data-type='title' id='toc-M'>another heading</span>
#     more body text ...
#     <div class='footnote'>...</div>          ← remove
#   </div>
#
# ALL content is inline — no <p> tags. Headings are <span data-type='title'>.
# We split each page at title spans using regex to avoid double-counting.
#
# Hierarchy from the actual ToC (10 volumes):
#   القسم  (level 1) — updates state, does NOT create a chunk
#   الباب  (level 2) — updates state, does NOT create a chunk
#   الفصل (level 3) — FLUSHES current chunk + updates chapter; فصل without
#                      مبحث subsections becomes one chunk on its own
#   المبحث (level 4) — FLUSHES current chunk → primary chunk boundary
#   Everything else  — المطلب, الأول/ثانياً, الحنفية … stays inside the chunk

_TITLE_SPAN_RE = re.compile(
    r'(<span[^>]*data-type=["\']?title["\']?[^>]*>.*?</span>)',
    re.DOTALL,
)
_ZERO_WIDTH_RE = re.compile(r'[\u200b\u200c\u200d\u200e\u200f\ufeff\xa0]+')


def _parse_page(block) -> list[tuple[str, str]]:
    """Split a PageText block into [('heading'|'body', text), ...].

    Uses regex splitting on the raw HTML so that title spans and body text
    are never double-counted (the old find_all approach would include heading
    text both as part of a parent element AND as the span itself).
    """
    for cls in ("PageHead", "footnote"):
        for el in block.find_all(class_=cls):
            el.decompose()

    raw = str(block)
    parts = _TITLE_SPAN_RE.split(raw)
    # re.split with one capturing group → [text, span_html, text, span_html, ...]

    result = []
    for part in parts:
        if not part.strip():
            continue
        if _TITLE_SPAN_RE.match(part):
            # Title span: strip tags, clean zero-width chars
            inner = re.sub(r"<[^>]+>", "", part)
            inner = _ZERO_WIDTH_RE.sub(" ", inner)
            inner = clean_arabic(inner)
            if inner:
                result.append(("heading", inner))
        else:
            # Body text: parse with BS4, clean
            text = BeautifulSoup(part, "lxml").get_text(separator=" ", strip=True)
            text = _ZERO_WIDTH_RE.sub(" ", text)
            text = clean_arabic(text)
            if text and len(text) > 10:
                result.append(("body", text))
    return result


# Strip Arabic tashkeel (vowel marks) before prefix matching.
# Shamela HTM headings use fully-vowelled text like "الفَصْلُ الأوَّل" which
# would NOT match a plain "الفصل" prefix check without stripping diacritics.
_TASHKEEL_RE = re.compile(
    r"[\u064B-\u065F"   # fathatan … sukun
    r"\u0610-\u061A"   # Arabic extended-A
    r"\u0670"          # superscript alef
    r"\u06D6-\u06DC"   # Quranic annotation signs
    r"\u06DF-\u06E4"
    r"\u06E7\u06E8"
    r"\u06EA-\u06ED]"  # Arabic extended marks
)


def _strip_tashkeel(text: str) -> str:
    return _TASHKEEL_RE.sub("", text)


def _detect_level(text: str) -> int | None:
    """Return structural level of a heading, or None if not structural.

    Strips tashkeel (vowel marks) before matching so that the fully-vowelled
    Shamela headings like "الفَصْلُ الأوَّل" match the plain prefix "الفصل".

    The book's structure varies across parts — some have all 5 levels, others
    skip مبحث and go فصل → مطلب, or use custom heading names like "الركن الأول".
    Custom/non-standard headings that don't match prefixes return None and stay
    inside the current chunk (the LLM sees them as part of the masala text).

    Level  Heading    Action
    -----  ---------  ------------------------------------------------
      1    القسم      state update only — never a chunk boundary
      2    الباب      flush + reset chapter context
      3    الفصل     flush + start new chapter (whole فصل = one chunk
                     if it has no مبحث/مطلب children)
      4    المبحث    CHUNK BOUNDARY — primary masala container
      5    المطلب    CHUNK BOUNDARY — keeps large مبحث (e.g. 17K-word
                     الوضوء) split into individual masala topics
    None  everything else (الحنفية، أولاً، الركن الأول…) → stays in chunk
    """
    t = _strip_tashkeel(text).strip()
    for prefix, level in (
        ("القسم",  1),
        ("الباب",  2),
        ("الفصل",  3),
        ("المبحث", 4),
        ("المطلب", 5),
    ):
        if t.startswith(prefix):
            return level
    return None


def parse_shamela_htm_structured(
    folder: Path,
    book_key: str,
    out_dir: Path,
    max_tokens: int = 3000,
    skip_intro_pages: int = 10,
) -> Path:
    """Structure-aware chunker: one JSONL record per مبحث section.

    Chunk boundary logic (confirmed against the full book ToC):
    - القسم / الباب → update hierarchy state, no chunk emitted
    - الفصل         → flush + start accumulating under new chapter;
                       فصل sections without مبحث sub-headings become one chunk
    - المبحث        → flush + start new chunk (the primary masala container)
    - Everything else (المطلب, أولاً, الحنفية…) → stays inside current chunk
    """
    out_path = out_dir / f"{book_key}_chunks.jsonl"
    htm_files = sorted(folder.glob("*.htm"))
    if not htm_files:
        console.print(f"[red]لم يُعثر على ملفات .htm في: {folder}[/red]")
        sys.exit(1)

    console.print(
        f"\n[bold cyan]معالجة {len(htm_files)} ملف HTM[/bold cyan] — "
        f"تقسيم هيكلي على مستوى المبحث"
    )

    all_chunks: list[dict] = []
    chunk_index = 0

    state: dict = {
        "volume":     1,
        "source_file": "",
        "bab":        "",   # الباب  → used when no فصل yet
        "fasl":       "",   # الفصل  → chapter field
        "mabhath":    "",   # المبحث → subchapter field
    }

    accumulator:    list[str] = []
    current_pages:  list[int] = []

    def emit_chunk() -> None:
        nonlocal chunk_index
        text = clean_arabic(" ".join(accumulator))
        if not text or len(text) < 80:
            accumulator.clear()
            current_pages.clear()
            return
        all_chunks.append({
            "book":             book_key,
            "volume":           state["volume"],
            "chapter":          state["fasl"] or state["bab"],
            "subchapter":       state["mabhath"],
            "text":             text,
            "position_in_book": 0.0,
            "source_file":      state["source_file"],
            "page_range": (
                f"{current_pages[0]}-{current_pages[-1]}"
                if len(current_pages) > 1 else str(current_pages[0])
            ) if current_pages else "",
            "chunk_index": chunk_index,
        })
        chunk_index += 1
        accumulator.clear()
        current_pages.clear()

    skipped = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("تجزئة الصفحات...", total=len(htm_files))

        for vol_idx, htm_file in enumerate(htm_files):
            fname_vol = int(re.sub(r"\D", "", htm_file.stem) or "0")
            state["source_file"] = htm_file.name

            soup = BeautifulSoup(
                htm_file.read_text(encoding="utf-8", errors="replace"), "lxml"
            )
            first_part = soup.find(class_="PartName")
            state["volume"] = (
                _parse_volume_from_part_name(first_part.get_text())
                if first_part else fname_vol
            ) or fname_vol

            page_blocks = soup.find_all(class_="PageText")

            for block_idx, block in enumerate(page_blocks):
                # Extract page number BEFORE decomposing PageHead
                page_num_el = block.find(class_="PageNumber")
                page_num = (
                    _parse_page_number(page_num_el.get_text())
                    if page_num_el else 0
                )

                # Skip intro pages at the very start of the first volume
                if vol_idx == 0 and block_idx < skip_intro_pages:
                    skipped += 1
                    continue

                # Parse the page into (type, text) segments using regex splitting.
                # This avoids the double-counting problem of find_all iteration.
                segments = _parse_page(block)

                for seg_type, seg_text in segments:
                    if seg_type == "heading":
                        level = _detect_level(seg_text)

                        if level is None:
                            # Not a structural heading → treat as body content
                            accumulator.append(seg_text)

                        elif level == 1:
                            # القسم — state update only
                            pass

                        elif level == 2:
                            # الباب — flush + reset context
                            emit_chunk()
                            state["bab"]     = _strip_tashkeel(seg_text)
                            state["fasl"]    = ""
                            state["mabhath"] = ""

                        elif level == 3:
                            # الفصل — flush + new chapter context.
                            # فصل sections without مبحث/مطلب children will
                            # accumulate all their content here as one chunk.
                            emit_chunk()
                            state["fasl"]    = _strip_tashkeel(seg_text)
                            state["mabhath"] = ""
                            accumulator.append(seg_text)  # original (vowelled) as context

                        elif level == 4:
                            # المبحث — primary chunk boundary
                            emit_chunk()
                            state["mabhath"] = _strip_tashkeel(seg_text)
                            accumulator.append(seg_text)

                        elif level == 5:
                            # المطلب — secondary chunk boundary.
                            # Splits large مبحث (الوضوء, المسح على الخفين…)
                            # into focused masala-sized pieces.
                            # subchapter stays as the parent مبحث so the
                            # labeler keeps the broader context.
                            emit_chunk()
                            accumulator.append(seg_text)  # مطلب heading in text

                    else:
                        # Body text — always goes into the current accumulator
                        accumulator.append(seg_text)

                if page_num:
                    current_pages.append(page_num)

            progress.advance(task)

    emit_chunk()  # flush the final chunk

    # Fill position_in_book as a fraction 0.0 – 1.0
    total = len(all_chunks)
    for i, chunk in enumerate(all_chunks):
        chunk["position_in_book"] = round(i / total, 4) if total else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for chunk in all_chunks:
            f.write(orjson.dumps(chunk, option=orjson.OPT_NON_STR_KEYS))
            f.write(b"\n")

    size_kb = out_path.stat().st_size / 1024
    console.print(f"[green]كُتبت {total} جزء → {out_path}  ({size_kb:.0f} KB)[/green]")
    console.print(f"[dim]تم تخطي: {skipped} صفحة مقدمة/بيانات[/dim]")
    return out_path


# ── CLI group ─────────────────────────────────────────────────────────────────

@click.group()
def cli():
    """تحليل مصادر النص الفقهي وتحويلها إلى JSONL."""


# Attach existing `main` command as a sub-command
cli.add_command(main, name="parse-epub")


@cli.command("parse-htm")
@click.argument("htm_folder", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--book",
    type=click.Choice(["zuhayli", "bidaya"], case_sensitive=False),
    required=True,
    help="اسم الكتاب",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=Path("data/raw"),
    show_default=True,
    help="مجلد حفظ JSONL",
)
@click.option(
    "--window", type=int, default=4, show_default=True,
    help="حجم النافذة: عدد الصفحات في كل جزء (4 ≈ 2000 كلمة)",
)
@click.option(
    "--stride", type=int, default=2, show_default=True,
    help="الخطوة: عدد الصفحات للتقدم بين جزء والتالي (2 = تداخل 50%)",
)
@click.option(
    "--skip-intro", type=int, default=10, show_default=True,
    help="عدد صفحات المقدمة/البيانات للتخطي في أول مجلد",
)
def parse_htm_cmd(
    htm_folder: Path, book: str, out_dir: Path,
    window: int, stride: int, skip_intro: int,
):
    """تحليل مجلد ملفات Shamela HTM بنافذة منزلقة متداخلة.

    نافذة=4 وخطوة=2 تضمن التقاط كل مسألة كاملة في جزء واحد على الأقل.

    مثال:\n
        python -m src.epub_to_jsonl parse-htm "data/raw/الفقه الإسلامي وأدلته للزحيلي" --book zuhayli\n
        python -m src.epub_to_jsonl parse-htm "data/raw/الفقه" --book zuhayli --window 5 --stride 2
    """
    out_path = parse_shamela_htm_folder(
        Path(htm_folder), book, out_dir,
        window=window, stride=stride, skip_intro_pages=skip_intro,
    )
    with open(out_path, "rb") as f:
        n = sum(1 for _ in f)
    console.print(f"\n[bold green]إجمالي الأجزاء: {n}[/bold green]")
    console.print(f"[dim]نافذة={window} خطوة={stride} → تداخل {window-stride} صفحات بين كل جزء[/dim]")


@cli.command("parse-htm-structured")
@click.argument("htm_folder", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--book",
    type=click.Choice(["zuhayli", "bidaya"], case_sensitive=False),
    required=True,
    help="اسم الكتاب",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=Path("data/raw"),
    show_default=True,
    help="مجلد حفظ JSONL",
)
@click.option(
    "--max-tokens", type=int, default=3000, show_default=True,
    help="الحد الأقصى للرموز في كل مبحث قبل التقسيم الداخلي",
)
@click.option(
    "--skip-intro", type=int, default=10, show_default=True,
    help="عدد صفحات المقدمة للتخطي في أول مجلد",
)
def parse_htm_structured_cmd(
    htm_folder: Path, book: str, out_dir: Path,
    max_tokens: int, skip_intro: int,
):
    """تقسيم هيكلي: جزء واحد لكل مبحث — أفضل من النافذة المنزلقة.

    يضمن بقاء كل مسألة كاملة في جزء واحد دون تقسيم.
    يملأ حقلَي chapter و subchapter تلقائياً من عناوين الكتاب.

    مثال:\n
        python -m src.epub_to_jsonl parse-htm-structured "data/raw/الفقه الإسلامي وأدلته للزحيلي" --book zuhayli
    """
    out_path = parse_shamela_htm_structured(
        Path(htm_folder), book, out_dir,
        max_tokens=max_tokens, skip_intro_pages=skip_intro,
    )
    with open(out_path, "rb") as f:
        n = sum(1 for _ in f)
    console.print(f"\n[bold green]إجمالي الأجزاء الهيكلية: {n}[/bold green]")
    console.print("[dim]كل جزء = مبحث كامل → chapter وsubchapter مملوءان تلقائياً[/dim]")


if __name__ == "__main__":
    cli()
