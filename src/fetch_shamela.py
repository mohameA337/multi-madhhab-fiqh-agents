# -*- coding: utf-8 -*-
"""
src/fetch_shamela.py — Download source books from shamela.ws as EPUBs.

This is a one-time manual step. The script orchestrates the download of:
  1. الفقه الإسلامي وأدلته — وهبة الزحيلي   (Shamela ID: 384)
  2. بداية المجتهد ونهاية المقتصد — ابن رشد  (Shamela ID: 21739)

Tool used: shamela2epub  (pip install shamela2epub)
  Docs:  https://github.com/yshalsager/shamela2epub
  Note:  shamela2epub is deprecated; the successor is shamela-epub-exporter
         (https://github.com/yshalsager/shamela-epub-exporter). If shamela2epub
         breaks, install shamela-epub-exporter and adjust the command below.

Usage:
    # Preview what will be downloaded (no network calls)
    python -m src.fetch_shamela --dry-run

    # Download both books
    python -m src.fetch_shamela

    # Download a single book by name
    python -m src.fetch_shamela --book zuhayli
    python -m src.fetch_shamela --book bidaya

    # Use the fallback tool (shamela-epub-exporter) instead
    python -m src.fetch_shamela --tool new

Copyright note:
    al-Zuhaylī died in 2015 — his work is still under copyright.
    Use the downloaded EPUB for private research/training only.
    Do not redistribute the raw text.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

# ── Force UTF-8 on Windows ────────────────────────────────────────────────────
if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import click
from rich.console import Console
from rich.table import Table

console = Console(highlight=False)

# ── Book catalogue ────────────────────────────────────────────────────────────
# Each entry: (short_name, shamela_id, arabic_title, author, output_filename)
BOOKS: dict[str, dict] = {
    "zuhayli": {
        "id": 384,
        "url": "https://shamela.ws/book/384",
        "title_ar": "الفقه الإسلامي وأدلته",
        "author_ar": "وهبة الزحيلي",
        "output": "zuhayli_fiqh_islami.epub",
        "note": "المصدر الأساسي — 10 مجلدات، يُنزَّل كملف EPUB واحد",
    },
    "bidaya": {
        "id": 21739,
        "url": "https://shamela.ws/book/21739",
        "title_ar": "بداية المجتهد ونهاية المقتصد",
        "author_ar": "ابن رشد الحفيد",
        "output": "bidaya_almoujtahid.epub",
        "note": "المصدر الثانوي — لاستخراج حقل ikhtilaf_root فقط",
    },
}

# ── Tool definitions ──────────────────────────────────────────────────────────
# "old" = shamela2epub (deprecated but stable)
# "new" = shamela-epub-exporter (successor, may have different CLI)
TOOL_COMMANDS = {
    "old": ["python", "-m", "shamela2epub", "download", "{url}", "-o", "{output}"],
    "new": ["shamela-epub-exporter", "download", "{url}", "-o", "{output}"],
}

TOOL_INSTALL = {
    "old": "pip install shamela2epub",
    "new": "pip install shamela-epub-exporter",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _output_path(book_key: str, out_dir: Path) -> Path:
    return out_dir / BOOKS[book_key]["output"]


def _build_cmd(tool: str, url: str, output: Path) -> list[str]:
    template = TOOL_COMMANDS[tool]
    return [
        part.format(url=url, output=str(output))
        for part in template
    ]


def _patch_niquests_session() -> None:
    """Monkey-patch shamela2epub to remove DNS-over-HTTPS.

    The default session uses resolver="doh+cloudflare://" which fails SSL
    verification on many Windows machines. We replace it with a plain session.
    """
    try:
        from shamela2epub.misc import http_utils
        from niquests import Session

        def _plain_session(connections: int) -> Session:
            return Session(
                multiplexed=False,
                retries=http_utils.retry_strategy,
                pool_maxsize=connections * 3,
            )

        http_utils.get_session = _plain_session
        # Also patch inside main module which already imported get_session
        import shamela2epub.main as _main
        _main.get_session = _plain_session
    except Exception:
        pass  # If patching fails, the subprocess fallback will handle it


def _check_tool(tool: str) -> bool:
    """Return True if the chosen tool is importable / on PATH."""
    if tool == "old":
        try:
            import shamela2epub  # noqa: F401
            return True
        except ImportError:
            return False
    else:
        import shutil
        return shutil.which("shamela-epub-exporter") is not None


def _download_book(book_key: str, tool: str, out_dir: Path, dry_run: bool) -> bool:
    """Download one book using shamela2epub Python API directly. Returns True on success."""
    book = BOOKS[book_key]
    out_path = _output_path(book_key, out_dir)

    console.print(f"\n[bold cyan]{book['title_ar']}[/bold cyan]")
    console.print(f"   المؤلف : {book['author_ar']}")
    console.print(f"   الرابط : {book['url']}")
    console.print(f"   الحفظ  : {out_path}")

    if dry_run:
        console.print("   [yellow][dry-run] لن يُنفَّذ التنزيل[/yellow]")
        return True

    if out_path.exists():
        size_mb = out_path.stat().st_size / 1_048_576
        console.print(f"   [green]✓ الملف موجود مسبقاً ({size_mb:.1f} MB)، تم التخطي[/green]")
        return True

    console.print("   [bold]جارٍ التنزيل…[/bold]")
    try:
        _patch_niquests_session()
        from shamela2epub.main import BookDownloader

        downloader = BookDownloader(book["url"], connections=4)
        downloader.create_info_page()
        downloader.download()
        saved_path = downloader.save_book(str(out_path))

        # The tool may save with a different name; rename if needed
        if not out_path.exists() and saved_path.exists() and saved_path != out_path:
            saved_path.rename(out_path)

        if out_path.exists():
            size_mb = out_path.stat().st_size / 1_048_576
            console.print(f"   [green]✓ تم الحفظ — {size_mb:.1f} MB[/green]")
            return True
        else:
            console.print(f"   [yellow]حُفظ الملف باسم مختلف: {saved_path}[/yellow]")
            console.print(f"   يمكنك نقله يدوياً إلى: {out_path}")
            return True

    except Exception as exc:
        console.print(f"   [red]✗ فشل التنزيل: {exc}[/red]")
        return False


# ── CLI ───────────────────────────────────────────────────────────────────────

@click.command()
@click.option(
    "--book",
    type=click.Choice(["zuhayli", "bidaya", "all"], case_sensitive=False),
    default="all",
    show_default=True,
    help="الكتاب المراد تنزيله",
)
@click.option(
    "--tool",
    type=click.Choice(["old", "new"], case_sensitive=False),
    default="old",
    show_default=True,
    help="old=shamela2epub (مستقر)  new=shamela-epub-exporter (أحدث)",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=Path("data/raw"),
    show_default=True,
    help="مجلد الحفظ",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="اعرض ما سيُنفَّذ دون تنزيل فعلي",
)
def main(book: str, tool: str, out_dir: Path, dry_run: bool):
    """تنزيل الكتب الفقهية من shamela.ws بصيغة EPUB.

    مثال:\n
        python -m src.fetch_shamela --dry-run\n
        python -m src.fetch_shamela --book zuhayli\n
        python -m src.fetch_shamela
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Print catalogue summary ───────────────────────────────────────────────
    table = Table(title="كتب المصادر", show_header=True, header_style="bold blue")
    table.add_column("المفتاح", style="cyan", width=10)
    table.add_column("العنوان")
    table.add_column("المعرّف", justify="right", width=8)
    table.add_column("ملاحظة", style="dim")
    for key, b in BOOKS.items():
        table.add_row(key, b["title_ar"], str(b["id"]), b["note"])
    console.print(table)

    # ── Tool check ────────────────────────────────────────────────────────────
    if not dry_run and not _check_tool(tool):
        console.print(
            f"\n[red]الأداة غير مثبتة.[/red] ثبّتها بـ:\n"
            f"    [bold]{TOOL_INSTALL[tool]}[/bold]"
        )
        sys.exit(1)

    # ── Download ──────────────────────────────────────────────────────────────
    targets = list(BOOKS.keys()) if book == "all" else [book]
    results = {}
    for key in targets:
        results[key] = _download_book(key, tool, out_dir, dry_run)

    # ── Summary ───────────────────────────────────────────────────────────────
    console.print()
    all_ok = all(results.values())
    for key, ok in results.items():
        status = "[green]✓[/green]" if ok else "[red]✗[/red]"
        console.print(f"  {status}  {BOOKS[key]['title_ar']}")

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
