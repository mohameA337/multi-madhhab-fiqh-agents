# -*- coding: utf-8 -*-
"""
Pydantic v2 schema for masail_master.jsonl records.

All text fields are Arabic. JSON serialisation uses orjson so Arabic characters
are never ASCII-escaped (no \\uXXXX). The CLI validates a JSONL file and prints
a rich summary of any errors.

Usage:
    python -m src.schema inspect data/master/sample_records.jsonl
    python -m src.schema inspect data/master/masail_master.jsonl --strict
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

# ── Force UTF-8 on Windows ────────────────────────────────────────────────────
if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from typing import Literal

import click
import orjson
from pydantic import BaseModel, Field, field_validator, model_validator
from rich.console import Console
from rich.table import Table

console = Console(highlight=False)

def rprint(*args, **kwargs):
    console.print(*args, **kwargs)

# ---------------------------------------------------------------------------
# Literals
# ---------------------------------------------------------------------------

DalilType = Literal[
    "quran",
    "sunnah",
    "ijma",
    "qiyas",
    "istihsan",
    "istishab",
    "maslaha",
    "urf",
    "other",
]

MadhabKey = Literal["hanafi", "maliki", "shafii", "hanbali"]

PositionStatus = Literal[
    "established",
    "disputed_within_school",
    "no_clear_position",
    "inferred_by_analogy",
]

# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class Dalil(BaseModel):
    """A single piece of evidence (دليل).

    Examples
    --------
    Quran verse:   type="quran",  source="البقرة: 222"
    Hadith:        type="sunnah", source="صحيح البخاري، كتاب الطهارة"
    Consensus:     type="ijma",   source=None
    """

    type: DalilType
    text: str = Field(..., description="نص الدليل باللغة العربية")
    source: str | None = Field(
        default=None,
        description="مصدر الدليل، مثل: صحيح البخاري أو البقرة: 185",
    )

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("نص الدليل لا يمكن أن يكون فارغاً")
        return v.strip()


class SchoolPosition(BaseModel):
    """Ruling + evidence + reasoning for one madhhab on a single masʾala."""

    hukm: str = Field(..., description="الحكم الشرعي باللغة العربية")
    dalil: list[Dalil] = Field(default_factory=list, description="أدلة الحكم")
    istidlal: str = Field(..., description="وجه الاستدلال باللغة العربية")
    conditions: list[str] = Field(
        default_factory=list,
        description="شروط أو قيود الحكم",
    )
    position_status: PositionStatus = Field(
        default="established",
        description="مدى وضوح الموقف في المذهب",
    )

    @field_validator("hukm", "istidlal")
    @classmethod
    def strip_arabic_fields(cls, v: str) -> str:
        return v.strip()

    @model_validator(mode="after")
    def no_clear_position_has_empty_dalil(self) -> SchoolPosition:
        """When status is no_clear_position, dalil and istidlal can be empty."""
        if self.position_status == "no_clear_position":
            # Allow empty istidlal for this status only
            pass
        return self


class MasalaRecord(BaseModel):
    """Master record for a single fiqh question (مسألة).

    One record covers all four schools. Written to masail_master.jsonl.
    """

    id: str = Field(
        ...,
        pattern=r"^masala_\d{5}$",
        description="معرّف فريد، مثال: masala_00042",
    )
    masala_ar: str = Field(..., description="صياغة المسألة باللغة العربية")
    masala_en: str | None = Field(
        default=None,
        description="ترجمة المسألة إلى الإنجليزية (اختياري)",
    )
    chapter: str = Field(..., description="الباب الفقهي، مثال: الطهارة")
    subchapter: str | None = Field(
        default=None,
        description="الفصل الفرعي، مثال: الوضوء",
    )
    positions: dict[MadhabKey, SchoolPosition] = Field(
        ...,
        description="مواقف المذاهب الأربعة",
    )
    ikhtilaf_root: str | None = Field(
        default=None,
        description="سبب الخلاف الأصولي مستخرج من بداية المجتهد",
    )
    source: dict = Field(
        ...,
        description='مصدر الاستخراج، مثال: {"primary": "الزحيلي ج1 ص45"}',
    )
    validated: bool = Field(
        default=False,
        description="هل خضع السجل للمراجعة البشرية؟",
    )
    validation_notes: str | None = Field(
        default=None,
        description="ملاحظات المراجع البشري",
    )

    @field_validator("masala_ar", "chapter")
    @classmethod
    def strip_arabic(cls, v: str) -> str:
        return v.strip()

    @model_validator(mode="after")
    def all_four_schools_present(self) -> MasalaRecord:
        required = {"hanafi", "maliki", "shafii", "hanbali"}
        missing = required - set(self.positions.keys())
        if missing:
            raise ValueError(
                f"السجل يجب أن يحتوي على مواقف المذاهب الأربعة. المذاهب الناقصة: {missing}"
            )
        return self


# ---------------------------------------------------------------------------
# JSON helpers — always use orjson so Arabic is never ASCII-escaped
# ---------------------------------------------------------------------------


def dumps_arabic(obj) -> bytes:
    """Serialise to JSON bytes, preserving Arabic characters as-is."""
    return orjson.dumps(obj, option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS)


def loads(data: str | bytes) -> dict:
    return orjson.loads(data)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@click.group()
def cli():
    """أدوات التحقق من صحة بيانات المسائل الفقهية"""


@cli.command("inspect")
@click.argument("jsonl_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--strict",
    is_flag=True,
    default=False,
    help="أوقف التنفيذ عند أول خطأ (بدلاً من إكمال الفحص)",
)
@click.option(
    "--show-valid",
    is_flag=True,
    default=False,
    help="اعرض السجلات الصحيحة أيضاً (افتراضياً: الأخطاء فقط)",
)
def inspect_cmd(jsonl_path: Path, strict: bool, show_valid: bool):
    """تحقق من صحة كل سجل في ملف JSONL وأظهر ملخصاً.

    مثال:\n
        python -m src.schema inspect data/master/sample_records.jsonl
    """
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    lines = [l for l in lines if l.strip()]  # skip blank lines

    total = len(lines)
    errors: list[tuple[int, str, str]] = []  # (line_no, record_id, error_msg)
    valid_ids: list[str] = []

    with console.status(f"[bold green]جارٍ فحص {total} سجل...[/bold green]"):
        for i, line in enumerate(lines, start=1):
            try:
                raw = orjson.loads(line)
            except Exception as exc:
                errors.append((i, "—", f"خطأ في تحليل JSON: {exc}"))
                if strict:
                    break
                continue

            try:
                record = MasalaRecord.model_validate(raw)
                valid_ids.append(record.id)
            except Exception as exc:
                record_id = raw.get("id", "—")
                errors.append((i, record_id, str(exc)))
                if strict:
                    break

    # ── Summary ─────────────────────────────────────────────────────────────
    n_valid = len(valid_ids)
    n_errors = len(errors)

    rprint()
    rprint(f"[bold]الملف:[/bold] {jsonl_path}")
    rprint(f"[bold]إجمالي السجلات:[/bold] {total}")
    rprint(f"[green]صحيح:[/green] {n_valid}   [red]أخطاء:[/red] {n_errors}")
    rprint()

    if show_valid and valid_ids:
        rprint("[green]السجلات الصحيحة:[/green]", "  ".join(valid_ids))
        rprint()

    if errors:
        table = Table(
            title="[red]أخطاء التحقق[/red]",
            show_header=True,
            header_style="bold red",
        )
        table.add_column("السطر", justify="right", style="dim", width=6)
        table.add_column("المعرّف", style="cyan", width=18)
        table.add_column("الخطأ")

        for line_no, rec_id, msg in errors:
            table.add_row(str(line_no), rec_id, msg)

        console.print(table)
        sys.exit(1)
    else:
        rprint("[bold green]✓ جميع السجلات صحيحة[/bold green]")


# Allow: python -m src.schema inspect ...
if __name__ == "__main__":
    cli()
