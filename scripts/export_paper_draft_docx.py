#!/usr/bin/env python3
"""Export 论文/论文初稿.md to DOCX with Chinese thesis-style layout."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "论文" / "论文初稿.md"
OUT_PROJECT = ROOT / "论文" / "导出" / "论文初稿-v0.10.docx"
OUT_DESKTOP = Path.home() / "Desktop" / "论文初稿-v0.10.docx"

# ── 排版参数（中文硕士论文常用） ─────────────────────────────
BODY_FONT_CN = "宋体"
BODY_FONT_EN = "Times New Roman"
HEADING_FONT = "黑体"
CODE_FONT = "Consolas"
BODY_SIZE = Pt(12)          # 小四
TABLE_SIZE = Pt(10.5)       # 五号
CAPTION_SIZE = Pt(10.5)
CODE_SIZE = Pt(10.5)
HEADING_SIZES = {1: Pt(16), 2: Pt(14), 3: Pt(12)}  # 三/四/小四
MARGIN = Cm(2.5)
FIRST_LINE_INDENT = Cm(0.74)  # 约 2 个汉字
LINE_SPACING = 1.5


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_run_font(run, size: Pt = BODY_SIZE, bold: bool = False, cn: str = BODY_FONT_CN) -> None:
    run.font.name = BODY_FONT_EN
    run.font.size = size
    run.font.bold = bold
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.get_or_add_rFonts()
    r_fonts.set(qn("w:ascii"), BODY_FONT_EN)
    r_fonts.set(qn("w:hAnsi"), BODY_FONT_EN)
    r_fonts.set(qn("w:eastAsia"), cn)


def apply_body_paragraph_format(p, *, indent: bool = True, align_center: bool = False) -> None:
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = LINE_SPACING
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = FIRST_LINE_INDENT if indent else Cm(0)
    if align_center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def apply_heading_style(style, level: int) -> None:
    style.font.name = HEADING_FONT
    style._element.rPr.rFonts.set(qn("w:eastAsia"), HEADING_FONT)
    style.font.size = HEADING_SIZES.get(level, Pt(12))
    style.font.bold = True
    pf = style.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = LINE_SPACING
    pf.space_before = Pt(12 if level == 1 else 6)
    pf.space_after = Pt(6 if level == 1 else 3)
    pf.keep_with_next = True


def set_doc_defaults(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = MARGIN
    section.bottom_margin = MARGIN
    section.left_margin = MARGIN
    section.right_margin = MARGIN

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT_EN
    normal.font.size = BODY_SIZE
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT_CN)
    apply_body_paragraph_format(normal, indent=True)

    for level in (1, 2, 3):
        apply_heading_style(doc.styles[f"Heading {level}"], level)

    list_style = doc.styles["List Number"]
    list_style.font.name = BODY_FONT_EN
    list_style.font.size = BODY_SIZE
    list_style._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT_CN)
    pf = list_style.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = LINE_SPACING
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)


sys.path.insert(0, str(ROOT))
from scripts.formula_plain import latex_to_plain  # noqa: E402


def strip_md_inline(text: str) -> str:
    text = latex_to_plain(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = text.replace("`", "")
    return text


def add_rich_paragraph(
    doc: Document,
    text: str,
    style: str | None = None,
    *,
    indent: bool = True,
    center: bool = False,
    hanging: bool = False,
) -> None:
    p = doc.add_paragraph(style=style)
    parts = re.split(r"(\*\*.+?\*\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            run = p.add_run(part[2:-2])
            set_run_font(run, bold=True)
        elif part:
            run = p.add_run(part)
            set_run_font(run)
    if style != "List Number":
        apply_body_paragraph_format(p, indent=indent, align_center=center)
    if hanging:
        pf = p.paragraph_format
        pf.first_line_indent = Cm(-0.74)
        pf.left_indent = Cm(0.74)


def _is_algorithm_block(code_lines: list[str]) -> bool:
    for line in code_lines[:3]:
        if line.strip().startswith("算法"):
            return True
    return False


def add_code_block(doc: Document, code_lines: list[str]) -> None:
    """伪代码/算法左对齐；单行公式可略缩进，不居中。"""
    if not code_lines:
        return
    is_algo = _is_algorithm_block(code_lines)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0.74) if is_algo else Cm(0)
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.space_before = Pt(6)
    pf.space_after = Pt(6)

    if is_algo:
        # 首行「算法 N …」加粗，其余等宽
        title = code_lines[0]
        body = code_lines[1:]
        run_title = p.add_run(title + ("\n" if body else ""))
        run_title.font.name = CODE_FONT
        run_title.font.size = CODE_SIZE
        run_title.bold = True
        run_title._element.rPr.rFonts.set(qn("w:eastAsia"), HEADING_FONT)
        if body:
            run_body = p.add_run("\n".join(body))
            run_body.font.name = CODE_FONT
            run_body.font.size = CODE_SIZE
            run_body._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT_CN)
    else:
        run = p.add_run("\n".join(code_lines))
        run.font.name = CODE_FONT
        run.font.size = CODE_SIZE
        run._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT_CN)


IMG_RE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]+)\)\s*$")
REF_RE = re.compile(r"^\[\d+\]\s")


def add_image(doc: Document, alt: str, rel_path: str, root: Path) -> None:
    img_path = (root / rel_path).resolve()
    if not img_path.exists():
        add_rich_paragraph(doc, f"[图片缺失: {rel_path}]", indent=False)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(3)
    pf.first_line_indent = Cm(0)
    run = p.add_run()
    run.add_picture(str(img_path), width=Inches(5.8))
    if alt.strip():
        cap = doc.add_paragraph(alt.strip())
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = cap.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.space_after = Pt(6)
        for run in cap.runs:
            set_run_font(run, size=CAPTION_SIZE)


def parse_table_row(line: str) -> list[str]:
    line = line.strip().strip("|")
    return [strip_md_inline(c.strip()) for c in line.split("|")]


def is_table_sep(line: str) -> bool:
    return bool(re.match(r"^\s*\|?[\s\-:|]+\|?\s*$", line))


def format_table_cell(cell, text: str, *, header: bool = False) -> None:
    cell.text = text
    for p in cell.paragraphs:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.space_before = Pt(2)
        pf.space_after = Pt(2)
        for run in p.runs:
            set_run_font(run, size=TABLE_SIZE, bold=header, cn=HEADING_FONT if header else BODY_FONT_CN)


def add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    table = doc.add_table(rows=1, cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hdr = table.rows[0].cells
    for i, h in enumerate(rows[0]):
        format_table_cell(hdr[i], h, header=True)
        set_cell_shading(hdr[i], "D9EAF7")
    for row in rows[1:]:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            format_table_cell(cells[i], value)
    # 表后留白
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(6)
    spacer.paragraph_format.first_line_indent = Cm(0)


def export_md_to_docx(src: Path, out: Path, root: Path | None = None) -> None:
    root = root or src.parent.parent
    lines = src.read_text(encoding="utf-8").splitlines()
    doc = Document()
    set_doc_defaults(doc)

    i = 0
    in_code = False
    code_lines: list[str] = []

    while i < len(lines):
        line = lines[i]

        if line.strip().startswith("```"):
            if in_code:
                add_code_block(doc, code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        if line.strip() == "---":
            i += 1
            continue

        if line.startswith("# "):
            doc.add_heading(strip_md_inline(line[2:].strip()), level=1)
            i += 1
            continue

        if line.startswith("## "):
            doc.add_heading(strip_md_inline(line[3:].strip()), level=2)
            i += 1
            continue

        if line.startswith("### "):
            doc.add_heading(strip_md_inline(line[4:].strip()), level=3)
            i += 1
            continue

        img_match = IMG_RE.match(line.strip())
        if img_match:
            add_image(doc, img_match.group("alt"), img_match.group("path"), root)
            i += 1
            continue

        if line.startswith("> "):
            add_rich_paragraph(doc, strip_md_inline(line[2:].strip()), indent=False)
            i += 1
            continue

        if "|" in line and i + 1 < len(lines) and is_table_sep(lines[i + 1]):
            table_rows = [parse_table_row(line)]
            i += 2
            while i < len(lines) and "|" in lines[i]:
                table_rows.append(parse_table_row(lines[i]))
                i += 1
            add_table(doc, table_rows)
            continue

        stripped = strip_md_inline(line)

        if re.match(r"^\d+\.\s", line):
            add_rich_paragraph(doc, stripped, style="List Number")
            i += 1
            continue

        if REF_RE.match(stripped):
            add_rich_paragraph(doc, stripped, hanging=True)
            i += 1
            continue

        if stripped.startswith("**关键词") or stripped.startswith("关键词"):
            add_rich_paragraph(doc, stripped, indent=False)
            i += 1
            continue

        add_rich_paragraph(doc, stripped)
        i += 1

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)


def main() -> None:
    if not SRC.exists():
        print(f"Missing source: {SRC}", file=sys.stderr)
        sys.exit(1)
    export_md_to_docx(SRC, OUT_PROJECT, ROOT)
    export_md_to_docx(SRC, OUT_DESKTOP, ROOT)
    print(f"Saved {OUT_PROJECT}")
    print(f"Saved {OUT_DESKTOP}")
    print("Layout: 2.5cm margins, 宋体小四, 1.5× spacing; 算法块左对齐")


if __name__ == "__main__":
    main()
