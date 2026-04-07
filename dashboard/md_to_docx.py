"""
Convert Phase1_Submission.md to Phase1_Submission.docx
Run: python dashboard/md_to_docx.py
"""

import re
from pathlib import Path
from docx import Document
from docx.shared import Pt, RGBColor, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

MD_PATH  = Path(__file__).parent.parent / "Phase1_Submission.md"
OUT_PATH = Path(__file__).parent.parent / "Phase1_Submission.docx"
ARCH_IMG = Path(__file__).parent / "architecture_diagram.png"

# ── Colour palette ────────────────────────────────────────────────────────
CLR_TITLE   = RGBColor(0x1a, 0x1a, 0x2e)   # dark navy
CLR_H1      = RGBColor(0x1a, 0x6b, 0x8a)   # teal  (section headers)
CLR_H2      = RGBColor(0x2d, 0x8a, 0x4e)   # green (sub-headers)
CLR_H3      = RGBColor(0x7b, 0x3f, 0xa0)   # purple
CLR_CODE    = RGBColor(0xc0, 0x39, 0x2b)   # red
CLR_TH_BG   = RGBColor(0x1a, 0x6b, 0x8a)   # table header bg (teal)
CLR_ALT_BG  = RGBColor(0xeb, 0xf5, 0xfb)   # alternating row bg
CLR_BODY    = RGBColor(0x1a, 0x1a, 0x1a)


def set_cell_bg(cell, rgb: RGBColor):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    hex_color = f"{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tcPr.append(shd)


def set_cell_border(cell, sides=("top","bottom","left","right"), size=4, color="1A6B8A"):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side in sides:
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"),   "single")
        el.set(qn("w:sz"),    str(size))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def add_horizontal_rule(doc):
    p    = doc.add_paragraph()
    pPr  = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"),   "single")
    bottom.set(qn("w:sz"),    "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "1A6B8A")
    pBdr.append(bottom)
    pPr.append(pBdr)
    p.paragraph_format.space_after = Pt(4)


def add_title_block(doc):
    doc.add_paragraph()   # top margin
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("TNSDC Naan Mudhalvan 2026 Advanced AI/ML Hackathon")
    run.bold      = True
    run.font.size = Pt(18)
    run.font.color.rgb = CLR_TITLE

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run("Phase 1 — Idea Scoping Template")
    r2.font.size = Pt(14)
    r2.font.color.rgb = CLR_H1
    r2.bold = True

    p3 = doc.add_paragraph()
    p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r3 = p3.add_run("PS 09 – Pilgrim Footfall Prediction")
    r3.font.size = Pt(12)
    r3.font.color.rgb = CLR_H2
    r3.bold = True
    add_horizontal_rule(doc)


def styled_heading(doc, text, level):
    p   = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    if level == 1:
        run.font.size      = Pt(14)
        run.font.color.rgb = CLR_H1
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after  = Pt(4)
        add_horizontal_rule(doc)
    elif level == 2:
        run.font.size      = Pt(12)
        run.font.color.rgb = CLR_H2
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after  = Pt(3)
    elif level == 3:
        run.font.size      = Pt(11)
        run.font.color.rgb = CLR_H3
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after  = Pt(2)


def add_code_block(doc, text):
    lines = text.strip().split("\n")
    for line in lines:
        p   = doc.add_paragraph()
        run = p.add_run(line if line.strip() else " ")
        run.font.name       = "Courier New"
        run.font.size       = Pt(9)
        run.font.color.rgb  = CLR_CODE
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after  = Pt(0)
        p.paragraph_format.left_indent  = Cm(1)


def add_table(doc, rows_data, has_header=True):
    if not rows_data:
        return
    ncols = max(len(r) for r in rows_data)
    table = doc.add_table(rows=len(rows_data), cols=ncols)
    table.style = "Table Grid"

    for i, row_vals in enumerate(rows_data):
        row = table.rows[i]
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p    = cell.paragraphs[0]
            run  = p.add_run(val.strip())
            run.font.size = Pt(9.5)

            if has_header and i == 0:
                run.bold           = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                set_cell_bg(cell, CLR_TH_BG)
            elif i % 2 == 0:
                set_cell_bg(cell, CLR_ALT_BG)

            set_cell_border(cell)

    doc.add_paragraph()


def add_bullet(doc, text, level=0):
    style = "List Bullet" if level == 0 else "List Bullet 2"
    try:
        p = doc.add_paragraph(style=style)
    except Exception:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.8 + level * 0.6)
    run = p.add_run(text)
    run.font.size = Pt(10.5)
    run.font.color.rgb = CLR_BODY
    p.paragraph_format.space_after = Pt(2)


def add_normal(doc, text):
    p   = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size      = Pt(10.5)
    run.font.color.rgb = CLR_BODY
    p.paragraph_format.space_after = Pt(4)


def parse_inline(run, text):
    """Apply bold (**text**) and code (`text`) inline formatting."""
    # simplified: just set text; full inline parsing below
    run.text = text


def add_paragraph_with_inline(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    # Split on bold markers
    parts = re.split(r'(\*\*[^*]+\*\*|`[^`]+`)', text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            run = p.add_run(part[2:-2])
            run.bold           = True
            run.font.size      = Pt(10.5)
            run.font.color.rgb = CLR_BODY
        elif part.startswith("`") and part.endswith("`"):
            run = p.add_run(part[1:-1])
            run.font.name      = "Courier New"
            run.font.size      = Pt(9.5)
            run.font.color.rgb = CLR_CODE
        else:
            run = p.add_run(part)
            run.font.size      = Pt(10.5)
            run.font.color.rgb = CLR_BODY


# ── Main parser ───────────────────────────────────────────────────────────

def convert():
    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin    = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin   = Cm(2.5)
        section.right_margin  = Cm(2.5)

    # Default font
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)

    add_title_block(doc)

    md_text = MD_PATH.read_text(encoding="utf-8")
    lines   = md_text.split("\n")

    i = 0
    skip_title_block = True   # skip first 4 lines (already rendered)
    in_code   = False
    code_buf  = []
    in_table  = False
    table_buf = []

    while i < len(lines):
        line = lines[i]

        # ── Skip the top title block (already added) ──
        if skip_title_block:
            if line.startswith("### PS 09"):
                skip_title_block = False
            i += 1
            continue

        # ── Code block ──────────────────────────────
        if line.startswith("```"):
            if not in_code:
                in_code  = True
                code_buf = []
            else:
                in_code = False
                add_code_block(doc, "\n".join(code_buf))
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        # ── Table ────────────────────────────────────
        if line.startswith("|"):
            if not in_table:
                in_table  = True
                table_buf = []
            # Skip separator rows |---|---|
            if re.match(r"^\|[\s\-|]+\|$", line):
                i += 1
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            table_buf.append(cells)
            i += 1
            continue
        else:
            if in_table:
                add_table(doc, table_buf)
                table_buf = []
                in_table  = False

        # ── Headings ─────────────────────────────────
        if line.startswith("#### "):
            styled_heading(doc, line[5:].strip(), 3)
        elif line.startswith("### "):
            styled_heading(doc, line[4:].strip(), 3)
        elif line.startswith("## "):
            styled_heading(doc, line[3:].strip(), 2)
        elif line.startswith("# "):
            styled_heading(doc, line[2:].strip(), 1)

        # ── Horizontal rule ───────────────────────────
        elif line.strip() == "---":
            add_horizontal_rule(doc)

        # ── Bullet points ─────────────────────────────
        elif re.match(r"^- ", line):
            text = line[2:].strip()
            # Strip inline bold for bullets
            text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
            text = re.sub(r"`([^`]+)`", r"\1", text)
            add_bullet(doc, text, level=0)

        elif re.match(r"^  - ", line):
            text = line[4:].strip()
            text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
            add_bullet(doc, text, level=1)

        # ── Architecture diagram ──────────────────────
        elif "architecture_diagram.png" in line or "architecture_diagram" in line.lower():
            if ARCH_IMG.exists():
                doc.add_paragraph()
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run()
                run.add_picture(str(ARCH_IMG), width=Inches(6.2))
                cap = doc.add_paragraph("Figure 1: System Architecture — 6-Layer Pipeline")
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.runs[0].font.size      = Pt(9)
                cap.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)
                cap.runs[0].italic         = True

        # ── Normal paragraph ──────────────────────────
        elif line.strip():
            # Strip leading * for italic-only lines
            clean = re.sub(r"^\*([^*]+)\*$", r"\1", line.strip())
            add_paragraph_with_inline(doc, clean)

        i += 1

    # flush any trailing table
    if in_table and table_buf:
        add_table(doc, table_buf)

    doc.save(str(OUT_PATH))
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    convert()
