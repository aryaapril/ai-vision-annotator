"""Build the submission report (Word) from docs/report.md.

    python scripts/build_report.py                # -> docs/report.docx
    python scripts/build_report.py --out X.docx

docs/report.md stays the single editable source: edit it (e.g. fill the
placeholders from eval/results/summary.md) and re-run this script. Supports the
Markdown subset the report uses: headings, paragraphs, **bold**, *italic*,
`code`, [links](url), bullet / numbered lists (one nesting level), tables,
fenced code blocks, block quotes and images (![caption](path), relative to docs/).
Requires: pip install python-docx
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401  (A4 portrait is the default below)
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FONT, MONO = "Calibri", "Consolas"
ACCENT = RGBColor(0x2F, 0x6F, 0xE4)
MUTED = RGBColor(0x5D, 0x65, 0x78)
TEXT_WIDTH_CM = 17.0


# ------------------------------------------------------------------ styles
def setup(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
    st = doc.styles
    normal = st["Normal"]
    normal.font.name, normal.font.size = FONT, Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for name, size, before, after, color in (("Title", 24, 0, 6, ACCENT), ("Heading 1", 16, 18, 6, ACCENT),
                                             ("Heading 2", 13, 12, 4, None), ("Heading 3", 11.5, 10, 3, None)):
        s = st[name]
        s.font.name, s.font.size, s.font.bold = FONT, Pt(size), True
        s.font.color.rgb = color or RGBColor(0x17, 0x1B, 0x26)
        rf = s.element.get_or_add_rPr().get_or_add_rFonts()
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(attr), FONT)
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if rf.get(qn(attr)) is not None:
                del rf.attrib[qn(attr)]
        pf = s.paragraph_format
        pf.space_before, pf.space_after, pf.keep_with_next = Pt(before), Pt(after), True
    for name in ("List Bullet", "List Bullet 2", "List Number"):
        st[name].paragraph_format.space_after = Pt(3)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _field(footer, "PAGE")


def _field(par, code: str) -> None:
    run = par.add_run()
    for tag, text in (("begin", None), (None, code), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    run.font.size, run.font.color.rgb = Pt(9), MUTED


def _shade(el, fill: str) -> None:
    pr = el.get_or_add_tcPr() if el.tag.endswith("tc") else el.get_or_add_pPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), fill)
    pr.append(sh)


# ------------------------------------------------------------------ inline markdown
TOKEN = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*]))")


def inline(par, text: str, size: float | None = None, italic: bool = False, color=None) -> None:
    for part in TOKEN.split(text):
        if not part:
            continue
        run_kw = {}
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run(part[2:-2].replace("`", "")); run_kw["bold"] = True
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = MONO; r.font.size = Pt((size or 11) - 1.5)
        elif part.startswith("[") and "](" in part:
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", part).groups()
            r = par.add_run(label if label.startswith("http") or not url.startswith("http") else f"{label} ({url})")
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = par.add_run(part[1:-1]); run_kw["italic"] = True
        else:
            r = par.add_run(part)
        r.bold = run_kw.get("bold") or None
        r.italic = run_kw.get("italic") or italic or None
        if size and r.font.name != MONO:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color


# ------------------------------------------------------------------ blocks
def table(doc: Document, rows: list[list[str]]) -> None:
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    plain = [[re.sub(r"[*`]", "", c) for c in r] for r in rows]
    weights = [max(6, max(min(len(r[c]), 60) for r in plain)) for c in range(ncol)]
    widths = [TEXT_WIDTH_CM * w / sum(weights) for w in weights]
    # No column narrower than its longest single word (else "Section" wraps as "Sectio|n").
    floor = [0.24 * max((len(w) for r in plain for w in r[c].split()), default=4) + 0.4 for c in range(ncol)]
    for _ in range(3):
        short = [j for j in range(ncol) if widths[j] < floor[j]]
        if not short:
            break
        extra = sum(floor[j] - widths[j] for j in short)
        rest = [j for j in range(ncol) if j not in short]
        for j in short:
            widths[j] = floor[j]
        tot = sum(widths[j] for j in rest)
        for j in rest:
            widths[j] -= extra * widths[j] / tot
    small = 9 if ncol >= 5 else 9.5
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            # keep short tables on one page (no header stranded at a page end)
            p.paragraph_format.keep_with_next = len(rows) <= 12 and i < len(rows) - 1
            inline(p, text.strip(), size=small)
            if i == 0:
                for r in p.runs:
                    r.bold = True
                _shade(cell._tc, "E8EEFB")
    for i, row in enumerate(t.rows):  # a row never breaks across pages; long tables repeat their header
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
    for j, w in enumerate(widths):  # column widths too (Word honours cells, LibreOffice/Google honour grid)
        t.columns[j].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def code_block(doc: Document, lines: list[str]) -> None:
    longest = max((len(l) for l in lines), default=1)
    size = min(9.0, max(6.0, 0.95 * TEXT_WIDTH_CM / 2.54 * 72 / (0.6 * longest)))  # fit the widest line
    for k, line in enumerate(lines):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_after = pf.space_before = Pt(0)
        pf.line_spacing = 1.0
        pf.keep_with_next = k < len(lines) - 1
        r = p.add_run(line or " ")
        r.font.name, r.font.size = MONO, Pt(size)
        r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), MONO)
        _shade(p._p, "F2F4F8")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def image(doc: Document, src: Path, caption: str) -> None:
    if not src.exists():
        p = doc.add_paragraph()
        inline(p, f"[missing figure: {src.name}]", italic=True, color=RGBColor(0xD2, 0x3C, 0x42))
        return
    from PIL import Image as PILImage

    w, h = PILImage.open(src).size
    width = min(TEXT_WIDTH_CM, 11.5 * w / h)  # keep tall images from filling the page
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(src), width=Cm(width))
    if caption:
        c = doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        inline(c, caption, size=9, italic=True, color=MUTED)


def restart_numbering(doc: Document, par) -> None:
    """Start this numbered list at 1 (python-docx otherwise continues one global count)."""
    numbering = doc.part.numbering_part.numbering_definitions._numbering
    style_num = doc.styles["List Number"].element.pPr.numPr.numId.val
    abstract = numbering.num_having_numId(style_num).abstractNumId.val
    num = numbering.add_num(abstract)
    num.add_lvlOverride(ilvl=0).add_startOverride(1)
    numpr = par._p.get_or_add_pPr().get_or_add_numPr()
    numpr.get_or_add_ilvl().val = 0
    numpr.get_or_add_numId().val = num.numId


def build(md: Path, out: Path) -> int:
    doc = Document()
    setup(doc)
    lines = md.read_text(encoding="utf-8").splitlines()
    i, placeholders = 0, 0
    para: list[str] = []
    in_numbered = False

    def flush():
        if para:
            text = " ".join(s.strip() for s in para)
            p = doc.add_paragraph()
            inline(p, text)
            if re.fullmatch(r"\*\*[^*]+\*\*", text):  # run-in heading such as **Interpretation.**
                p.paragraph_format.keep_with_next = True
            para.clear()

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        placeholders += line.count("⟨")
        if not s or s == "---":
            flush()
        elif s.startswith("```"):
            flush()
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            code_block(doc, lines[i + 1:j])
            i = j
        elif s.startswith("#"):
            flush()
            level = len(s) - len(s.lstrip("#"))
            text = s[level:].strip()
            if level == 1:
                doc.add_paragraph(text, style="Title")
            else:
                inline(doc.add_heading(level=min(level - 1, 3)), text)
        elif s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"\s*:?-{3,}:?\s*", c) for c in cells):
                    rows.append(cells)
                placeholders += lines[i].count("⟨")
                i += 1
            table(doc, rows)
            in_numbered = False
            continue
        elif m := re.match(r"!\[([^\]]*)\]\(([^)]+)\)", s):
            flush()
            image(doc, (md.parent / m.group(2)).resolve(), m.group(1))
        elif m := re.match(r"^(\s*)([*-]|\d+\.)\s+(.*)", line):
            flush()
            indent, marker, text = m.groups()
            while i + 1 < len(lines) and lines[i + 1].startswith("  ") and not re.match(r"^\s*([*-]|\d+\.)\s", lines[i + 1]) \
                    and lines[i + 1].strip():
                i += 1
                text += " " + lines[i].strip()
                placeholders += lines[i].count("⟨")
            style = "List Number" if marker[0].isdigit() else ("List Bullet 2" if len(indent) >= 2 else "List Bullet")
            p = doc.add_paragraph(style=style)
            inline(p, text)
            if style == "List Number" and not in_numbered:
                restart_numbering(doc, p)
            in_numbered = style == "List Number"
            i += 1
            continue
        elif s.startswith(">"):
            flush()
            p = doc.add_paragraph()
            inline(p, s.lstrip("> ").strip(), size=9.5, italic=True, color=MUTED)
        else:
            para.append(line)
        in_numbered = False  # any other block ends a numbered list (list items are contiguous)
        i += 1
    flush()
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return placeholders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=str(ROOT / "docs" / "report.md"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "report.docx"))
    a = ap.parse_args()
    n = build(Path(a.md), Path(a.out))
    print(f"wrote {a.out}")
    if n:
        print(f"note: {n} placeholder(s) still to fill from eval/results/summary.md")


if __name__ == "__main__":
    main()
