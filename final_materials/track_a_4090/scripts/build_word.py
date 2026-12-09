"""Convert the Track A Markdown documents to Word (.docx).

pandoc does the conversion (LaTeX math becomes native Word equations); python-docx then sets Chinese fonts,
table borders, image widths and figure captions.  Output goes to ../word/.

Usage (from anywhere):  python final_materials/track_a_4090/scripts/build_word.py
Requires pandoc on PATH or at D:/anaconda/Scripts/pandoc.exe, and python-docx.
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "word"
DOCS = ["report.md", "appendix.md", "README.md", "data_sources.md", "experiment_coverage.md",
        "contributions.md", "code_index.md", "figure_sources.md"]
PANDOC = shutil.which("pandoc") or "D:/anaconda/Scripts/pandoc.exe"
CJK, LATIN, MONO = "Microsoft YaHei", "Calibri", "Consolas"
MAX_W = Cm(16.0)


def fig_titles():
    """Figure id -> short description, from the table in figure_sources.md."""
    t = {}
    for line in (ROOT / "figure_sources.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*([FE]\d+b?)\s*\|\s*([^|]+?)\s*\|", line)
        if m:
            t[m.group(1)] = m.group(2)
    return t


def set_font(style_or_run, size=None, bold=None, color=None, mono=False):
    f = style_or_run.font
    f.name = MONO if mono else LATIN
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if color:
        f.color.rgb = RGBColor.from_string(color)
    rpr = style_or_run.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), MONO if mono else LATIN)
    rf.set(qn("w:eastAsia"), CJK)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rf.attrib.pop(qn(a), None)


def reference_doc(path):
    data = subprocess.run([PANDOC, "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout
    path.write_bytes(data)
    d = Document(path)
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for m in ("left_margin", "right_margin"):
        setattr(sec, m, Cm(2.5))
    sec.top_margin = sec.bottom_margin = Cm(2.3)
    st = d.styles
    byname = {x.name.lower(): x for x in st}
    sizes = {"Title": 20, "Heading 1": 16, "Heading 2": 13.5, "Heading 3": 12, "Heading 4": 11}
    for name in ["Normal", "Body Text", "First Paragraph", "Compact", "Block Text", "Title", "Subtitle",
                 "Heading 1", "Heading 2", "Heading 3", "Heading 4", "Image Caption", "Table Caption", "Caption"]:
        s = byname.get(name.lower())
        if s is None:
            continue
        if name in sizes:
            set_font(s, sizes[name], True, "1F3864")
        elif name in ("Image Caption", "Table Caption", "Caption"):
            set_font(s, 9.5, False, "404040")
            s.font.italic = False
        else:
            set_font(s, 10.5)
        pf = s.paragraph_format
        if name.startswith("Heading") or name == "Title":
            pf.space_before, pf.space_after, pf.keep_with_next = Pt(12), Pt(6), True
        elif name in ("Body Text", "First Paragraph", "Normal"):
            pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(6), 1.25
    for name in ("Source Code", "Verbatim Char"):
        if name.lower() in byname:
            set_font(byname[name.lower()], 9, mono=True)
    d.save(path)


def preprocess(md, titles):
    """Turn bare ![F01](...) into a captioned figure '图 F01 系统结构'."""
    def cap(m):
        fid = m.group(1)
        return f"![图 {fid}　{titles.get(fid, '')}]({m.group(2)})"
    md = re.sub(r"!\[([FE]\d+b?)\]\(([^)]+)\)", cap, md)
    md = re.sub(r"(?m)^(!\[.*\))[ \t]*\n(?=!\[)", r"\1\n\n", md)   # each figure its own paragraph -> gets a caption
    # pandoc 2.x's TeX->OMML reader lacks the \bigl/\Bigl sizing commands
    for a, b in ((r"\Bigl(", r"\left("), (r"\Bigr)", r"\right)"), (r"\bigl(", "("), (r"\bigr)", ")")):
        md = md.replace(a, b)
    return md


def border(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "A6A6A6")
        b.append(e)
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(b)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    tcPr.append(s)


def postprocess(path):
    d = Document(path)
    for tbl in d.tables:
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        border(tbl)
        for i, row in enumerate(tbl.rows):
            for cell in row.cells:
                if i == 0:
                    shade(cell, "DCE6F1")
                for p in cell.paragraphs:
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.line_spacing = 1.1
                    for r in p.runs:
                        r.font.size = Pt(9)
                        if i == 0:
                            r.font.bold = True
    for tbl in d.tables:   # breathing room after each table
        nxt = tbl._tbl.getnext()
        if nxt is not None and nxt.tag == qn("w:p"):
            pPr = nxt.get_or_add_pPr()
            sp = pPr.find(qn("w:spacing"))
            if sp is None:
                sp = OxmlElement("w:spacing"); pPr.append(sp)
            sp.set(qn("w:before"), "160")
    for shp in d.inline_shapes:
        if shp.width > MAX_W:
            ratio = MAX_W / shp.width
            shp.width, shp.height = int(shp.width * ratio), int(shp.height * ratio)
    for p in d.paragraphs:
        if p._p.xpath(".//pic:pic"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if p.style.name in ("Image Caption", "Table Caption"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    d.save(path)


def main():
    OUT.mkdir(exist_ok=True)
    titles = fig_titles()
    with tempfile.TemporaryDirectory() as td:
        ref = Path(td) / "ref.docx"
        reference_doc(ref)
        for name in DOCS:
            src = ROOT / name
            tmp = Path(td) / name
            tmp.write_text(preprocess(src.read_text(encoding="utf-8"), titles), encoding="utf-8")
            dst = OUT / (src.stem + ".docx")
            subprocess.run([PANDOC, str(tmp), "-f", "markdown",
                            "-t", "docx", "--reference-doc", str(ref), "--resource-path", str(ROOT),
                            "-o", str(dst)], check=True, cwd=ROOT)
            postprocess(dst)
            print("[docx]", dst.relative_to(ROOT))


if __name__ == "__main__":
    main()
