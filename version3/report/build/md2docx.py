# -*- coding: utf-8 -*-
"""md2docx.py — dung file Word (.docx) cho bao cao KHKT tu baocao_khkt.md

Cau truc:
  trang 1  : anh bia (cat tu BIA_KHKT.pdf, khung hoa van) phu kin be rong
  trang 2+ : MUC LUC (so trang that, tab leader cham) + than bai
  chan trang: "Trang X / Y" (danh so lai tu 1 o phan than)

Dung:
  python md2docx.py                 -> pass 1 (so trang = "…")
  python md2docx.py page_map.json   -> pass 2 (dien so trang that)
"""
import os, re, sys, json
import pymupdf
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

REPORT = r"D:\ai_training\version3\report"
MD = os.path.join(REPORT, "baocao.md")
COVER_PDF = os.path.join(REPORT, "template", "BIA_KHKT.pdf")
COVER_PNG = os.path.join(REPORT, "figures", "bia_docx.png")
OUT = os.environ.get("DOCX_OUT", os.path.join(REPORT, "output", "baocao.docx"))

TEXT_W_CM = 17.0          # A4 21cm - 2*2cm
BODY_FONT = "Times New Roman"
BODY_SIZE = 12
SECTION_PAGES = 15        # so trang than bai (dien lai o pass 2)

# ---------------------------------------------------------------- helpers
def slugify(t):
    tone = {"đ": "d", "Đ": "d"}
    s = t.lower()
    for a, b in [("à","a"),("á","a"),("ả","a"),("ã","a"),("ạ","a"),("ă","a"),("ằ","a"),("ắ","a"),("ẳ","a"),("ẵ","a"),("ặ","a"),
                 ("â","a"),("ầ","a"),("ấ","a"),("ẩ","a"),("ẫ","a"),("ậ","a"),("è","e"),("é","e"),("ẻ","e"),("ẽ","e"),("ẹ","e"),
                 ("ê","e"),("ề","e"),("ế","e"),("ể","e"),("ễ","e"),("ệ","e"),("ì","i"),("í","i"),("ỉ","i"),("ĩ","i"),("ị","i"),
                 ("ò","o"),("ó","o"),("ỏ","o"),("õ","o"),("ọ","o"),("ô","o"),("ồ","o"),("ố","o"),("ổ","o"),("ỗ","o"),("ộ","o"),
                 ("ơ","o"),("ờ","o"),("ớ","o"),("ở","o"),("ỡ","o"),("ợ","o"),("ù","u"),("ú","u"),("ủ","u"),("ũ","u"),("ụ","u"),
                 ("ư","u"),("ừ","u"),("ứ","u"),("ử","u"),("ữ","u"),("ự","u"),("ỳ","y"),("ý","y"),("ỷ","y"),("ỹ","y"),("ỵ","y")]:
        s = s.replace(a, b)
    s = s.replace("đ", "d")
    s = re.sub(r"[^a-z0-9\s-]", "", s)
    return re.sub(r"[\s-]+", "-", s).strip("-")


def split_num(text):
    m = re.match(r"^(\d+(?:\.\d+)*\.)\s*(.*)$", text)
    if m:
        return m.group(1), m.group(2).strip()
    m = re.match(r"^(PHẦN\s+\d+)\s*[:.]\s*(.*)$", text, re.I)
    if m:
        return m.group(1).upper() + ":", m.group(2).strip()
    return "", text


def prep_cover_png():
    """Cat trang bia PDF dung khung hoa van -> PNG 200dpi."""
    d = pymupdf.open(COVER_PDF)
    page = d[0]
    PT = 72 / 25.4
    clip = pymupdf.Rect(20.3 * PT, 28.7 * PT, 189.6 * PT, 268.3 * PT)
    page.get_pixmap(dpi=200, clip=clip).save(COVER_PNG)
    return COVER_PNG


# ---------------------------------------------------------------- inline runs
TAG_BOLD = ("<b>", "</b>", "<strong>", "</strong>")
TAG_ITAL = ("<em>", "</em>", "<i>", "</i>")


def _clean_tags(t):
    t = t.replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
    for tag in TAG_BOLD:
        t = t.replace(tag, "**")
    for tag in TAG_ITAL:
        t = t.replace(tag, "*")
    t = re.sub(r"</?(p|span|a|sup|sub|figure|div)[^>]*>", "", t)
    return t


def add_runs(par, text, size=BODY_SIZE, base_bold=False, base_italic=False, mono_size=None):
    """Them run co dinh dang **bold**, *italic*, `code` vao paragraph."""
    parts = re.split(r"(`[^`]*`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            r = par.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(mono_size or (size - 1))
            r.bold = base_bold
            continue
        seg = _clean_tags(part)
        # **bold** roi *italic*
        for chunk in re.split(r"(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*]+\*)", seg):
            if not chunk:
                continue
            bold, italic = base_bold, base_italic
            if chunk.startswith("***") and chunk.endswith("***") and len(chunk) > 6:
                chunk, bold, italic = chunk[3:-3], True, True
            elif chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
                chunk, bold = chunk[2:-2], True
            elif chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2:
                chunk, italic = chunk[1:-1], True
            for i, piece in enumerate(chunk.split("\n")):
                if i:
                    par.add_run().add_break()
                if piece:
                    r = par.add_run(piece)
                    r.font.size = Pt(size)
                    r.bold = bold
                    r.italic = italic


# ---------------------------------------------------------------- doc setup
def setup_styles(doc):
    st = doc.styles["Normal"]
    st.font.name = BODY_FONT
    st.font.size = Pt(BODY_SIZE)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.5

    for name, size, before, after, align in (
        ("Heading 1", 15, 12, 8, WD_ALIGN_PARAGRAPH.CENTER),
        ("Heading 2", 13, 12, 6, WD_ALIGN_PARAGRAPH.LEFT),
        ("Heading 3", 12, 10, 4, WD_ALIGN_PARAGRAPH.LEFT),
    ):
        s = doc.styles[name]
        s.font.name = BODY_FONT
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.italic = False
        s.font.color.rgb = RGBColor(0, 0, 0)
        s.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
        pf = s.paragraph_format
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.keep_with_next = True
        pf.alignment = align
        pf.line_spacing = 1.2
        pf.first_line_indent = Cm(0)


def page_setup(section):
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2)
    section.right_margin = Cm(2)
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.footer_distance = Cm(1.1)


def add_field(par, code, placeholder="1"):
    r = par.add_run()
    fld = OxmlElement("w:fldChar"); fld.set(qn("w:fldCharType"), "begin")
    r._r.append(fld)
    r2 = par.add_run()
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = " %s " % code
    r2._r.append(it)
    r3 = par.add_run()
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "separate")
    r3._r.append(fld2)
    r4 = par.add_run(placeholder)
    r5 = par.add_run()
    fld3 = OxmlElement("w:fldChar"); fld3.set(qn("w:fldCharType"), "end")
    r5._r.append(fld3)
    for rr in (r, r2, r3, r4, r5):
        rr.font.name = BODY_FONT
        rr.font.size = Pt(9)
        rr.font.color.rgb = RGBColor(0x59, 0x59, 0x59)


def shade(cell, hex_fill="EDEDED"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


# ---------------------------------------------------------------- build
def parse_blocks(lines):
    """-> list block: ('h',lvl,text) ('p',text) ('li',marker,text) ('table',rows) ('fig',src,pct,caption)"""
    out, i = [], 0
    while i < len(lines):
        raw = lines[i]
        t = raw.strip()
        if not t:
            i += 1
            continue
        if t.startswith("[AUTO_TOC]"):
            out.append(("toc",))
            i += 1
            continue
        if re.match(r"^\*{3,}$", t):
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", t)
        if m:
            lvl = len(m.group(1))
            text = m.group(2).strip().replace("\\" + ".", ".")
            out.append(("h", lvl, text))
            i += 1
            continue
        if t.startswith("<p align=\"center\">"):
            block = []
            while i < len(lines) and "</p>" not in lines[i]:
                block.append(lines[i].strip())
                i += 1
            if i < len(lines):
                block.append(lines[i].strip())
                i += 1
            src = pct = None
            cap = ""
            for ln in block:
                mi = re.search(r'<img[^>]*src="([^"]+)"', ln)
                if mi and not src:
                    src = mi.group(1)
                    mw = re.search(r'width="(\d+)%"', ln)
                    pct = int(mw.group(1)) if mw else 100
                if "<br>" in ln:
                    cap = ln.split("<br>", 1)[1]
            cap = re.sub(r"</?(em|b|strong|i)>", "", cap)
            out.append(("fig", src, pct, cap))
            continue
        if t.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            out.append(("table", rows))
            continue
        m = re.match(r"^(-|\*)\s+(.*)$", t)
        if m:
            out.append(("li", "•", m.group(2).strip()))
            i += 1
            continue
        m = re.match(r"^(\d+)\.\s+(.*)$", t)
        if m:
            out.append(("li", m.group(1) + ".", m.group(2).strip()))
            i += 1
            continue
        out.append(("p", t))
        i += 1
    return out


def build(page_map):
    lines = open(MD, encoding="utf-8").read().split("\n")
    blocks = parse_blocks(lines)

    doc = Document()
    setup_styles(doc)
    doc.core_properties.title = ("Nghiên cứu bộ dự đoán có trạng thái rời rạc tích hợp "
                                 "Mamba-2 và Self-Attention trong mô hình thế giới JEPA "
                                 "phục vụ lập kế hoạch hành động")
    doc.core_properties.author = "Dương Thanh Hoan"
    doc.core_properties.subject = "Báo cáo kết quả thực hiện dự án — Phần mềm hệ thống"

    # ---------- section 1: bia (anh) ----------
    sec1 = doc.sections[0]
    page_setup(sec1)
    cover = prep_cover_png()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(cover, width=Cm(TEXT_W_CM))

    # ---------- section 2: than bai, danh so tu 1 ----------
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    page_setup(sec2)
    pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1")
    sec2._sectPr.append(pg)
    sec2.footer.is_linked_to_previous = False
    fp = sec2.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("Trang "); r.font.name = BODY_FONT; r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    add_field(fp, "PAGE")
    r = fp.add_run(" / "); r.font.name = BODY_FONT; r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    add_field(fp, "SECTIONPAGES", str(SECTION_PAGES))

    # ---------- tieu de MUC LUC ----------
    toc_entries = [(lvl, txt) for (b, lvl, txt) in
                   [(x[0], x[1], x[2]) for x in blocks if x[0] == "h"]
                   if txt.lower() != "mục lục"]

    def add_toc():
        h = doc.add_paragraph("MỤC LỤC")
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        h.paragraph_format.space_after = Pt(12)
        h.paragraph_format.space_before = Pt(0)
        h.paragraph_format.line_spacing = 1.0
        for run in h.runs:
            run.font.name = BODY_FONT
            run.font.size = Pt(14)
            run.bold = True
        for lvl, txt in toc_entries:
            full = txt
            num, title = split_num(full)
            full = (num + " " + title).strip() if num else title
            slug = slugify(full)
            pnum = str(page_map.get(slug, "")).rjust(2) if page_map.get(slug) else ""
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.first_line_indent = Cm(0)
            pf.left_indent = Cm({2: 0.0, 3: 0.7, 4: 1.4}.get(lvl, 1.4))
            pf.space_after = Pt(2)
            pf.space_before = Pt(4 if lvl == 2 else 0)
            pf.line_spacing = 1.0
            pf.tab_stops.add_tab_stop(Cm(TEXT_W_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            if lvl == 2:
                r = p.add_run(full.upper())
                r.bold = True
                r.font.size = Pt(12)
            else:
                r = p.add_run(full)
                r.font.size = Pt(12)
            r.font.name = BODY_FONT
            if pnum:
                r2 = p.add_run("\t" + pnum)
                r2.font.size = Pt(12)
                r2.bold = (lvl == 2)
                r2.font.name = BODY_FONT
        # ngat trang sau muc luc
        doc.add_paragraph().add_run().add_break(__import__("docx").enum.text.WD_BREAK.PAGE)

    num_counter = [0]
    toc_done = [False]

    def add_body_paragraph(text, indent=True, size=BODY_SIZE, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                           space_after=6, bold=False):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent = Cm(1.27) if indent else Cm(0)
        pf.space_after = Pt(space_after)
        pf.line_spacing = 1.5
        pf.alignment = align
        add_runs(p, text, size=size, base_bold=bold)
        return p

    for blk in blocks:
        kind = blk[0]
        if kind == "toc":
            if not toc_done[0]:
                add_toc()
                toc_done[0] = True
            continue
        if kind == "h":
            lvl, txt = blk[1], blk[2]
            if txt.lower() == "mục lục":
                continue
            style = {2: "Heading 1", 3: "Heading 2", 4: "Heading 3"}.get(lvl, "Heading 3")
            p = doc.add_paragraph(style=style)
            add_runs(p, txt, size={2: 15, 3: 13, 4: 12}[lvl], base_bold=True)
            continue
        if kind == "p":
            add_body_paragraph(blk[1])
            continue
        if kind == "li":
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Cm(0.9)
            pf.first_line_indent = Cm(-0.9)
            pf.space_after = Pt(4)
            pf.line_spacing = 1.5
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = p.add_run(blk[1] + "\t")
            r.font.size = Pt(BODY_SIZE)
            pf.tab_stops.add_tab_stop(Cm(0.9), WD_TAB_ALIGNMENT.LEFT)
            add_runs(p, blk[2])
            continue
        if kind == "fig":
            src, pct, cap = blk[1], blk[2] or 100, blk[3]
            path = os.path.join(REPORT, src)
            if os.path.exists(path):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.keep_with_next = True
                p.add_run().add_picture(path, width=Cm(TEXT_W_CM * pct / 100.0))
            if cap:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(10)
                p.paragraph_format.line_spacing = 1.0
                head, sep, tail = cap.partition(":")
                if sep:
                    r = p.add_run(head + ":")
                    r.bold = True
                    r.italic = True
                    r.font.size = Pt(11)
                    add_runs(p, tail, size=11, base_italic=True)
                else:
                    add_runs(p, cap, size=11, base_italic=True)
            continue
        if kind == "table":
            rows = blk[1]
            if not rows:
                continue
            ncol = max(len(r) for r in rows)
            rows = [r + [""] * (ncol - len(r)) for r in rows]
            # do rong cot theo do dai chuoi
            lens = [max(len(re.sub(r"[*`]", "", r[c])) for r in rows) for c in range(ncol)]
            tot = sum(lens) or 1
            widths = [max(1.9, min(6.5, TEXT_W_CM * L / tot)) for L in lens]
            k = TEXT_W_CM / sum(widths)
            widths = [w * k for w in widths]
            table = doc.add_table(rows=len(rows), cols=ncol)
            table.style = "Table Grid"
            table.autofit = False
            table.alignment = 1  # center
            for ri, row in enumerate(rows):
                for ci, val in enumerate(row):
                    cell = table.cell(ri, ci)
                    cell.width = Cm(widths[ci])
                    par = cell.paragraphs[0]
                    par.paragraph_format.space_after = Pt(0)
                    par.paragraph_format.space_before = Pt(0)
                    par.paragraph_format.line_spacing = 1.05
                    par.paragraph_format.first_line_indent = Cm(0)
                    par.alignment = WD_ALIGN_PARAGRAPH.CENTER if ri == 0 else WD_ALIGN_PARAGRAPH.LEFT
                    add_runs(par, val, size=10.5, base_bold=(ri == 0))
                    if ri == 0:
                        shade(cell)
            # header lap lai khi sang trang
            trPr = table.rows[0]._tr.get_or_add_trPr()
            th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true")
            trPr.append(th)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue

    doc.save(OUT)
    return OUT, len(toc_entries)


def main():
    global SECTION_PAGES
    page_map = {}
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        page_map = json.load(open(sys.argv[1], encoding="utf-8"))
        SECTION_PAGES = int(page_map.get("_section_pages", SECTION_PAGES))
    out, n = build(page_map)
    print("OK ->", out, "| toc:", n, "| page_map:", len(page_map), "| section_pages:", SECTION_PAGES)


if __name__ == "__main__":
    main()
