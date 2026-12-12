# -*- coding: utf-8 -*-
"""Pipeline render 2 vòng TOC + merge bìa + footer + bookmarks + insert_link"""
import subprocess, sys, os
import pymupdf, re, json

REPORT = r"D:\ai_training\version3\report"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PY = sys.executable

# --- biến môi trường: default = báo cáo version3 ---
MD_NAME   = os.environ.get("MD_NAME", "baocao.md")
HTML_NAME = os.environ.get("HTML_NAME", "baocao.html")
BIA       = os.environ.get("BIA_PDF", os.path.join(REPORT, "template", "BIA_KHKT.pdf"))
OUT       = os.environ.get("OUT_PDF", os.path.join(REPORT, "output", "baocao.pdf"))
MARKERS   = os.environ.get(
    "BODY_MARKERS",
    "PHẦN 1: ĐẶT VẤN ĐỀ").split("|")

def render_html(out_body_pdf):
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-sandbox",
                    "--print-to-pdf=" + out_body_pdf, "--no-pdf-header-footer",
                    "file:///" + REPORT.replace("\\", "/") + "/" + HTML_NAME],
                   capture_output=True)

def extract_page_numbers(body_pdf):
    """Từ PDF: tìm heading id -> page (bắt đầu từ trang 1 của body)"""
    doc = pymupdf.open(body_pdf)
    marks = {}
    # dùng bookmark text tương ứng (đơn giản: tìm chuỗi heading trong text)
    return doc

def get_heading_pages(body_pdf, headings):
    doc = pymupdf.open(body_pdf)
    out = {}
    # TOC có thể 1-2 trang sau khi tăng font 12pt + line-height 1.5 — tìm trang bắt đầu thân bài bằng marker duy nhất trong body
    body_start = None
    for marker in MARKERS:
        for pno in range(doc.page_count):
            if marker in doc[pno].get_text("text"):
                body_start = pno
                break
        if body_start is not None:
            break
    if body_start is None:
        # fallback: tìm MỤC LỤC
        toc_last = -1
        for pno in range(doc.page_count):
            if "MỤC LỤC" in doc[pno].get_text("text") or "Mục lục" in doc[pno].get_text("text"):
                toc_last = pno
        TOC_END = toc_last + 1 if toc_last >= 0 else 1
    else:
        # body_start is page containing 1. Mở đầu content; heading 1. is on same page or previous
        # ensure we skip TOC pages (1. Mở đầu heading itself may be 1 page before marker if marker wraps)
        # Tìm chính xác trang chứa heading "1. Mở đầu" ngay trước marker
        heading_page = None
        for pno in range(body_start, -1, -1):
            if "1. Mở đầu" in doc[pno].get_text("text") or "PHẦN 1" in doc[pno].get_text("text"):
                heading_page = pno
                break
        TOC_END = heading_page if heading_page is not None else body_start
    for full, slug in headings:
        found = None
        for pno in range(TOC_END, doc.page_count):
            t = doc[pno].get_text("text")
            if full in t:
                found = pno + 1
                break
        if found:
            out[slug] = found
    return out

# --- đọc headings từ MD (giống md2html) ---
TONE = {"đ":"d","Đ":"d","à":"a","á":"a","ả":"a","ã":"a","ạ":"a","ă":"a","ằ":"a","ắ":"a","ẳ":"a","ẵ":"a","ặ":"a","â":"a","ầ":"a","ấ":"a","ẩ":"a","ẫ":"a","ậ":"a",
        "è":"e","é":"e","ẻ":"e","ẽ":"e","ẹ":"e","ê":"e","ề":"e","ế":"e","ể":"e","ễ":"e","ệ":"e",
        "ì":"i","í":"i","ỉ":"i","ĩ":"i","ị":"i","ò":"o","ó":"o","ỏ":"o","õ":"o","ọ":"o","ô":"o","ồ":"o","ố":"o","ổ":"o","ỗ":"o","ộ":"o","ơ":"o","ờ":"o","ớ":"o","ở":"o","ỡ":"o","ợ":"o",
        "ù":"u","ú":"u","ủ":"u","ũ":"u","ụ":"u","ư":"u","ừ":"u","ứ":"u","ử":"u","ữ":"u","ự":"u",
        "ỳ":"y","ý":"y","ỷ":"y","ỹ":"y","ỵ":"y","–":"-","—":"-"}
def slugify(t):
    s = t.lower()
    for a,b in TONE.items(): s = s.replace(a,b)
    s = re.sub(r"[^a-z0-9\s-]", "", s)
    return re.sub(r"[\s-]+", "-", s).strip("-")

md = open(os.path.join(REPORT, MD_NAME), encoding="utf-8").read()
headings = []
def split_num(text):
    m = re.match(r"^(\d+(?:\.\d+)*\.)\s*(.*)$", text)
    if m:
        return m.group(1), m.group(2).strip()
    m = re.match(r"^(PHẦN\s+\d+)\s*[:.]\s*(.*)$", text, re.I)
    if m:
        return m.group(1).upper() + ":", m.group(2).strip()
    return "", text

for ln in md.split("\n"):
    m = re.match(r"^(#{1,4})\s+(.*)$", ln.strip())
    if not m: continue
    text = m.group(2).strip()
    text = text.replace("\\" + ".", ".")
    num, title = split_num(text)
    full = (num + " " + title).strip()
    headings.append((full, slugify(full)))

# ============ VÒNG 1: render với "X" ============
subprocess.run([PY, os.path.join(REPORT, "md2html.py")])
render_html(os.path.join(REPORT, "body_pass1.pdf"))
pages1 = get_heading_pages(os.path.join(REPORT, "body_pass1.pdf"), headings)
print("pass1 pages:", pages1)

# ============ VÒNG 2: render với số trang ============
with open(os.path.join(REPORT, "page_map.json"), "w", encoding="utf-8") as f:
    json.dump(pages1, f)
subprocess.run([PY, os.path.join(REPORT, "md2html.py"), os.path.join(REPORT, "page_map.json")])
render_html(os.path.join(REPORT, "body_pass2.pdf"))
pages2 = get_heading_pages(os.path.join(REPORT, "body_pass2.pdf"), headings)
print("pass2 pages:", pages2)

# hội tụ? nếu khác → vòng 3
pages3 = {}
if pages2 != pages1:
    with open(os.path.join(REPORT, "page_map.json"), "w", encoding="utf-8") as f:
        json.dump(pages2, f)
    subprocess.run([PY, os.path.join(REPORT, "md2html.py"), os.path.join(REPORT, "page_map.json")])
    render_html(os.path.join(REPORT, "body_final.pdf"))
    pages3 = get_heading_pages(os.path.join(REPORT, "body_final.pdf"), headings)
    print("pass3 pages:", pages3)
    body_final = os.path.join(REPORT, "body_final.pdf")
else:
    body_final = os.path.join(REPORT, "body_pass2.pdf")

# ============ MERGE + FOOTER + BOOKMARK + LINK ============
# BIA / OUT lấy từ khai báo đầu file (env hoặc default)

doc = pymupdf.open()
doc.insert_pdf(pymupdf.open(BIA))
bodydoc = pymupdf.open(body_final)
doc.insert_pdf(bodydoc)
print("total pages:", doc.page_count)

START = 1
for i in range(START, doc.page_count):
    page = doc[i]
    r = page.rect
    page.insert_text((r.width/2 - 32, r.height - 28),
                     f"Trang {i} / {doc.page_count - 1}",
                     fontsize=9, fontname="helv", color=(0.35, 0.35, 0.35))

# bookmarks 2 cấp
COVER_BM = os.environ.get("COVER_BOOKMARK", "Bản thuyết minh")
toc = [[1, COVER_BM, 1], [1, "MỤC LỤC", 2]]
seen = set()
for pno in range(START, doc.page_count):
    for line in doc[pno].get_text("text").split("\n"):
        line = line.strip()
        m0 = re.match(r"^(PHẦN\s+\d+[:.]\s+.+)$", line)
        m1 = re.match(r"^(\d+)\.\s+(.+)$", line)
        m2 = re.match(r"^(\d+)\.(\d+)\.\s+(.+)$", line)
        if m2 and len(line) < 70:
            key = ("s", line)
            if key not in seen:
                seen.add(key); toc.append([2, f"{m2.group(1)}.{m2.group(2)}. {m2.group(3)}", pno + 1])
        elif m1 and m1.group(1) in "123456789" and len(m1.group(2)) < 65:
            key = ("m", m1.group(1), m1.group(2))
            if key not in seen:
                seen.add(key); toc.append([1, f"{m1.group(1)}. {m1.group(2)}", pno + 1])
        elif m0 and len(line) < 70:
            key = ("p", line)
            if key not in seen:
                seen.add(key); toc.append([1, m0.group(1), pno + 1])
doc.set_toc(toc)

# ============ INSERT_LINK: từ dòng TOC (chỉ trang index 1) -> heading đích ============
link_added = 0
toc_pages = [doc[1]]
if doc.page_count > 2:
    toc_pages.append(doc[2])
for full, slug in headings:
    body_page_num = pages1.get(slug) or pages2.get(slug) or pages3.get(slug)
    if not body_page_num:
        continue
    dest_idx = body_page_num
    if dest_idx >= doc.page_count:
        continue
    dpage = doc[dest_idx]
    hits = dpage.search_for(full)
    if not hits:
        parts = full.split(". ", 1)
        if len(parts) == 2:
            hits = dpage.search_for(parts[1])
    if not hits:
        m = re.search(r"\]\s*(.+)$", full)
        if m:
            hits = dpage.search_for(m.group(1)[:40])
    # tìm dòng TOC trên mọi trang TOC
    src_page = None
    src_hits = []
    for tp in toc_pages:
        h = tp.search_for(full.upper() if full.split(".")[0].isdigit() else full)
        if not h:
            h = tp.search_for(full)
        if h:
            src_page = tp
            src_hits = h
            break
    if hits and src_page and src_hits:
        dest_rect = hits[0]
        src = src_hits[0]
        src_rect = pymupdf.Rect(src.x0, src.y0 - 1, 560, src.y1 + 3)
        src_page.insert_link({
            "kind": pymupdf.LINK_GOTO,
            "from": src_rect,
            "page": dest_idx,
            "to": pymupdf.Point(dest_rect.x0, dest_rect.y0 - 2),
        })
        link_added += 1
print("links added:", link_added)

# ============ XREF-LINKS: §X và [N] trong thân (Chrome bỏ anchors nội bộ — phải chèn tay) ============
import re as _re
def _add_xref(doc, refs, pages_map):
    """refs: list (src_str, dest_slug). Tìm mọi chỗ src_str trong doc (ngoài trang đích),
    tạo LINK_GOTO tới heading của dest_slug."""
    added = 0
    handled_html = {}  # ghi nhớ không cần — tìm full title cho dest rect
    for src_str, dest_slug in refs:
        dest_page = pages_map.get(dest_slug)
        if not dest_page:
            continue
        dest_idx = dest_page
        if dest_idx >= doc.page_count:
            continue
        # dest rect: heading text (theo pages - dùng slug tìm full title)
        # tìm full title cho dest_slug
        full_title = None
        for (f_, s_) in headings:
            if s_ == dest_slug:
                full_title = f_
                break
        if full_title is None:
            continue
        dpage = doc[dest_idx]
        dest_rect_hits = dpage.search_for(full_title)
        if not dest_rect_hits:
            continue
        dest_rect = dest_rect_hits[0]
        # tìm src trên tất cả trang body (bỏ trang dest + trang TOC)
        for pno in range(1, doc.page_count):
            if pno == dest_idx:
                continue
            hits = doc[pno].search_for(src_str)
            for h in hits:
                rect = pymupdf.Rect(h.x0 - 1, h.y0 - 1, h.x1 + 2, h.y1 + 2)
                doc[pno].insert_link({
                    "kind": pymupdf.LINK_GOTO,
                    "from": rect,
                    "page": dest_idx,
                    "to": pymupdf.Point(dest_rect.x0, dest_rect.y0 - 2),
                })
                added += 1
    return added

# xref §X: từ num2slug (đã xây ở md2html nhưng cần lại ở đây)
import json
# đọc lại num2slug từ MD
def _parse_num2slug(lines_src):
    m = {}
    for ln in lines_src:
        mm = re.match(r"^(#{1,4})\s+(.*)$", ln.strip())
        if not mm: continue
        txt = mm.group(2).strip().replace(chr(92)+".", ".")
        nm = re.match(r"^(\d+(?:\.\d+)*\.)\s*(.*)$", txt)
        if nm:
            full = nm.group(1) + " " + nm.group(2)
            m[nm.group(1).rstrip(".")] = slugify(full)
    return m
_num2slug = _parse_num2slug(open(os.path.join(REPORT, MD_NAME), encoding="utf-8").read().split("\n"))
_xrefs = []
for k, sl in _num2slug.items():
    _xrefs.append(("§" + k, sl))
_xrefs.append(("[12]", "9-tai-lieu-tham-khao"))  # placeholder — thật ra [N] xử lý riêng
# [N]: tất cả refs số 1-14
for n in range(1, 15):
    _xrefs.append((f"[{n}]", "9-tai-lieu-tham-khao"))
# loại bỏ các src trùng về khác trang — chỉ § và [N] tới nơi hợp lệ
# dest_slug "9-tai-lieu-tham-khao" — cần trong pages_map (chắc chắn có)
xref_added = _add_xref(doc, _xrefs, pages1 or pages2)
print("xref links added:", xref_added)
doc.save(OUT, garbage=3, deflate=True)
print("OK ->", OUT)
