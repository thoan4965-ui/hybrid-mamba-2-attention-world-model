# -*- coding: utf-8 -*-
"""MD -> HTML — TOC Word-style với page number placeholder (vòng 2 điền số thật)"""
import markdown, re, html, sys, json, os

# đường dẫn lấy từ biến môi trường — default = báo cáo version3
SRC = os.environ.get("MD_SRC", r"D:\ai_training\version3\report\baocao.md")
DST = os.environ.get("MD_DST", r"D:\ai_training\version3\report\baocao.html")
CSS = os.environ.get("MD_CSS", r"D:\ai_training\version3\report\build\style_thuyetminh.css")
TITLE = os.environ.get("MD_TITLE", "Báo cáo — Mô hình thế giới JEPA cho tay máy SO-ARM101")

# vòng 2: nhận page numbers map từ JSON
page_map = {}
if len(sys.argv) > 1 and sys.argv[1] != "-":
    with open(sys.argv[1], encoding="utf-8") as f:
        page_map = json.load(f)

md = open(SRC, encoding="utf-8").read()

# xoa TOC cu trong MD (giữ placeholder riêng)
md = re.sub(r"(?s)## Mục lục[#\s\S]*?(?=^## 1\\\.|^## 2\\\.|^## PHẦN|\Z)", "## Mục lục\n\n@@TOC@@\n\n", md, flags=re.M | re.I)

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

lines = md.split("\n")
used, ids, records = {}, {}, []
class BodyCounter:
    pass

def split_num(text):
    """tra ve (num, title): ho tro '3\\.1\\.' va 'PHẦN 2:'"""
    m = re.match(r"^(\d+(?:\.\d+)*\.)\s*(.*)$", text)
    if m:
        return m.group(1), m.group(2).strip()
    m = re.match(r"^(PHẦN\s+\d+)\s*[:.]\s*(.*)$", text, re.I)
    if m:
        return m.group(1).upper() + ":", m.group(2).strip()
    return "", text

for ln in lines:
    m = re.match(r"^(#{1,4})\s+(.*)$", ln.strip())
    if not m: continue
    level = len(m.group(1))
    raw_text = m.group(2).strip()
    # bỏ escape backslash của markdown số (3\.1\.) khi parse
    text = raw_text.replace("\\" + ".", ".")
    num, title = split_num(text)
    full = (num + " " + title).strip()
    slug = slugify(full); base = slug; n = 2
    while slug in used: slug = f"{base}-{n}"; n += 1
    used[slug] = True
    ids[full] = slug
    records.append((level, num, title, full, slug))

body = markdown.markdown(md, extensions=["tables"])

def inject_ids(m):
    level, inner = m.group(1), m.group(2)
    t = re.sub(r"<[^>]+>", "", inner).strip()
    t = t.replace("\\" + ".", ".")
    num, title = split_num(t)
    full = (num + " " + title).strip()
    return f'<h{level} id="{ids.get(full, slugify(full))}">{inner}</h{level}>'
body = re.sub(r"<h(\d)>(.*?)</h\1>", inject_ids, body, flags=re.S)

# ---- §X / [N] cross-refs → anchor links (nhảy tới mục + bài refs §9) ----
# map "4.1" -> slug của heading đó (records có num "4.1.")
num2slug = {}
for level, num, title, full, slug in records:
    if num:
        k = num.strip().rstrip(".")
        num2slug[k] = slug

secs = sorted(num2slug.keys(), key=len, reverse=True)  # ưu tiên "4.1" trước "4"

def linkize_sections(txt):
    for k in secs:
        # chặn match "§4" khi theo sau là ".digit" (tránh đụng "§4.1")
        pat = re.compile(rf"(?<![\d.])(§\s*{re.escape(k)})(?!\d|\.\d)")
        txt = pat.sub(lambda m: f'<a class="xref" href="#{num2slug[k]}">{m.group(1)}</a>', txt)
    return txt

# §9 refs table: tránh link [N] ở trong bảng refs → tách vùng refs
refs9_idx = body.find('id="9-tai-lieu-tham-khao"')
if refs9_idx > -1:
    head_part, tail_part = body[:refs9_idx], body[refs9_idx:]
    # [N] chỉ link ở thân bài (trước §9) — trong bảng refs giữ nguyên chữ
    head_part = re.sub(r'(?<!\[)\[(\d{1,2})\](?!\d)', lambda m: f'<a class="xref" href="#9-tai-lieu-tham-khao">[{m.group(1)}]</a>', head_part)
    head_part = linkize_sections(head_part)
    tail_part = linkize_sections(tail_part)
    body = head_part + tail_part
else:
    body = re.sub(r'(?<!\[)\[(\d{1,2})\](?!\d)', lambda m: f'<a class="xref" href="#9-tai-lieu-tham-khao">[{m.group(1)}]</a>', body)
    body = linkize_sections(body)

# AUTO_TOC Word-style
toc = ['<div class="muc-luc">', '<h2 class="toc-title">MỤC LỤC</h2>', '<div class="toc-body">']
counter = 0
TOC_UNNUM = os.environ.get("TOC_UNNUMBERED", "0") == "1"
for level, num, title, full, slug in records:
    if not num:
        # heading không đánh số (vd TÀI LIỆU THAM KHẢO) — chỉ đưa vào TOC khi bật cờ
        if not (TOC_UNNUM and level >= 2 and title.strip().lower() != "mục lục"):
            continue
    counter += 1
    pnum = page_map.get(slug, "X").__str__().rjust(4)
    disp = full.upper() if level == 1 else full
    if level == 1:
        toc.append(f'<p class="toc-l1"><a href="#{slug}">{html.escape(disp)}<span class="dots"></span><span class="pgnum">{pnum}</span></a></p>')
    else:
        toc.append(f'<p class="toc-l2"><a href="#{slug}">{html.escape(disp)}<span class="dots"></span><span class="pgnum">{pnum}</span></a></p>')
toc.append('<div class="muc-luc">') if False else None
toc.append('</div></div>')
body = body.replace("@@TOC@@", "\n".join(toc))

css = open(CSS, encoding="utf-8").read()
doc = f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">
<title>{TITLE}</title>
<style>{css}</style></head><body>{body}</body></html>"""
open(DST, "w", encoding="utf-8").write(doc)
print("OK ->", DST, "toc-items:", counter, "page_map:", len(page_map))
