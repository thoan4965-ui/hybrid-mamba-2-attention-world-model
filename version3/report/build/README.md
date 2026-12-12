# Build báo cáo

Script copy từ báo cáo cũ, đã trỏ mặc định sang `version3/report`:

- `md2html.py` — Markdown → HTML, mục lục.
- `pipeline.py` — HTML → PDF, mục lục, bookmark, link.
- `md2docx.py` — Markdown → DOCX.
- `style_thuyetminh.css` — style.

## Phụ thuộc

```powershell
pip install markdown pymupdf python-docx
```

Cần Chrome tại:

`C:\Program Files\Google\Chrome\Application\chrome.exe`

## Lệnh

```powershell
python report\build\md2html.py
python report\build\pipeline.py
python report\build\md2docx.py
```

Mặc định:

- Nguồn: `report/baocao.md`
- HTML: `report/baocao.html`
- PDF: `report/output/baocao.pdf`
- DOCX: `report/output/baocao.docx`
- Bìa: `report/template/BIA_KHKT.pdf`

Có thể override bằng biến môi trường: `MD_SRC`, `MD_DST`, `MD_CSS`, `MD_TITLE`, `MD_NAME`, `HTML_NAME`, `BIA_PDF`, `OUT_PDF`, `DOCX_OUT`.

## Kiểm tra

- Số trang, mục lục, bookmark.
- Hình đúng vị trí, bảng không tràn.
- Font Times New Roman, lề 2 cm.
