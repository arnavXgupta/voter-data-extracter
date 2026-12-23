"""Result -> Excel workbook (Punjabi, English, Side by side, Review) and CSV."""
import csv, io
import pymupdf
from openpyxl import Workbook
from openpyxl.drawing.image import Image
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from . import pipeline, reader

SHEETS = {"pa": "Punjabi", "en": "English", "both": "Side by side"}
TOP = {"pa": ["ਬੂਥ ਨੰਬਰ", "ਵਾਰਡ ਨੰਬਰ", "ਪਤਾ"], "en": ["Booth Number", "Ward Number", "Address"]}
TOP["both"] = TOP["en"][:2] + ["ਪਤਾ", "Address"]
COLS = {"pa": ["ਲੜੀ ਨੰ.", "ਵੋਟਰ ਆਈਡੀ", "ਨਾਮ", "ਪਿਤਾ/ਪਤੀ ਦਾ ਨਾਮ", "ਰਿਸ਼ਤਾ", "ਪਤਾ (ਮਕਾਨ ਨੰ.)", "ਉਮਰ", "ਲਿੰਗ", "ਸਥਿਤੀ"],
        "en": ["S.No.", "Voter ID", "Name", "Father/Husband Name", "Relation", "Address (House No.)", "Age", "Gender", "Status"]}
WIDTH = (9, 14, 34, 34, 10, 40, 7, 9, 12)
ONCE = (0, 1, 6)  # serial, voter ID and age are the same in both languages
GONE = {"pa": "ਕੱਟਿਆ ਗਿਆ", "en": "Deleted"}


def _pair(pa, en):
    """Two rows -> one: every Punjabi cell directly followed by its English."""
    return [x for i, (p, e) in enumerate(zip(pa, en)) for x in ((e,) if i in ONCE else (p, e))]


def table(result, lang):
    """lang "pa", "en" or "both" -> all rows: header names, header values, blank, column names, one row per voter."""
    if lang == "both":
        pa, en = table(result, "pa"), table(result, "en")
        return [TOP["both"], en[1][:2] + [pa[1][2], en[1][2]], []] + [_pair(p, e) for p, e in zip(pa[3:], en[3:])]
    num = lambda s: int(s) if s.isdigit() else s
    h = result["header"]
    return [TOP[lang], [num(h["booth"]), num(h["ward"]), h["address"][lang]], [], COLS[lang]] + [
        [v["serial"], v["voter_id"], v["name"][lang], v["relative"][lang], v["relation"][lang], v["address"][lang], v["age"],
         v["gender"][lang], GONE[lang] if v["deleted"] else ""] for v in result["voters"]]


def to_csv(result, lang):
    """-> .csv bytes; the byte-order mark makes Excel show Punjabi correctly."""
    out = io.StringIO()
    safe = lambda x: "'" + x if isinstance(x, str) and x[:1] in tuple("=+@\t") else x  # scanned text must not run as a formula
    csv.writer(out).writerows([safe(x) for x in row] for row in table(result, lang))
    return out.getvalue().encode("utf-8-sig")


def _bold(cells):
    for c in cells:
        c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor="DDEBF7")


def to_excel(result, pdf):
    """-> .xlsx bytes. The PDF is needed for the card pictures on the Review sheet."""
    wb = Workbook()
    wb.remove(wb.active)
    for lang, title in SHEETS.items():
        ws = wb.create_sheet(title)
        for line in table(result, lang):
            ws.append(line)
        for c in (c for cells in ws.iter_rows() for c in cells if c.data_type == "f"):
            c.data_type = "s"  # a scanned "=..." must stay text, not become a formula
        _bold(ws[1] + ws[4])
        for i, w in enumerate(_pair(WIDTH, WIDTH) if lang == "both" else WIDTH, 1):
            ws.column_dimensions[get_column_letter(i)].width = max(w, 14) if i < 3 else w
        for c in (c for col in ws.iter_cols(min_row=5) if "ਪਤਾ (" in (col0 := ws.cell(4, col[0].column).value) or col0.startswith("Address") for c in col):
            c.number_format = "@"  # keep house numbers like 9/3 as text
        for c in ws["A"] + ws["B"]:
            c.alignment = Alignment(horizontal="left")
        ws.freeze_panes = "C5" if lang == "both" else "A5"
        ws.auto_filter.ref = f"A4:{get_column_letter(ws.max_column)}{ws.max_row}"

    ws = wb.create_sheet("Review")  # the cards worth a human look, next to their picture
    ws.append(["S.No.", "Page", "As read", "Printed card"])
    _bold(ws[1])
    page = None
    with pymupdf.open(str(pdf)) as d:
        for v in (v for v in result["voters"] if v["review"]):
            if page != v["page"]:
                page, g = v["page"], reader.page_img(d, v["page"] - 1)
            pic = Image(io.BytesIO(pipeline._png(g, v)))
            pic.width, pic.height = 500, 140
            read = [f"{f} ({why}): {v[f]['pa'] if isinstance(v[f], dict) else v[f]}" for f, why in v["review"].items()]
            ws.append([v["serial"], page, "\n".join(read)])
            ws.add_image(pic, f"D{ws.max_row}")
            ws.row_dimensions[ws.max_row].height = 108
            for c in ws[ws.max_row]:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    for c, w in zip("ABCD", (8, 7, 55, 72)):
        ws.column_dimensions[c].width = w
    ws.freeze_panes = "A2"
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
