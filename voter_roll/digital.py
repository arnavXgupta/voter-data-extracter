"""Digital electoral rolls: the same printed form as the scans, but the text is stored in the PDF, so it is taken from there."""
import re, unicodedata
from . import reader as R  # first: it limits numpy's threads
import numpy as np, pymupdf

PT = 595.28 / R.PAGE[1]  # reader.py's card grid is in scan pixels, the text positions are in points
PHOTO = set("ਫੋਟੋ ਉਪਲਬਧ ਨਹੀਂ ਹੈ".split())
LABEL = {R.NAME: "name", **dict.fromkeys(R.REL.values(), "rel"), R.ADDR: "addr", R.AGE: "age"}
KIND = {label: kind for kind, label in R.REL.items()}
PIECES = dict(zip("ਅਾ ਅੈ ਅੌ ਿੲ ੲਿ ੲੀ ੲੇ ੳੁ ੳੂ".split(), "ਆ ਐ ਔ ਇ ਇ ਈ ਏ ਉ ਊ".split()))  # vowels typed in two parts; they print the same


def clean(s):
    """Usual spelling order; this PDF writer also stores some signs twice (ਸਿੰੰਘ)."""
    s = re.sub("([\u0a3c-\u0a4d\u0a70\u0a71])\\1+", r"\1", unicodedata.normalize("NFD", s))
    s = re.sub("([\u0a3e-\u0a4c])\u0a3c", "\u0a3c\\1", re.sub("[\u200b-\u200d]", "", s))
    s = re.sub("[\u2010\u2011\xad]", "-", s)  # look-alike hyphens
    s = re.sub("|".join(PIECES), lambda m: PIECES[m[0]], s)
    return unicodedata.normalize("NFC", re.sub(r"\s+", " ", s)).replace("ਡ਼", "ੜ").strip()


def spans(page):
    """-> [(baseline, left, right, text, upright)]"""
    return [(s["origin"][1], s["bbox"][0], s["bbox"][2], s["text"], l["dir"] == (1, 0)) for b in page.get_text("dict")["blocks"]
            for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]


def rows(items):
    """Pieces of text -> printed lines, top to bottom."""
    lines, base = [], -99
    for y, x0, x1, t, _ in sorted(items):
        if y - base > 3:
            lines.append([])
            base = y
        lines[-1].append((x0, x1, t))
    out = []
    for line in lines:
        text, end = "", None
        for x0, x1, t in sorted(line):
            text += (" " if end is not None and x0 - end > 1 else "") + t
            end = x1
        out.append(clean(text))
    return out


def read_cover(page):
    """-> booth, ward, address and official counts, or None if this is not the form we know."""
    items = spans(page)
    lines = rows(items)
    find = lambda pattern: next((m for l in lines if (m := re.search(pattern, l))), None)
    at = lambda *words: next((y for y, _, _, t, _ in sorted(items) if all(w in clean(t) for w in words)), None)
    booth, y0, y1 = find(r"ਭਾਗ ਨੰਬਰ : (\d+)"), at("ਸੈਕਸ਼ਨਾਂ", "ਨਾਮ"), at("3.", "ਪੋਲਿੰਗ")
    counts = [l.split() for l in lines if re.fullmatch(r"\d+( \d+){5}", l)]
    if not booth or not y0 or not y1 or len(counts) != 1:
        return None
    box = [i for i in items if y0 + 3 < i[0] < y1 - 3]
    area = []
    for l in rows(i for i in box if i[1] < 250):  # a section starts with its number; other lines continue the one above
        area = area + [l] if not area or re.match(r"\d+ ?- ?[^\d\s]", l) else area[:-1] + [f"{area[-1]} {l}"]
    ward = next((l.split(":", 1)[1].strip() for l in rows(i for i in box if i[1] >= 250) if re.match("ਵਾਰਡ ?:", l)), "")
    out = {"booth": booth[1], "address": "; ".join(area), "ward": (re.findall(r"\d+", ward) or [ward])[-1],
           **dict(zip(("first", "last", "male", "female", "third", "total"), map(int, counts[0])))}
    return dict(out, doubt=[f for f in ("address", "ward") if not out[f]])


def read_card(items):
    """Pieces of text on one card -> record like reader.read_card's."""
    out, field = {"epic": "", "name": "", "rel": "", "kind": "", "addr": "", "age": "", "sex": "", "deleted": False}, None
    stamp = [i for i in items if not i[4] or "DELETED" in i[3].upper()]
    for line in rows(i for i in items if i not in stamp and not set(i[3].split()) <= PHOTO):
        label = next((l for l in LABEL if line.startswith(clean(l))), None)
        if label:
            field, line = LABEL[label], line[len(clean(label)):].strip()
            out["kind"] = KIND.get(label, out["kind"])
        if field:
            out[field] = f"{out[field]} {line}".strip()  # a line without a label continues the one above
        elif m := re.search(rf"(?<!\S)(?:{R.EPIC})(?!\S)", line):
            out["epic"] = m[0]
    m = re.fullmatch(r"(\d+) ਲਿੰਗ : (.+)", out["age"])
    out["age"], out["sex"] = (int(m[1]), m[2]) if m else (None, "")
    odd = lambda s: re.search("[^\u0a00-\u0a7f\x20-\x7e]", s)  # another script, or letters the PDF cannot name
    bad = {"epic": not out["epic"], "name": not out["name"] or odd(out["name"]), "rel": not out["rel"] or odd(out["rel"]), "kind": not out["kind"],
           "addr": odd(out["addr"]), "age": not out["age"] or not 18 <= out["age"] <= 120, "sex": out["sex"] not in R.SEX}
    out["doubt"] = {f: "text" for f, b in bad.items() if b}
    if stamp:  # ponytail: no digital roll with deleted voters seen yet; the cover totals catch a stamp stored in another way
        out["deleted"], out["doubt"]["deleted"] = True, "stamped"
    return out


def page_img(page):
    """Drawn page in the size of a scan, only to show a card to a person."""
    p = page.get_pixmap(matrix=pymupdf.Matrix(1 / PT, 1 / PT), colorspace=pymupdf.csGRAY)
    return np.frombuffer(p.samples, np.uint8).reshape(p.h, p.stride)


def read(pdf):
    """Whole PDF -> {"cover", "cards"}, or None if it is a scan."""
    with pymupdf.open(pdf) as d:
        cover = read_cover(d[0])
        if not cover and d[0].get_images():
            return None
        if not cover:
            raise R.UnsupportedPDF("page 1 is not the expected form")
        cards = []
        for i in range(1, len(d)):
            grid = {}
            for s in spans(d[i]):
                r, c = (s[0] / PT - R.Y0) // R.DY, (s[1] / PT - R.X0) // R.DX
                if 0 <= r < R.ROWS and 0 <= c < R.COLS:
                    grid.setdefault((int(r), int(c)), []).append(s)
            for (r, c), items in sorted(grid.items()):
                q = read_card(items)
                if q["epic"] or q["name"] and q["age"]:  # maps and the summary page have neither
                    cards.append(dict(page=i + 1, r=r, c=c, **q))
        return {"cover": dict(cover, pages=len(d)), "cards": cards}
