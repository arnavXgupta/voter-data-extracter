"""One electoral-roll PDF -> voter records, cover-page details and official totals."""
import os
for v in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"  # parallelism is per page; idle thread pools would also cost 500 MB per process
import re, unicodedata
from pathlib import Path
import cv2, numpy as np, pymupdf, tesserocr
from PIL import Image
from . import english, glyphs as M

# ponytail: card positions are fixed for this ECI template (1983x2806 px pages); recalibrate here if it changes.
# A page that does not fit raises UnsupportedPDF; it is never silently misread.
PAGE = 2806, 1983
X0, Y0, DX, DY, W, H, PITCH, ROWS, COLS = 45, 92, 633.5, 264.4, 625, 255, 30, 10, 3
NAME, ADDR, AGE = "ਨਾਮ : ", "ਮਕਾਨ ਨੰ. : ", "ਉਮਰ : "
REL = {"ਪਿਤਾ": "ਪਿਤਾ ਦਾ ਨਾਮ: ", "ਪਤੀ": "ਪਤੀ ਦਾ ਨਾਮ: ", "ਮਾਤਾ": "ਮਾਤਾ ਦਾ ਨਾਮ: ", "ਹੋਰ": "ਹੋਰ: "}
SEX = ("ਪੁਰਸ਼", "ਇਸਤਰੀ", "ਤੀਜਾ ਲਿੰਗ")
EPIC = r"[A-Z]{3}\d{7}|[A-Z]{2}/\d\d/\d{3}/\d{6,7}"  # new and old style voter IDs
ID_LETTERS = set("RSYDJBNWFAZHM")  # capitals seen often enough to trust their learnt shape; others need a second opinion
API = {}
cv2.setNumThreads(1)
nfd = lambda s: unicodedata.normalize("NFD", s)
WORDS = [nfd(w) for w in english.ADDR if len(w) > 2]  # usual address words


def ocr(img, model, lang, chars="", psm=None):
    """Quick reading, only used as a starting guess for match.py."""
    if (model, lang) not in API:
        API[model, lang] = tesserocr.PyTessBaseAPI(path=str(Path(__file__).parent / "data" / "tessdata" / model), lang=lang)
    a = API[model, lang]
    a.SetVariable("tessedit_char_whitelist", chars)
    ys, xs = np.where(img < 150)
    if not len(xs):
        return ""
    img = cv2.copyMakeBorder(img[:, max(0, xs.min() - 1):xs.max() + 2], 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
    a.SetPageSegMode(psm or tesserocr.PSM.SINGLE_LINE)
    a.SetImage(Image.fromarray(cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)))
    t = re.sub(r"\s+", " ", re.sub("[\u200b-\u200d]", "", a.GetUTF8Text())).strip(" _")
    # tesseract's layout step rejects some perfectly clean lines; raw mode skips that step
    return t if t or psm else ocr(img, model, lang, chars, tesserocr.PSM.RAW_LINE)


class UnsupportedPDF(ValueError):
    """The file is not an electoral roll in the layout this package knows; the message is fit to show to a user."""


def page_img(doc, i):
    """Page i as a grey image of the standard size; other scan resolutions of the same form are resized to it."""
    pics = doc[i].get_images()
    if not pics:
        raise UnsupportedPDF(f"page {i + 1} is not a scanned image")
    w, h = pics[0][2:4]
    if abs(h / w - PAGE[0] / PAGE[1]) > .01 or not .6 < w / PAGE[1] < 4:  # checked before decoding: uploads are untrusted
        raise UnsupportedPDF(f"page {i + 1} is a {w}x{h} image, not the expected form")
    g = cv2.imdecode(np.frombuffer(doc.extract_image(pics[0][0])["image"], np.uint8), 0)
    if g is None:
        raise UnsupportedPDF(f"page {i + 1} could not be decoded")
    return g if g.shape == PAGE else cv2.resize(g, PAGE[::-1], interpolation=cv2.INTER_AREA if w > PAGE[1] else cv2.INTER_CUBIC)


def split_lines(txt, top, n=6):
    """Card text area -> n same-size images, one per printed line; vowel marks go with the line they touch or are nearest to."""
    ink = (txt < 150).astype(np.uint8)
    cnt, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    owner = np.full(cnt, -1)
    for i in range(1, cnt):
        y, w, h = st[i, 1], st[i, 2], st[i, 3]
        k, off = divmod(y - top, PITCH)
        if max(w, h) <= 4 and 19 <= off:  # lone dot between lines: nukta sits at +20, next line's bindi at +21
            owner[i] = k + (off > 20)
            continue
        d = [max(0, min(y + h, top + PITCH * k + 19) - max(y, top + PITCH * k)) or
             -max(top + PITCH * k - (y + h), y - (top + PITCH * k + 19)) - 1 for k in range(n)]
        owner[i] = int(np.argmax(d)) if sorted(d)[-2] < 4 else -2    # -2: letters of two lines touch, cut between the lines
    which = owner[lab]
    byrow = np.clip((np.arange(txt.shape[0]) - top + 5) // PITCH, 0, n - 1)[:, None]
    which = np.where(which == -2, byrow, which)
    out = []
    for k in range(n):
        keep = cv2.dilate((which == k).astype(np.uint8) * (lab > 0), np.ones((3, 3)))
        out.append(np.where(keep, txt, 255).astype(np.uint8))
    return out


def tidy(s, ascii_ok=False):
    s = s.translate(str.maketrans("੦੧੨੩੪੫੬੭੮੯", "0123456789"))
    s = re.sub("[^\u0a00-\u0a7f ]" if not ascii_ok else "[^\u0a00-\u0a7f\x20-\x7e]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return nfd(re.sub(r"(^| )[\u0a3c-\u0a4d\u0a70\u0a71]+", r"\1", s)).strip()


def read_card(c):
    """625x255 px card image -> record."""
    M.drawn = 0
    c = c.copy()
    big = cv2.GaussianBlur(c, (0, 0), .5).astype(np.float32)
    big[:46] = 255                                                   # serial-number box
    big = cv2.copyMakeBorder(big[:, :462], 0, 60, 0, 60, cv2.BORDER_CONSTANT, value=255)
    e0, x, y, dx, dy = M.locate(big[40:90, :75], NAME[:3])
    if e0 > .5:
        raise UnsupportedPDF("card label not found")
    y += 40
    rows = lambda k: slice(y + PITCH * k, y + PITCH * k + M.RH)     # canvas rows of line k
    top = y + M.BASE - 19
    parts = split_lines(np.where(np.arange(c.shape[0])[:, None] < 46, 255, c)[:, :462].astype(np.uint8), top)
    parts = [cv2.copyMakeBorder(p, 0, 60, 0, 60, cv2.BORDER_CONSTANT, value=255).astype(np.float32)[:, x:] for p in parts]
    big = big[:, x:]
    shown = list(parts)                                              # best current picture of each line

    def line(k, label, latin=False):
        others = np.min([p for j, p in enumerate(shown) if j != k], 0)[rows(k)]
        cols = np.where((parts[k] < 150).any(0))[0]
        return M.Line(big[rows(k)], others, M.ORG * M.Z + (M.advance(label) if label else 0), dx, dy, latin,
                      end=int(cols[-1]) + 1 if len(cols) else None)

    def settle(k, label, text, ln):
        """Swap the scan's guess of line k for its clean redraw, so neighbours are judged against that."""
        a, end = M.draw(text, ln.pen + ln.c0 * M.Z, ln.latin, big.shape[1], 0, ln.rise(text))
        if label:
            a = np.maximum(a, M.draw(label, width=big.shape[1], dx=dx, dy=ln.rise(text))[0])
        shown[k] = np.full_like(big, 255)
        shown[k][rows(k)] = M.shrink(a)[:M.RH, :big.shape[1]]
        return end

    def crop(k, label):
        p = parts[k][max(0, top - 13 + PITCH * k):top + 31 + PITCH * k]
        return p[:, M.ORG + int(M.advance(label) / M.Z) - 3 if label else 0:].astype(np.uint8)

    out, doubt = {}, {}
    # age and gender need no OCR at all: draw every possibility, keep the best
    wrap = min((3, 4), key=lambda k: M.locate(big[rows(k)][:, :60], AGE[:4])[0]) - 3  # long addresses wrap onto a second line
    age = line(3 + wrap, AGE)
    age.align(min((f"{a} ਲਿੰਗ : {SEX[0]}" for a in range(18, 121)), key=age.error))
    tries = {(a, s): age.error(f"{a} ਲਿੰਗ : {s}") for s in SEX for a in range(18, 121)}
    (out["age"], out["sex"]), e = min(tries.items(), key=lambda t: t[1])
    rest = sorted(v for v in tries.values())[1]
    text = f"{out['age']} ਲਿੰਗ : {out['sex']}"
    if rest - e < 4e5 or age.leftover(text) > 110:
        doubt["age"] = f"{age.leftover(text):.0f}"
    settle(3 + wrap, AGE, text, age)

    out["kind"] = min(REL, key=lambda r: line(1, "").error(REL[r]))
    label = REL[out["kind"]]
    jobs = [("addr", 2, ADDR), ("rel", 1, label), ("name", 0, NAME)] + ([("addr2", 3, "")] if wrap else [])
    val, state, rivals = {}, {}, {}
    for again in (False, True):
        for f, k, lab in jobs:
            addr = f.startswith("addr")
            sure = again and val[f][1] >= .35 and val[f][2] < 90     # then only recheck against the redrawn neighbours
            ln = line(k, lab, latin=state.get("addr", False) if f == "addr2" else False)
            img = crop(k, lab)
            if addr and (img < 150).sum() < 12:
                val[f] = "", 1.0, 0.0
                continue
            lang = "pan+eng" if addr else "pan"
            guess = [val[f][0]] if again else []
            if not sure:
                guess += [tidy(ocr(img, "best" if again else "fast", lang), addr)]
            if again and not sure:
                guess += [tidy(ocr(img, "fast", lang, psm=tesserocr.PSM.RAW_LINE), addr)]
                guess += [tidy(ocr(img, "best", "eng"), addr), tidy(ocr(img, "best", "pan"), addr)] if addr else []
            val[f] = ln.solve(guess, latin=addr, words=WORDS if addr else (), rivals=rivals.get(f) if sure else None, hard=again)
            rivals[f] = ln.rivals
            out[f + "_stray"] = round(ln.stray(val[f][0]))
            state[f] = settle(k, lab, val[f][0], ln)
    if wrap:
        a, b = val["addr"], val.pop("addr2")
        val["addr"] = f"{a[0]} {b[0]}".strip(), min(a[1], b[1]), max(a[2], b[2])
    for f, (t, margin, left) in val.items():
        t = re.sub(f"([{M.SIGNS}])਼", r"਼\1", re.sub(" +", " ", t))      # dot typed after the vowel -> usual order
        out[f] = unicodedata.normalize("NFC", t).replace("ਡ਼", "ੜ")
        if margin < .12 or left > 115 or max(out.pop(f + "_stray", 0), out.pop("addr2_stray", 0) if f == "addr" else 0) > 138:
            doubt[f] = f"{margin:.2f}/{left:.0f}"

    # DELETED stamp: lots of ink that no line of text explains
    extra = (big[46:215] < 150) & (cv2.erode(np.min(shown, 0)[46:215], np.ones((5, 5))) > 200)
    out["deleted"] = bool(extra.sum() > 1000)
    out["extra"] = int(extra.sum())
    if 500 < extra.sum() < 1100:
        doubt["deleted"] = str(extra.sum())
    if out["deleted"]:
        doubt.update({f: "stamped" for f in ("name", "rel", "addr", "age")})
    out["epic"], m, left = read_epic(c[4:50, 322:])
    if m < .12 or left > 115 or not re.fullmatch(EPIC, out["epic"]):
        doubt["epic"] = f"{m:.2f}/{left:.0f}"
    out["box"] = re.sub(r"\D", "", ocr(c[14:44, 14:195], "fast", "eng", "0123456789"))
    out["doubt"], out["work"] = doubt, M.drawn
    return out


def read_epic(img):
    """-> (voter ID, margin, leftover); margin -1 = needs a human look."""
    big = cv2.copyMakeBorder(cv2.GaussianBlur(img, (0, 0), .5).astype(np.float32), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

    def read(model):
        g = ocr(img, model, "eng", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/").replace(" ", "")
        if len(g) == 10:  # letters read as digits and the other way round
            g = g[:3].translate(str.maketrans("0158267", "OISBZGT")) + g[3:].translate(str.maketrans("OISBZGTDQ", "015826700"))
        return g

    guesses = [read("fast")]
    if not re.fullmatch(EPIC, guesses[0]):
        guesses.append(read("best"))
    best = ("", -1.0, 999.0)
    for g in filter(None, dict.fromkeys(guesses)):
        e, x, y, dx, dy = M.locate(big, g, M.ID)
        x, y = max(x, 0), max(y, 0)
        s = big[y:y + int(M.RH * M.ID), x:]
        ln = M.Line(s, np.full_like(s, 255), M.ORG * M.Z, dx, dy, latin=True, scale=M.ID)
        r = ln.solve([g], alphabet=EPIC if re.fullmatch(EPIC, g) else None)
        if r[2] < best[2]:
            best = r
    if not {c for g in (best[0], *guesses) for c in g if c.isalpha()} <= ID_LETTERS:
        a, b = guesses[0], read("best")
        if not a == b == best[0]:
            return (a if a == b and re.fullmatch(EPIC, a) else best[0]), -1.0, best[2]
    return best


def read_cover(pdf):
    """Page 1 -> booth, ward, address and the official voter counts; boxes are found by their ruled lines."""
    with pymupdf.open(pdf) as d:
        g, pages = page_img(d, 0), len(d)
    ink = (g < 140).astype(np.uint8)
    rules = lambda k: cv2.connectedComponentsWithStats(cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(k, np.uint8)))[2][1:]
    hor = rules((1, 120))
    full = sorted(int(y) for x, y, w, h, _ in hor if w > 1800)
    box = [int(y) for x, y, w, h, _ in sorted(hor, key=lambda s: s[1]) if 900 < w < 1200 and x > 800]
    if len(full) < 8 or not box:
        raise UnsupportedPDF("cover page is not the expected form")
    out, doubt = {"pages": pages}, []

    def both(name, img, pick):
        a, b = (pick(tidy(ocr(img, m, "pan"), True)) for m in ("best", "fast"))
        if a != b or not a:
            doubt.append(name)
        return a or b

    def bands(img):  # text rows, split at blank rows
        on = np.r_[0, (img < 140).any(1).astype(int), 0]
        ab = np.flatnonzero(np.diff(on)).reshape(-1, 2)
        return [(max(a - 3, 0), b + 3) for a, b in ab if b - a > 12]

    last = lambda s: (re.findall(r"\d+", s) or [""])[-1]
    out["booth"] = both("booth", g[full[0] + 5:full[1] - 4, 1590:1930], last)
    y0, y1 = box[0] + 4, min(y for y in full if y > box[0]) - 4
    left, label, value = g[y0:y1, 46:825], g[y0:y1, 842:1340], g[y0:y1, 1345:1930]
    out["address"] = "; ".join(both("address", left[a:b], str) for a, b in bands(left))
    out["ward"] = ""
    for a, b in bands(label):
        if nfd("ਵਾਰਡ") in tidy(ocr(label[a:b], "best", "pan")):
            out["ward"] = both("ward", value[max(a - 4, 0):b + 4], lambda s: last(s) or s.strip(": "))
    if not out["ward"] and "ward" not in doubt:
        doubt.append("ward")
    y0, y1 = full[-2], full[-1]
    xs = sorted(int(x) for x, y, w, h, _ in rules((60, 1)) if y < y0 and y + h > y1 - 8)
    names = ("first", "last", "male", "female", "third", "total")
    if len(xs) != 7:
        raise UnsupportedPDF("totals table not found on the cover page")
    for n, a, b in zip(names, xs, xs[1:]):
        cell = g[y0 + 6:y1 - 5, a + 8:b - 6]
        r = [ocr(cell, m, "eng", "0123456789") for m in ("best", "fast")]
        if r[0] != r[1] or not r[0]:
            doubt.append(n)
        out[n] = int(r[0] or r[1] or 0)
    out["address"] = unicodedata.normalize("NFC", out["address"])
    return dict(out, doubt=sorted(set(doubt)))


def read_page(job):
    """-> list of cards; [] for maps and other pages without voter cards."""
    pdf, i = job
    with pymupdf.open(pdf) as d:
        try:
            g = page_img(d, i)
        except UnsupportedPDF as e:
            return [dict(page=i + 1, error=str(e))]
    out = []
    for r in range(ROWS):
        for c in range(COLS):
            k = card_img(g, r, c)
            if (k[46:200, 8:300] < 128).sum() > 300:
                try:
                    out.append(dict(page=i + 1, r=r, c=c, **read_card(k)))
                except UnsupportedPDF as e:
                    out.append(dict(page=i + 1, r=r, c=c, error=str(e)))
    return out if any("error" not in q for q in out) else []


def card_img(g, r, c):
    y, x = round(Y0 + r * DY), round(X0 + c * DX)
    return g[y:y + H, x:x + W]
