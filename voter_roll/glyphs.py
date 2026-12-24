"""Redraws a line of text in the PDF's own two fonts and compares it with the scan, pixel by pixel.

Punjabi (and digits next to it) is printed in Nirmala UI, which ships with Windows. Text after a Latin letter is
printed in a second font; latin_font.npz holds its glyph shapes and spacing, learnt from a hand-verified roll.
"""
import os, re
from pathlib import Path
import cv2, freetype as ft, numpy as np, uharfbuzz as hb

Z = 3                      # draw at 3x, so text can be placed to a third of a pixel
SIZE = 26.67               # px, voter-card text in a 1983 px wide page

RISE = -4                  # 3x px
ORG, BASE, RH = 6, 34, 50  # canvas: pen start, baseline row, height (1x px)
# Nirmala UI comes with Windows and is licensed by Microsoft, so it is not bundled; on another OS point this at a licensed copy
NIRMALA = os.environ.get("VOTER_ROLL_FONT", "C:/Windows/Fonts/Nirmala.ttc")
if not os.path.exists(NIRMALA):
    raise RuntimeError(f"Nirmala UI font not found at {NIRMALA}; set VOTER_ROLL_FONT to its path")
_face = hb.Font(hb.Face(hb.Blob.from_file_path(NIRMALA), 0))
_ft = ft.Face(NIRMALA, index=0)
_ft.set_char_size(int(SIZE * Z * 64), 0, 72, 72)
_f = np.load(Path(__file__).parent / "data" / "latin_font.npz")
# voter IDs are printed at 0.9x, and the PDF rounds letter spacing differently at that size: separate spacing table
ID = .9
LATIN, LATIN_ID = ({c: (255 - s, a, b) for c, s, a, b in zip(_f["chars"], _f["sprites"], _f["after" + k], _f["before" + k])}
                   for k in ("", "_id"))
SPACE = float(_f["space"])
_glyphs, _shaped = {}, {}


def _glyph(i):
    if i not in _glyphs:
        _ft.load_glyph(i, ft.FT_LOAD_NO_HINTING | ft.FT_LOAD_RENDER)
        b = _ft.glyph.bitmap
        a = np.array(b.buffer, np.uint8).reshape(b.rows, b.pitch)[:, :b.width] if b.rows else None
        _glyphs[i] = a, _ft.glyph.bitmap_left, _ft.glyph.bitmap_top
    return _glyphs[i]


def _shape(s):
    """Gurmukhi run -> [(bitmap, x, y)], advance; cached because words repeat a lot."""
    if s not in _shaped:
        if len(_shaped) > 20000:
            _shaped.clear()
        buf = hb.Buffer()
        buf.add_str(s.replace("ਡ਼", "ਡ"))
        buf.script, buf.language, buf.direction = "Guru", "pa", "ltr"
        hb.shape(_face, buf)
        k, x, out = SIZE * Z / _face.face.upem, 0, []
        for g, p in zip(buf.glyph_infos, buf.glyph_positions):
            a, l, t = _glyph(g.codepoint)
            if a is not None:
                out.append((a, round((x + p.x_offset) * k) + l, -round(p.y_offset * k) - t))
            x += p.x_advance
        for m in re.finditer("ਡ਼", s):  # the PDF sets this dot loose, at the right edge of the letter
            a, l, t = _glyph(_face.get_nominal_glyph(0x0A3C))
            out.append((a, round(_shape(s[:m.start() + 1])[1]) + l, -t))
        _shaped[s] = out, x * k
    return _shaped[s]


def advance(text):
    """Width of a Punjabi string in 3x px (used to skip past the printed label)."""
    return _shape(text)[1]


def draw(text, pen=ORG * Z, latin=False, width=470, dx=0, dy=0, font=LATIN):
    """-> (3x ink canvas: 0 = paper, 255 = ink; whether the text ended in the Latin font)."""
    a = np.zeros((RH * Z, width * Z), np.uint8)
    x, y = pen + dx, BASE * Z + dy

    def put(m, X, Y):
        X, Y = int(round(X)), int(round(Y))
        c0, r0 = max(0, -X), max(0, -Y)
        v = a[max(Y, 0):max(Y + m.shape[0], 0), max(X, 0):max(X + m.shape[1], 0)]
        if v.size:
            np.maximum(v, m[r0:r0 + v.shape[0], c0:c0 + v.shape[1]], out=v)

    # digits, spaces and punctuation stay in the font of the last letter before them
    runs = []
    for ch in text:
        if ch.isascii() and ch.isalpha():
            latin = True
        elif not ch.isascii():
            latin = False
        if runs and runs[-1][0] == latin:
            runs[-1][1] += ch
        else:
            runs.append([latin, ch])
    for lat, s in runs:
        if not lat:
            g, adv = _shape(s)
            for m, gx, gy in g:
                put(m, x + gx, y + gy)
            x += adv
            continue
        for ch in s:
            if ch == " ":
                x += SPACE
                continue
            m, after, before = font.get(ch, font["?"])
            put(m, x + before - 15, y - 84)
            x += before + after
    return a, latin


def shrink(a, scale=1.0):
    """3x ink canvas -> 1x grey image like the scan."""
    return 255 - cv2.resize(a, None, fx=scale / Z, fy=scale / Z, interpolation=cv2.INTER_AREA).astype(np.float32)


def locate(img, text, scale=1.0, part=None):
    """Best place for text inside img -> (error per ink, x, y, dx, dy); x, y = where the 1x canvas starts."""
    best = (9e9,)
    for dx in range(Z):
        for dy in range(Z):
            v = shrink(draw(text, dx=dx, dy=dy, font=LATIN_ID if scale == ID else LATIN)[0], scale)
            ys, xs = np.where(v < 200)
            y0, y1, x0, x1 = max(ys.min() - 1, 0), ys.max() + 2, max(xs.min() - 1, 0), xs.max() + 2
            t = v[y0:y1, x0:x1]
            if t.shape[0] > img.shape[0] or t.shape[1] > img.shape[1]:
                continue
            e, _, (x, y), _ = cv2.minMaxLoc(cv2.matchTemplate(img, t, cv2.TM_SQDIFF))
            e /= float(((255 - t) ** 2).sum())
            if e < best[0]:
                best = e, x - x0, y - y0, dx, dy
    return best


CONS = "ਸਹਕਖਗਘਚਛਜਝਟਠਡਢਣਤਥਦਧਨਪਫਬਭਮਯਰਲਵੜ"
NUKTA, VIRAMA, SIGNS, TOPS, INDEP = "਼", "੍", "ਾਿੀੁੂੇੈੋੌ", "ੰਂੱ", "ਅਆਇਈਉਊਏਐਓਔ"
TWIN = dict(zip("2570186", "ZSZOIBG"))  # digits OCR gives for a capital letter
ASCII = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnoprstuvwyz-/,.#()"


def cost(s):
    """Handicap for spellings that look almost the same as a far more likely one."""
    return (8e5 * len(re.findall("[ਗਖ]਼", s)) + 1e5 * len(re.findall("੍[^ਰਹਵਯ]", s)) + 5e5 * len(re.findall(r"\d[A-Za-z]\d", s))
            + 3e5 * len(re.findall("(?<![A-Za-z])[li](?![a-z])", s)) + 3e5 * s.count("  ")
            + 3e5 * len(re.findall(r"[.,][.,]|[.,/-]$", s)))


def edits(w, latin=True, insert=False):
    """Every spelling one small edit away from w (w in NFD)."""
    out = set()
    for i, ch in enumerate(w):
        L, R = w[:i], w[i + 1:]
        out.add(L + R)
        if ch in CONS:
            out.update(L + c + R for c in CONS)
            if ch in "ਸਖਗਜਫਡ" and not R.startswith(NUKTA):
                out.add(L + ch + NUKTA + R)
            j = i + 1 + R.startswith(NUKTA)
            a, b = w[:j], w[j:]
            sign = b[:1] and b[0] in SIGNS
            if not sign and not b.startswith(VIRAMA):
                out.update(a + v + b for v in SIGNS)
                out.update(a + VIRAMA + c + b for c in "ਰਹਵਯ")
                if b[:1] and b[0] in CONS:
                    out.add(a + VIRAMA + b)
            a, b = (a + b[0], b[1:]) if sign else (a, b)
            if not b or b[0] not in TOPS + VIRAMA:
                out.update(a + t + b for t in TOPS)
        elif ch == " ":
            out.update(L + v + R for v in SIGNS + " ")
            out.add(L + "  " + R)
        elif ch in SIGNS:
            out.update(L + v + R for v in SIGNS)
            if L[-1:] in tuple("ਸਖਗਜਫ") and not R.startswith(NUKTA):
                out.add(L + ch + NUKTA + R)  # some data has the dot typed after the vowel sign
            if R and R[0] in TOPS:
                out.update(L + v + R[1:] for v in TOPS)
        elif ch in TOPS:
            out.update(L + v + R for v in TOPS)
        elif ch in INDEP:
            out.update(L + v + R for v in INDEP)
            if not R or R[0] not in TOPS:
                out.update(L + ch + t + R for t in TOPS)
        elif ch.isascii() and latin:
            out.update(L + c + R for c in (ASCII if insert or not ch.isdigit() else "0123456789ZSIOBGst/-"))
        if ch in "-/,. " and R and R[0] in "-/,. ":
            out.add(L + R[0] + ch + R[1:])
        if ch != " " and R and R[0] != " " and (R[0] in CONS or R[0] in INDEP or R[0].isascii()):
            out.add(L + ch + " " + R)
        if latin and (ch.isascii() or insert):
            out.update(L + ch + c + R for c in ("/-,." if not insert else "0123456789/-,.#St"))
    if insert:
        for i in range(len(w) + 1):
            if i == len(w) or w[i] in CONS or w[i] in INDEP or w[i] == " " or w[i].isascii():
                out.update(w[:i] + c + w[i:] for c in CONS + INDEP)
    bad = SIGNS + TOPS + NUKTA + VIRAMA
    return {x for s in out if (x := s.strip()) and x != w and x[0] not in bad and "   " not in x
            and not any(p.isascii() and q in bad for p, q in zip(x, x[1:]))}


BUDGET = 40000  # safety limit, drawings per card (typically 2500, a few reach it); beyond it only cheap steps run and the card is flagged
drawn = 0  # reset per card by reader.py


class Line:
    """One printed value: scan pixels, what the neighbouring lines explain, and roughly where it starts (pen, in 3x px)."""

    def __init__(self, scan, others, pen, dx=0, dy=0, latin=False, scale=1.0, end=None):
        c0 = max(0, int(pen * scale / Z) - 5)
        end = min(scan.shape[1], max(end or scan.shape[1], c0) + 16)  # ink may end before the value starts: blank line
        self.scan, self.others = scan[:, c0:end], others[:, c0:end]
        self.pen, self.dy, self.latin, self.scale = round(pen + dx - c0 * Z / scale), dy, latin, scale
        self.width = int(np.ceil((end - c0) / scale)) + 1
        self.memo, self.c0, self.rivals = {}, c0, []
        self.lo, self.hi = (self.pen - 3, self.pen + 2) if scale == 1 else (self.pen - 6, self.pen + 6)

    def rise(self, text):
        """A line with any Latin letter in it is printed 4/3 px higher."""
        return self.dy + (RISE if self.scale == 1 and re.search("[A-Za-z]", text) else 0)

    def image(self, text, sx=0):
        global drawn
        drawn += 1
        a, _ = draw(text, self.pen + sx, self.latin, self.width, 0, self.rise(text), LATIN_ID if self.scale == ID else LATIN)
        return np.minimum(shrink(a, self.scale)[:self.scan.shape[0], :self.scan.shape[1]], self.others)

    def error(self, text, sx=0):
        key = text, self.pen + sx, self.dy
        if key not in self.memo:
            d = self.image(text, sx) - self.scan
            self.memo[key] = float(np.vdot(d, d)) + cost(text)
        return self.memo[key]

    def align(self, text):
        """Fine-tune where the value starts: measured on a whole roll, it is never more than 1 px off."""
        self.pen += min((v for v in range(-6, 7) if self.lo <= self.pen + v <= self.hi), key=lambda v: self.error(text, v))
        return self.error(text)

    def near(self, text):
        return min((self.error(text, v), v) for v in (-2, -1, 0, 1, 2) if self.lo <= self.pen + v <= self.hi)

    def solve(self, guesses, latin=True, alphabet=None, words=(), rivals=None, hard=True):
        """Hill-climb from the best guess -> (text, margin, worst leftover).

        words: known words to try when the line is still not explained (only if hard).
        rivals: near misses from an earlier solve; if the first guess still beats them, that is the answer.
        margin: +1 = the pixels clearly prefer this spelling to every near miss, 0 = a tie, below 0 = another fits better.
        """
        ok = (lambda s: re.fullmatch(alphabet, s)) if alphabet else (lambda s: True)
        start, found = self.pen, []
        for g in dict.fromkeys(g for g in guesses if g and ok(g)):
            self.pen = start
            found.append((self.align(g), g, self.pen))
        if not found:
            return "", -1.0, 999.0
        found.sort()
        _, g, self.pen = found[0]
        if self.leftover(g) > 90:
            y0 = self.dy
            self.dy = min((y0, y0 - 1, y0 + 1), key=lambda y: (setattr(self, "dy", y), self.error(g))[1])
        if rivals and self.error(g) <= min(self.near(s)[0] for s in rivals):
            best, alts = g, rivals
        else:
            best, alts = self.climb(g, latin, ok)
        self.rivals = alts
        margin = self.margin(best, alts)
        if hard and drawn < BUDGET and ((left := self.leftover(best)) > 125 or left > 90 and margin < .12):
            # the guess was too far off: start again from every guess, with look-alike capitals and known words swapped in
            tops, tries = [(self.error(best), best, self.pen, alts)], {best} | {g for _, g, _ in found}
            for _ in range(2):
                more = {g[:i] + TWIN[c] + g[i + 1:] for g in tries for i, c in enumerate(g) if c in TWIN} if latin else set()
                more |= {g[:m.start()] + v + g[m.end():] for g in tries for m in re.finditer("[A-Za-z]+|[\u0a00-\u0a7f]+", g) for v in words}
                self.pen = start - 1
                tries = set(sorted(sorted(filter(ok, tries | more)), key=self.error)[:4])
            for g in sorted(tries):
                if drawn > BUDGET:
                    break
                self.pen = start
                self.align(g)
                t, alts = self.climb(g, latin, ok, True)
                tops.append((self.error(t), t, self.pen, alts))
            _, best, self.pen, alts = min(tops, key=lambda t: t[0])
            margin = self.margin(best, alts)
        return best, round(margin, 3), round(self.leftover(best), 1)

    def margin(self, best, alts):
        m, e0, base = 1.0, self.error(best), self.image(best)
        for s in alts:
            e, v = self.near(s)
            im = self.image(s, v)
            D = min(float(np.vdot(d, d)) for d in (im - base, im - self.image(best, v)))
            if D > 1.5e5:
                m = min(m, (e - e0) / D)
        return m

    def climb(self, best, latin, ok, insert=False):
        """Keep making the one-letter change that explains the scan best -> (text, its closest rivals)."""
        for step in range(24):
            if step and drawn > 2 * BUDGET:
                break
            self.align(best)
            alts = sorted(s for s in edits(best, latin, insert) if ok(s))  # fixed order: ties must not depend on the run
            dots = [s for s in alts if s.count(NUKTA) > best.count(NUKTA)]  # small, so easily lost in the ranking
            alts = list(dict.fromkeys(sorted(alts, key=self.error)[:12] + dots))
            e0 = self.error(best)
            (e, v), top = min(((self.near(s), s) for s in alts), default=((9e18, 0), ""))
            d = self.image(top, v) - self.image(best, v) if top else 0
            if e0 - e > max(1.5e5, .03 * float(np.vdot(d, d))):
                best, self.pen = top, self.pen + v
            elif insert or drawn > BUDGET or self.leftover(best) < 90:
                break
            else:
                insert = True  # something is still unexplained: also try adding letters
        return best, alts

    def stray(self, text):
        """Ink that this spelling (and the neighbouring lines) leaves unexplained, 3x3 px mean: catches lone dots."""
        return float(cv2.blur(np.clip(cv2.erode(self.image(text), np.ones((3, 3))) - self.scan, 0, 255), (3, 3))[2:-2, 2:-2].max())

    def leftover(self, text):
        """Largest local mismatch (5x5 px mean of |scan - drawing|)."""
        return float(cv2.blur(np.abs(self.image(text) - self.scan), (5, 5))[2:-2, 2:-2].max())
