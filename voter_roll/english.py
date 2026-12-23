"""Punjabi (Gurmukhi) -> English spelling: data/names.tsv where a word is listed, spelling rules otherwise."""
import re, unicodedata
from pathlib import Path


_n = lambda x: unicodedata.normalize("NFD", x)


def _table(name):
    lines = (Path(__file__).parent / "data" / name).read_text(encoding="utf-8").splitlines()
    return {_n(k): v for k, v in (l.split("\t", 1) for l in lines if l.strip() and l[0] != "#")}


C = dict(zip("ਕਖਗਘਚਛਜਝਟਠਡਢਣਤਥਦਧਨਪਫਬਭਮਯਰਲਵਸਹੜਙਞ", "k kh g gh ch chh j jh t th d dh n t th d dh n p ph b bh m y r l v s h r n n".split()))
NUKTA = {"s": "sh", "j": "z", "ph": "f", "kh": "kh", "g": "g", "d": "r", "l": "l"}
V = {"ਾ": "a", "ਿ": "i", "ੀ": "ee", "ੁ": "u", "ੂ": "oo", "ੇ": "e", "ੈ": "ai", "ੋ": "o", "ੌ": "au"}
IND = dict(zip("ਅਆਇਈਉਊਏਐਓਔ", "a a i i u u e ai o au".split()))
WORDS = _table("names.tsv")
TAIL = [_n(t) for t in "ਪ੍ਰੀਤ ਪਰੀਤ ਚਰਨ ਬਚਨ ਭਜਨ ਕਰਨ ਰਤਨ ਦਰਸ਼ਨ ਕਮਲਦੀਪ".split()]


def word(w):
    w = unicodedata.normalize("NFD", w)
    if w in WORDS:
        return WORDS[w]
    for t in TAIL:  # compound names: Gur+preet, Har+bhajan
        if w.endswith(t) and w != t and len(w) > len(t) + 1:
            return word(w[:-len(t)]) + ("preet" if t in TAIL[:2] else word(t).lower())
    out = []  # [consonant, vowel]; vowel None = inherent, not yet decided
    double = False
    for ch in w:
        if ch in C:
            c = C[ch]
            out.append([c[0] + c if double and len(c) == 1 else c, None]); double = False
        elif ch == "਼" and out: out[-1][0] = NUKTA.get(out[-1][0], out[-1][0])
        elif ch in V and out: out[-1][1] = V[ch] if out[-1][1] is None else out[-1][1] + V[ch]
        elif ch == "੍" and out: out[-1][1] = ""
        elif ch in IND: out.append(["", IND[ch]])
        elif ch in "ੰਂ" and out: out[-1][1] = ("a" if out[-1][1] is None else out[-1][1]) + "N"
        elif ch == "ੱ":
            double = True
            if out and out[-1][1] is None: out[-1][1] = "a"
        else: out.append([ch, ""])
    n = len(out)
    for i in range(n - 1, -1, -1):  # schwa: silent at the end and in VC_CV
        if out[i][1] is None:
            nxt = i + 1 < n and out[i + 1][1] != "" and out[i + 1][0]
            out[i][1] = "" if i == n - 1 and n > 1 or (0 < i and out[i - 1][1] != "" and nxt) else "a"
    s = "".join(c + v for c, v in out)
    s = re.sub("ee$", "i", s); s = re.sub("oo$", "u", s)
    s = re.sub("viNd", "wiNd", s); s = re.sub("vaNt$", "waNt", s); s = re.sub("va(l|n)$", r"wa\1", s)
    s = re.sub("N(?=[bpm])", "m", s).replace("N", "n")
    for a, b in (("indar", "inder"), ("mandar", "mander"), ("beer", "bir"), ("eesh", "ish"), ("eea$", "ia")):
        s = re.sub(a, b, s)
    return s.capitalize()


def guessed(s):
    """Words of a name that are not in names.tsv, i.e. whose English spelling is only a rule-based guess."""
    return [w for w in s.split() if _n(w) not in WORDS and not any(_n(w).endswith(t) for t in TAIL)]


def name(s):
    return " ".join(word(w) for w in s.split())


ADDR = _table("address_words.tsv")


def address(s):
    s = re.sub(r"[\u0a00-\u0a7f]+", lambda m: ADDR.get(_n(m[0])) or word(m[0]), _n(s))
    s = re.sub(r"\bM[. ]C[. ]B\b", "MCB", s).replace("Number Not Available", "No number").replace("No. Number", "No number")
    s = unicodedata.normalize("NFC", s).replace("No..", "No.").replace("No.:", "No:").replace("H..", "H.")
    s = re.sub(r"(No\.|Number|Street|House|Near|,)(?=[A-Za-z\d])", r"\1 ", s)
    return re.sub(r"\s+", " ", s).replace(" ,", ",").strip()


def add_names(names):
    """{Punjabi word: English spelling} approved by a reviewer; affects every later build() in this process."""
    WORDS.update({_n(k): v for k, v in names.items()})
