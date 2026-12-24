"""Ties the reader together: PDF -> raw reading -> checked, bilingual result."""
import ctypes, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed, wait
from pathlib import Path
from . import english as E, digital, reader  # reader first: it limits numpy's threads
import cv2, pymupdf

MAX_PAGES = 200  # uploads are untrusted; real rolls have about 40
FIELDS = {"epic": "voter_id", "name": "name", "rel": "relative", "kind": "relation", "addr": "address", "age": "age", "sex": "gender",
          "deleted": "deleted"}  # reader's name -> public name
RELATION = {"ਪਿਤਾ": "Father", "ਪਤੀ": "Husband", "ਮਾਤਾ": "Mother", "ਹੋਰ": "Other"}
GENDER = dict(zip(reader.SEX, ("Male", "Female", "Third gender")))
HEADER = ("booth", "ward", "address")


def _full_speed():
    """Windows runs programs without a visible window in "efficiency mode", measured 7x slower here; opt this process out."""
    if sys.platform == "win32":
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        state = (ctypes.c_ulong * 3)(1, 1, 0)  # PROCESS_POWER_THROTTLING_STATE: version, execution speed, off
        k.SetProcessInformation(k.GetCurrentProcess(), 4, state, ctypes.sizeof(state))


def make_pool(workers=None):
    """One pool per service process, shared by all jobs; each worker needs about 250 MB."""
    return ProcessPoolExecutor(workers or min(10, max(1, (os.cpu_count() or 2) - 2)), initializer=_full_speed)


def extract(pdf, pool, on_progress=lambda done, total: None):
    """Read a whole PDF (path). Blocks until done; raises UnsupportedPDF with a user-readable reason."""
    pdf = str(pdf)
    try:
        with pymupdf.open(stream=Path(pdf).read_bytes()) as d:  # not by path: a damaged file would stay open and undeletable
            if not d.is_pdf or d.needs_pass:
                raise reader.UnsupportedPDF("the file is not a readable PDF" if not d.is_pdf else "the PDF is password protected")
            n = len(d)
    except pymupdf.FileDataError:
        raise reader.UnsupportedPDF("the file is damaged or not a PDF") from None
    if not 3 <= n <= MAX_PAGES:
        raise reader.UnsupportedPDF(f"the PDF has {n} pages, not an electoral roll")
    if raw := pool.submit(digital.read, pdf).result():  # None: a scan
        on_progress(n - 1, n - 1)
        return {"file": Path(pdf).name, **raw}
    cover = pool.submit(reader.read_cover, pdf).result()  # a wrong file fails here, before any heavy work
    pages = [pool.submit(reader.read_page, (pdf, i)) for i in range(1, n)]
    try:
        for done, f in enumerate(as_completed(pages), 1):
            f.result()
            on_progress(done, n - 1)
    except BaseException:
        wait([f for f in pages if not f.cancel()])  # pages being read hold the PDF open; the caller may want to delete it
        raise
    return {"file": Path(pdf).name, "cover": cover, "cards": [q for f in pages for q in f.result()]}


def _both(pa, en):
    return {"pa": pa, "en": en}


def _clean(field, value, lang):
    """Check one correction; returns the value to store."""
    if field == "age":
        if not str(value).isdecimal() or not 18 <= int(value) <= 120:
            raise ValueError(f"age {value} is out of range")
        return int(value)
    if field == "deleted":
        if not isinstance(value, bool):
            raise ValueError("deleted must be true or false")
        return value
    if field in ("relation", "gender"):
        table = RELATION if field == "relation" else GENDER
        value = {en: pa for pa, en in table.items()}.get(value, value)
        if value not in table:
            raise ValueError(f"{field} must be one of {', '.join(table.values())}")
    if field == "voter_id" and not re.fullmatch(reader.EPIC, value):
        raise ValueError(f"{value} is not a valid voter ID")
    if lang not in ("pa", "en") or lang == "en" and field not in ("name", "relative", "address"):
        raise ValueError(f"{field} has no separate {lang} value")
    return value.strip()


def build(raw, corrections=()):
    """Raw reading + corrections -> result with English, official-totals check and the list of fields to review.

    corrections: [{"serial": 12, "field": "name", "value": "...", "lang": "pa"}]; serial 0 = the header (booth, ward, address).
    A Punjabi correction renews the English; lang "en" after it changes only the English spelling. Later corrections win.
    Correcting the Punjabi (or any language-free field), even to the same value, takes that field off the review list.
    """
    head, fixes = raw["cover"], {}
    for c in corrections:
        serial, field, lang = int(c["serial"]), c["field"], c.get("lang") or "pa"
        if field not in (FIELDS.values() if serial else HEADER):
            raise ValueError(f"unknown field {field!r}")
        if field not in ("age", "deleted") and not isinstance(c["value"], str):
            raise ValueError(f"{field} must be text")
        fixes[serial, field, lang] = _clean(field, c["value"], lang) if serial else c["value"].strip()
        if lang == "pa":
            fixes.pop((serial, field, "en"), None)

    get = lambda f: fixes.get((0, f, "pa"), head[f])
    address = get("address")
    header = {"booth": get("booth"), "ward": get("ward"), "address": _both(address, fixes.get((0, "address", "en")) or E.address(address))}
    unsure = [f for f in head["doubt"] if (0, f, "pa") not in fixes]

    voters, words = [], Counter()
    for serial, q in enumerate((q for q in raw["cards"] if "r" in q), head["first"]):
        v = {"serial": serial, "page": q["page"], "row": q["r"], "col": q["c"]}
        v["review"] = {FIELDS[f]: "stamped" if why == "stamped" else "unclear" for f, why in q.get("doubt", {}).items()}
        if "error" in q:
            v["review"] = dict.fromkeys(FIELDS.values(), "unreadable")
        for f, public in FIELDS.items():
            v[public] = q.get(f, {"age": None, "deleted": False}.get(public, ""))
            if (serial, public, "pa") in fixes:
                v[public] = fixes[serial, public, "pa"]
                v["review"].pop(public, None)
        words.update(E.guessed(v["name"]) + E.guessed(v["relative"]))
        for f, spell in (("name", E.name), ("relative", E.name), ("address", E.address)):
            v[f] = _both(v[f], fixes.get((serial, f, "en")) or spell(v[f]))
        v["relation"], v["gender"] = _both(v["relation"], RELATION.get(v["relation"], "")), _both(v["gender"], GENDER.get(v["gender"], ""))
        voters.append(v)
    if lost := {s for s, _, _ in fixes if s} - {v["serial"] for v in voters}:
        raise ValueError(f"no voter with serial {min(lost)}")

    live = [v for v in voters if not v["deleted"]]
    sexes = Counter(v["gender"]["en"] for v in live)
    counts = {"cards": len(voters), "deleted": len(voters) - len(live), "male": sexes["Male"], "female": sexes["Female"],
              "third_gender": sexes["Third gender"], "total": len(live)}
    official = {"cards": head["last"] - head["first"] + 1, "male": head["male"], "female": head["female"], "third_gender": head["third"],
                "total": head["total"]}
    problems = [{"code": "totals", "message": f"{k.replace('_', ' ')}: read {counts[k]}, cover page says {n}"}
                for k, n in official.items() if counts[k] != n]
    problems += [{"code": "page", "message": q["error"]} for q in raw["cards"] if "r" not in q]
    problems += [{"code": "repeated_id", "message": f"voter ID {i} appears {n} times"}
                 for i, n in Counter(v["voter_id"] for v in voters if v["voter_id"]).items() if n > 1]
    problems += [{"code": "cover", "message": f"check {f} on the cover page"} for f in unsure]
    part = re.search(r"-(\d+)-[A-Z]+\.pdf$", raw["file"], re.I)
    if part and part[1] != header["booth"]:
        problems.append({"code": "booth", "message": f"booth {header['booth']} on the cover, {part[1]} in the file name"})
    return {"file": raw["file"], "header": header, "counts": counts, "official": official, "problems": problems,
            "to_review": sum(bool(v["review"]) for v in voters), "voters": voters,
            "guessed_names": [{"pa": w, "en": E.word(w), "count": n} for w, n in words.most_common()]}


def page_img(d, i):
    return reader.page_img(d, i) if d[i].get_images() else digital.page_img(d[i])


def card_image(pdf, voter):
    """PNG of one printed card."""
    with pymupdf.open(str(pdf)) as d:
        return _png(page_img(d, voter["page"] - 1), voter)


def _png(page, voter):
    return cv2.imencode(".png", reader.card_img(page, voter["row"], voter["col"])[:175])[1].tobytes()
