"""python tests/test_voter_roll.py          quick checks, a few seconds
python tests/test_voter_roll.py FULL     also reads a whole verified roll (about 90 s) and compares every field

booth1.json holds the hand-verified values of the sample roll. It is real voter data: keep it out of public repos and deployments.
"""
import json, sys, tempfile
from pathlib import Path
import cv2, numpy as np, pymupdf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import voter_roll as V
from voter_roll import glyphs as G, pipeline as P

HERE = Path(__file__).parent
SAMPLE = next(iter(HERE.parent.glob("*-PAN-1-WI.pdf")), None)


def raises(kind, f, *a):
    try:
        f(*a)
    except kind as e:
        return str(e)
    raise AssertionError(f"{kind.__name__} expected")


def test_matching():
    for right, wrong in (("ਗੁਰਜੀਤ ਸਿੰਘ", "ਗੁਰਥੀਤ ਮਿੰਘ"), ("Z5-10407, St 6/3", "25-10407, St 6/3"), ("ਜ਼ੇਡ5 10436", "ਜੇਡ5 10486")):
        a = G.shrink(G.draw(right, width=300, dy=G.RISE if right[0] == "Z" else 0)[0])
        got = G.Line(cv2.GaussianBlur(a, (0, 0), .5), np.full_like(a, 255), G.ORG * G.Z).solve([wrong])
        assert got[0] == right and got[1] > .5, (right, got)


def test_build():
    card = dict(page=3, r=0, c=0, epic="SRY1234567", name="ਰਾਮ", rel="ਸ਼ਾਮ", kind="ਪਿਤਾ", addr="12", age=40, sex="ਪੁਰਸ਼", deleted=False, doubt={"name": "0.1/90"})
    raw = {"file": "x-PAN-4-WI.pdf", "cards": [card, dict(card, c=1, epic="SRY7654321", doubt={})],
           "cover": dict(booth="4", ward="2", address="ਨਗਰ", first=5, last=6, male=1, female=1, third=0, total=2, doubt=[])}
    r = V.build(raw)
    assert [v["serial"] for v in r["voters"]] == [5, 6] and r["to_review"] == 1 and {p["code"] for p in r["problems"]} == {"totals"}
    r = V.build(raw, [dict(serial=6, field="gender", value="Female"), dict(serial=5, field="name", value="ਰਾਮਾ"),
                      dict(serial=5, field="name", value="Rama Ji", lang="en")])
    assert r["problems"] == [] and r["to_review"] == 0 and r["voters"][0]["name"] == {"pa": "ਰਾਮਾ", "en": "Rama Ji"}
    json.dumps(r)
    one = V.build(raw, [dict(serial=5, field="name", value="Rama", lang="en")])["voters"][0]
    assert one["review"] and one["name"] == {"pa": "ਰਾਮ", "en": "Rama"}, "an English spelling fix does not confirm the Punjabi"
    rows = [line.split(",") for line in V.to_csv(r, "both").decode("utf-8-sig").splitlines()]
    assert rows[1] == ["4", "2", "ਨਗਰ", "Nagar"] and rows[4][:7] == ["5", "SRY1234567", "ਰਾਮਾ", "Rama Ji", "ਸ਼ਾਮ", "Sham", "ਪਿਤਾ"], rows
    assert len(rows[3]) == len(rows[4]) == 15
    for bad in (dict(serial=5, field="age", value=7), dict(serial=5, field="voter_id", value="X"), dict(serial=5, field="nope", value=""),
                dict(serial=99, field="age", value=40), dict(serial=5, field="name", value=5)):
        raises(ValueError, V.build, raw, [bad])


def test_bad_uploads(pool):
    with tempfile.TemporaryDirectory() as d:
        junk, text = Path(d, "a.pdf"), Path(d, "b.pdf")
        junk.write_bytes(b"not a pdf")
        with pymupdf.open() as doc:
            for _ in range(4):
                doc.new_page().insert_text((50, 50), "hello")
            doc.save(text)
        assert "damaged" in raises(V.UnsupportedPDF, V.extract, junk, pool)
        assert "not a scanned image" in raises(V.UnsupportedPDF, V.extract, text, pool)


def test_full_roll(pool):
    want = json.loads((HERE / "booth1.json").read_text(encoding="utf-8"))
    raw = V.extract(SAMPLE, pool, lambda done, total: print(f"\r{done}/{total} pages", end=""))
    val = lambda x: x["pa"] if isinstance(x, dict) else x
    r = V.build(raw)
    wrong = [(v["serial"], f, val(v[f]), t, f in v["review"]) for v, ts in zip(r["voters"], want, strict=True)
             for f, t in zip(P.FIELDS.values(), ts) if val(v[f]) != t]
    print(f"\r{len(wrong)} of {len(r['voters']) * 8} fields wrong, {sum(not w[4] for w in wrong)} not flagged; {r['to_review']} cards to review")
    print("not flagged:", [w for w in wrong if not w[4]])
    assert r["problems"] == [] and len(wrong) <= 30 and sum(not w[4] for w in wrong) <= 2, wrong[:40]
    fixed = V.build(raw, json.loads(SAMPLE.with_suffix(".corrections.json").read_text(encoding="utf-8")))
    assert all(val(v[f]) == t for v, ts in zip(fixed["voters"], want) for f, t in zip(P.FIELDS.values(), ts))
    assert V.to_excel(r, SAMPLE)[:2] == b"PK"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_matching()
    test_build()
    with V.make_pool() as pool:
        test_bad_uploads(pool)
        if "FULL" in sys.argv[1:]:
            test_full_roll(pool)
    print("OK")
