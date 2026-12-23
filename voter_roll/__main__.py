"""Batch use without a server:  python -m voter_roll <pdf or folder>... [-o output]

Writes one .xlsx and three .csv (Punjabi, English, side by side) per PDF, plus summary.csv. Raw readings are kept in <output>/raw, so a stopped run continues where it was.
Corrections for roll.pdf are taken from roll.corrections.json beside it (the list build() accepts).
"""
import argparse, csv, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from . import build, extract, make_pool, to_csv, to_excel
from .export import SHEETS


def one(pdf, out, pool):
    line = {"file": pdf.name}
    try:
        raw = out / "raw" / f"{pdf.stem}.json"
        if not raw.exists() or raw.stat().st_mtime < pdf.stat().st_mtime:
            part = raw.with_suffix(".part")  # renamed when complete, so a stopped run leaves no half file
            part.write_text(json.dumps(extract(pdf, pool), ensure_ascii=False), encoding="utf-8")
            os.replace(part, raw)
        fixes = pdf.with_suffix(".corrections.json")
        r = build(json.loads(raw.read_text(encoding="utf-8")), json.loads(fixes.read_text(encoding="utf-8")) if fixes.exists() else ())
        (out / f"{pdf.stem}.xlsx").write_bytes(to_excel(r, pdf))
        for lang, title in SHEETS.items():
            (out / f"{pdf.stem} - {title}.csv").write_bytes(to_csv(r, lang))
        return dict(line, booth=r["header"]["booth"], ward=r["header"]["ward"], address=r["header"]["address"]["pa"], cards=r["counts"]["cards"],
                    deleted=r["counts"]["deleted"], to_review=r["to_review"], status="CHECK" if r["problems"] else "OK",
                    problems="; ".join(p["message"] for p in r["problems"]))
    except Exception as e:  # one bad PDF must not stop the rest
        return dict(line, status="FAILED", problems=f"{type(e).__name__}: {e}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="voter_roll")
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=Path("output"))
    a = ap.parse_args()
    pdfs = sorted({p.resolve() for x in a.paths for p in (x.glob("*.pdf") if x.is_dir() else [x])})
    if len({p.stem for p in pdfs}) < len(pdfs):
        ap.error("two PDFs share a file name")
    (a.output / "raw").mkdir(parents=True, exist_ok=True)
    t, done = time.time(), []
    with make_pool() as pool, ThreadPoolExecutor(2) as pairs:  # two PDFs at a time keeps every worker busy
        for i, line in enumerate(pairs.map(lambda p: one(p, a.output, pool), pdfs), 1):
            done.append(line)
            print(f"[{i}/{len(pdfs)}] {time.time() - t:.0f}s", *line.values(), sep=" | ", flush=True)
    with open(a.output / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["file", "booth", "ward", "address", "cards", "deleted", "to_review", "status", "problems"])
        w.writeheader()
        w.writerows(done)


if __name__ == "__main__":
    main()
