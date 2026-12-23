"""Punjabi electoral-roll PDFs -> structured voter records.

    raw    = extract("roll.pdf", pool)      # slow (minutes); JSON-ready, store it
    result = build(raw, corrections)        # instant; call again whenever a reviewer changes something
    xlsx   = to_excel(result, "roll.pdf")   # bytes
    text   = to_csv(result, "both")         # bytes; "pa", "en" or "both" = side by side
    png    = card_image("roll.pdf", voter)  # bytes, the printed card to show next to a doubtful value

Nothing here keeps state or writes files, so a web service can own storage, users and jobs.
"""
from .reader import UnsupportedPDF
from .pipeline import build, card_image, extract, make_pool
from .export import to_csv, to_excel
from .english import add_names

__all__ = ["UnsupportedPDF", "add_names", "build", "card_image", "extract", "make_pool", "to_csv", "to_excel"]
