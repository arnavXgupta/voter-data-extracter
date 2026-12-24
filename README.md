# voter_roll

Punjabi electoral-roll PDF in (scanned or digital), checked voter records out: Punjabi, English, and both side by side.

## Run it (PowerShell)

    uv pip install -e ".[api]"
    .venv\Scripts\uvicorn voter_roll.api:app --port 8000

Open http://127.0.0.1:8000 for the page (`voter_roll/index.html`, one file, no build step). API docs are at `/docs`.

| Request | What it does |
|---|---|
| `POST /jobs` | send a PDF (form field `file`); answers at once with an `id` |
| `GET /jobs/{id}` | `waiting`, `reading` with progress, `done` with the three CSVs, counts and cards to check, or `failed` with a reason |
| `DELETE /jobs/{id}` | cancel, or drop a result that has been received |

- The server stores nothing: a PDF is deleted once read, a result is forgotten when the page has it or after 10 minutes.
- The page keeps results in the browser (IndexedDB) until they are removed there, so a refresh loses nothing.
- Run **one** server process (no `--workers`): jobs live in its memory, and it already uses several cores, about 250 MB each.
- There is no login: anyone who can reach the address can convert PDFs. Use HTTPS in front.
- Nirmala UI is needed to read the cards. It comes with Windows and is not bundled; elsewhere set `VOTER_ROLL_FONT` to a licensed copy.

To set it up on another Windows PC:

```
git clone https://github.com/arnavXgupta/voter-data-extracter.git
cd voter-data-extracter
uv venv
uv pip install -e ".[api]"
.venv\Scripts\uvicorn voter_roll.api:app --port 8000
```

## Without a server

    .venv\Scripts\python -m voter_roll <folder> -o output

The Python functions behind it are described in `voter_roll/__init__.py`.

## Tests

    python tests/test_voter_roll.py          # seconds; add FULL to read the verified sample roll and compare every field
    python tests/test_api.py
