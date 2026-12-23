"""Web page and HTTP API.   uvicorn voter_roll.api:app   then open http://127.0.0.1:8000  (API docs at /docs)

POST /jobs with a PDF -> an id; GET /jobs/{id} until it is "done" (the CSVs are in that answer) or "failed"; DELETE /jobs/{id}.
Nothing is stored: a PDF waits in a temporary folder and is deleted once read; results live in memory for KEEP seconds at most.
"""
# ponytail: jobs live in this one process and are lost if it restarts; a shared store (Redis) if you need several servers
import logging, shutil, tempfile, threading, uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

import voter_roll as V
from voter_roll.export import SHEETS

MAX_UPLOAD = 100 * 1024 * 1024
MAX_OPEN = 50  # PDFs waiting or being read
KEEP = 600
TEMP = "voter-roll-"
log = logging.getLogger("uvicorn.error")
lock = threading.Lock()
jobs = {}  # id -> what GET /jobs/{id} answers


class _Cancelled(Exception):
    pass


def _read(job_id, folder):
    """Runs in a background thread. folder: the TemporaryDirectory holding roll.pdf."""
    job, pool = jobs.get(job_id, {}), app.state.pool

    def on_progress(done, total):
        if job_id not in jobs:
            raise _Cancelled
        job["progress"] = [done, total]

    try:
        with folder:  # deletes the PDF, whatever happens
            if not job:
                return
            job["status"] = "reading"
            try:
                raw = V.extract(Path(folder.name) / "roll.pdf", pool, on_progress)
            except BrokenProcessPool:
                with lock:
                    pool.shutdown()  # until its other workers are gone they hold the PDF open and it cannot be deleted
                    if app.state.pool is pool:  # do not fail every later upload too
                        app.state.pool = V.make_pool()
                raise
        raw["file"] = job["file"]
        r = V.build(raw)
        end = {"status": "done", "result": {
            **{k: r[k] for k in ("header", "counts", "problems")},
            "check": [{k: v[k] for k in ("serial", "page", "voter_id", "review")} for v in r["voters"] if v["review"]],
            "files": {lang: {"name": f"{Path(job['file']).stem} - {title}.csv", "text": V.to_csv(r, lang).decode()} for lang, title in SHEETS.items()}}}
    except _Cancelled:
        return
    except V.UnsupportedPDF as e:
        end = {"status": "failed", "error": str(e)}
    except Exception:
        log.exception("reading a PDF failed")
        end = {"status": "failed", "error": "reading failed unexpectedly; please try again"}
    job.update(end)
    forget = threading.Timer(KEEP, jobs.pop, (job_id, None))
    forget.daemon = True
    forget.start()


@asynccontextmanager
async def _lifespan(app):
    for left in Path(tempfile.gettempdir()).glob(TEMP + "*"):  # a killed server could not delete its PDFs
        shutil.rmtree(left, ignore_errors=True)
    app.state.pool = V.make_pool()
    app.state.readers = ThreadPoolExecutor(2)  # two PDFs at a time keep every worker busy; the rest wait their turn
    yield
    jobs.clear()  # makes running readings stop at their next page
    app.state.readers.shutdown()
    app.state.pool.shutdown()


app = FastAPI(title="Voter roll reader", version="0.1.0", lifespan=_lifespan)


@app.middleware("http")
async def _limit(request: Request, call_next):
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD:
        return JSONResponse({"detail": "the file is larger than 100 MB"}, 413)
    return await call_next(request)


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/jobs", status_code=202)
def start(file: UploadFile):
    """Send a PDF; answers at once with the id to ask about."""
    if file.file.read(5) != b"%PDF-":
        raise HTTPException(415, "this is not a PDF file")
    if sum(j["status"] in ("waiting", "reading") for j in list(jobs.values())) >= MAX_OPEN:
        raise HTTPException(503, "too many PDFs are waiting; try again in a few minutes")
    file.file.seek(0)
    folder = tempfile.TemporaryDirectory(prefix=TEMP)
    with open(Path(folder.name) / "roll.pdf", "wb") as f:
        shutil.copyfileobj(file.file, f)
    job_id = uuid.uuid4().hex
    name = (file.filename or "roll.pdf").replace("\\", "/").rsplit("/", 1)[-1]
    jobs[job_id] = {"id": job_id, "file": name, "status": "waiting", "progress": None, "error": None, "result": None}
    app.state.readers.submit(_read, job_id, folder)
    return jobs[job_id]


@app.get("/jobs/{job_id}")
def status(job_id: str):
    """status: waiting, reading (progress = [pages read, pages]), done (with result) or failed (with error)."""
    if not (job := jobs.get(job_id)):
        raise HTTPException(404, "no such job, or its result has expired")
    return job


@app.delete("/jobs/{job_id}", status_code=204)
def forget(job_id: str):
    """Cancel a reading, or drop a result that has been received."""
    jobs.pop(job_id, None)
