"""python tests/test_api.py     drives the HTTP API with three pages of the sample roll (under a minute)"""
import sys, tempfile, time, unittest.mock
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pymupdf
from fastapi.testclient import TestClient
import voter_roll as V
from voter_roll import api
from voter_roll.api import TEMP, app

SAMPLE = next(Path(__file__).parents[1].glob("*-PAN-1-WI.pdf"))


def main():
    with pymupdf.open(SAMPLE) as src, pymupdf.open() as part:
        for p in (0, 2, 33):
            part.insert_pdf(src, from_page=p, to_page=p)
        pdf = part.tobytes()
    kept = lambda: list(Path(tempfile.gettempdir()).glob(TEMP + "*"))
    old = Path(tempfile.mkdtemp(prefix=TEMP))  # as if an earlier server had been killed
    (old / "roll.pdf").write_bytes(b"x")
    with TestClient(app) as c:
        post = lambda name, data: c.post("/jobs", files={"file": (name, data)})
        send = lambda data=pdf: post("part.pdf", data).json()["id"]

        def wait(job):
            while (r := c.get(f"/jobs/{job}").json())["status"] in ("waiting", "reading"):
                time.sleep(.1)
            return r

        assert not kept(), "leftovers are removed at start"
        assert "Voter roll" in c.get("/").text
        assert post("a.txt", b"hello").status_code == 415 and c.get("/jobs/nope").status_code == 404
        r = wait(send(b"%PDF-junk"))
        assert r["status"] == "failed" and "damaged" in r["error"] and not kept(), r

        job = send()  # a worker process crashes in the middle: this PDF fails cleanly ...
        time.sleep(3)
        assert c.get(f"/jobs/{job}").json()["status"] == "reading" and kept(), "finished before the crash could be tried"
        next(iter(app.state.pool._processes.values())).kill()
        r = wait(job)
        assert r["status"] == "failed" and "try again" in r["error"] and not kept(), r

        with unittest.mock.patch.object(V.pipeline, "as_completed", side_effect=V.UnsupportedPDF("not a roll page")):
            r = wait(send())  # rejected while other pages are still being read
        assert r["error"] == "not a roll page" and not kept(), r

        with unittest.mock.patch.object(api, "KEEP", 1):  # ... and the next ones work
            job, third, gone = send(), send(), send()
            assert c.delete(f"/jobs/{gone}").status_code == 204 and c.get(f"/jobs/{gone}").status_code == 404  # cancelled while waiting
            c.delete(f"/jobs/{third}")  # cancelled while being read
            r = wait(job)
        assert r["status"] == "done" and r["result"]["counts"]["cards"] == 60 and r["result"]["problems"], r["error"]
        files = r["result"]["files"]
        assert [f["name"] for f in files.values()] == [f"part - {t}.csv" for t in ("Punjabi", "English", "Side by side")]
        assert all(f["text"][0] == "\ufeff" and len(f["text"].splitlines()) == 64 for f in files.values())
        assert all(v["serial"] and v["review"] for v in r["result"]["check"])
        app.state.readers.submit(int).result()
        time.sleep(1.5)
        assert c.get(f"/jobs/{job}").status_code == 404, "results are forgotten"
        app.state.readers.shutdown()
        assert not kept() and all(j["status"] == "failed" for j in api.jobs.values()), "only the errors, for a while"
    print("OK")


if __name__ == "__main__":
    main()
