"""FastAPI server: JSON API + static frontend for iterative dataset curation."""

import argparse
import logging
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import embeddings, freesound, layout
from .store import Store

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
AUDIO_DIR = DATA_DIR / "audio"
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="dscurate")
store: Store = None  # initialized in main()

# one background job at a time (download / embed / layout)
_job_lock = threading.Lock()
_job_thread: threading.Thread | None = None
_stop_flag = threading.Event()
job_status: dict = {"job": None, "running": False, "message": ""}


def _run_job(name: str, fn):
    global _job_thread
    with _job_lock:
        if _job_thread is not None and _job_thread.is_alive():
            raise HTTPException(409, f"a job is already running: {job_status['job']}")
        _stop_flag.clear()
        job_status.clear()
        job_status.update(job=name, running=True, message="starting...", error=None)

        def wrapper():
            try:
                fn()
            except Exception as e:
                log.exception("job %s failed", name)
                job_status["error"] = str(e)
                job_status["message"] = f"failed: {e}"
            finally:
                job_status["running"] = False

        _job_thread = threading.Thread(target=wrapper, daemon=True)
        _job_thread.start()


class DownloadReq(BaseModel):
    query: str = "horn"
    max_mb: float = 1024  # new audio to add, in MB


class LabelReq(BaseModel):
    ids: list[int]
    label: str | None  # None clears the label


@app.get("/api/state")
def get_state():
    sounds = store.all_sounds()
    classes = sorted({s["label"] for s in sounds if s["label"]})
    return {
        "sounds": sounds,
        "classes": classes,
        "total_bytes": store.total_bytes(),
        "job": job_status,
    }


@app.post("/api/download")
def start_download(req: DownloadReq):
    try:
        freesound.get_api_key()  # fail fast with a clear message
    except freesound.FreesoundError as e:
        raise HTTPException(400, str(e))
    max_bytes = int(req.max_mb * 1024 * 1024)
    _run_job(
        "download",
        lambda: freesound.download_batch(
            req.query, max_bytes, AUDIO_DIR, store, job_status, _stop_flag
        ),
    )
    return {"ok": True}


@app.post("/api/embed")
def start_embed():
    _run_job("embed", lambda: embeddings.embed_missing(store, AUDIO_DIR, job_status, _stop_flag))
    return {"ok": True}


@app.post("/api/layout")
def start_layout():
    _run_job("layout", lambda: layout.compute_layout(store, job_status))
    return {"ok": True}


@app.post("/api/stop")
def stop_job():
    _stop_flag.set()
    return {"ok": True}


@app.post("/api/label")
def set_label(req: LabelReq):
    if not req.ids:
        raise HTTPException(400, "no ids given")
    store.set_labels(req.ids, req.label or None)
    return {"ok": True}


@app.delete("/api/class/{label}")
def delete_class(label: str):
    items = store.filepaths_for_label(label)
    for _, fp in items:
        (AUDIO_DIR / fp).unlink(missing_ok=True)
    store.delete_sounds([i for i, _ in items])
    return {"ok": True, "deleted": len(items)}


@app.get("/audio/{sound_id}")
def get_audio(sound_id: int):
    fp = store.filepath(sound_id)
    if fp is None or not (AUDIO_DIR / fp).exists():
        raise HTTPException(404, "no such sound")
    return FileResponse(AUDIO_DIR / fp, media_type="audio/mpeg")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main():
    global store, DATA_DIR, AUDIO_DIR
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="dscurate: iterative audio dataset curation")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    DATA_DIR = args.data_dir
    AUDIO_DIR = DATA_DIR / "audio"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    store = Store(DATA_DIR / "dscurate.sqlite")

    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
