"""FastAPI server: JSON API + static frontend for iterative dataset curation.

Three things run concurrently:
  * a user-triggered download job (Freesound originals via OAuth2),
  * an embed worker that picks up each file the moment it lands,
  * an auto-layout loop that refits UMAP whenever embeddings or labels change.
"""

import argparse
import functools
import logging
import re
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import freesound, layout
from .embeddings import EmbedWorker
from .store import Store

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
AUDIO_DIR = DATA_DIR / "audio"
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="dscurate")
store: Store = None  # initialized in main()
embed_worker: EmbedWorker = None

# ---- download job (one at a time) ----
_dl_thread: threading.Thread | None = None
_dl_stop = threading.Event()
download_status: dict = {"running": False, "message": ""}

# ---- auto layout ----
# "base" = re-run UMAP (embeddings changed, slow); "labels" = re-apply the
# label transform to existing base coords (labels changed, instant).
_layout_wake = threading.Event()
_dirty_lock = threading.Lock()
_dirty: set = set()
layout_status: dict = {"running": False, "message": "", "fits": 0}


def mark_dirty(kind: str):
    with _dirty_lock:
        _dirty.add(kind)
    _layout_wake.set()


def _auto_layout_loop():
    while True:
        _layout_wake.wait()
        time.sleep(0.3)  # batch rapid label edits
        with _dirty_lock:
            kinds = _dirty.copy()
            _dirty.clear()
            _layout_wake.clear()
        layout_status["running"] = True
        try:
            if "labels" in kinds:
                # instant feedback first; the slow refit follows.
                # predictions first: the label transform pulls unlabeled
                # points toward their predicted class.
                layout.update_predictions(store)
                layout.apply_labels(store, layout_status)
                layout_status["fits"] += 1
            if "base" in kinds:
                time.sleep(1.7)  # let a download/embed burst settle
                layout.compute_layout(store, layout_status)  # ends with apply_labels
                layout_status["fits"] += 1
        except Exception as e:
            log.exception("layout failed")
            layout_status["message"] = f"layout failed: {e}"
        finally:
            layout_status["running"] = False


class DownloadReq(BaseModel):
    query: str = "horn"
    max_mb: float = 1024  # total dataset size budget, in MB


class LabelReq(BaseModel):
    ids: list[int]
    label: str | None  # None clears the label


class CodeReq(BaseModel):
    code: str


def _oauth_state() -> dict:
    st = {"connected": freesound.oauth.connected, "authorize_url": None, "error": None}
    try:
        st["authorize_url"] = freesound.oauth.authorize_url()
    except freesound.FreesoundError as e:
        st["error"] = str(e)
    return st


@app.get("/api/state")
def get_state():
    sounds = store.all_sounds()
    classes = sorted({s["label"] for s in sounds if s["label"]})
    return {
        "sounds": sounds,
        "classes": classes,
        "total_bytes": store.total_bytes(),
        "download": download_status,
        "embed": embed_worker.status,
        "layout": layout_status,
        "oauth": _oauth_state(),
    }


@app.post("/api/download")
def start_download(req: DownloadReq):
    global _dl_thread
    try:
        freesound.get_client_secret()
        freesound.oauth.token()
    except freesound.FreesoundError as e:
        raise HTTPException(400, str(e))
    if _dl_thread is not None and _dl_thread.is_alive():
        raise HTTPException(409, "a download is already running")
    _dl_stop.clear()
    download_status.clear()
    download_status.update(running=True, message="starting...", error=None)

    def run():
        try:
            freesound.download_batch(
                req.query, int(req.max_mb * 1024 * 1024), AUDIO_DIR, store,
                download_status, _dl_stop, on_downloaded=embed_worker.enqueue,
            )
        except Exception as e:
            log.exception("download failed")
            detail = re.sub(r"token=[^&\s]+", "token=***", str(e))
            download_status["error"] = detail
            download_status["message"] = f"failed: {detail}"
        finally:
            download_status["running"] = False

    _dl_thread = threading.Thread(target=run, daemon=True)
    _dl_thread.start()
    return {"ok": True}


@app.post("/api/stop")
def stop_download():
    _dl_stop.set()
    return {"ok": True}


@app.post("/api/embed")
def enqueue_missing():
    n = embed_worker.enqueue_missing()
    return {"ok": True, "enqueued": n}


@app.post("/api/layout")
def request_layout():
    mark_dirty("base")
    return {"ok": True}


@app.post("/api/label")
def set_label(req: LabelReq):
    if not req.ids:
        raise HTTPException(400, "no ids given")
    store.set_labels(req.ids, req.label or None)
    # only the instant transform: the base map is purely acoustic, so label
    # edits never trigger a UMAP refit (refits ratchet class contraction)
    mark_dirty("labels")
    return {"ok": True}


@app.delete("/api/class/{label}")
def delete_class(label: str):
    """Delete the audio files of a class, but keep embedded sounds (with their
    label + embedding) as training anchors so future downloads can still be
    predicted into this class. Rows without an embedding are dropped entirely."""
    items = store.filepaths_for_label(label)
    for _, fp, _ in items:
        (AUDIO_DIR / fp).unlink(missing_ok=True)
    store.mark_files_deleted([i for i, _, has_emb in items if has_emb])
    store.delete_sounds([i for i, _, has_emb in items if not has_emb])
    # no mark_dirty: embeddings and labels are unchanged, so the layout inputs
    # are identical — a warm-started refit would only drift the map for nothing
    return {"ok": True, "deleted": len(items)}


@app.get("/oauth/callback")
def oauth_callback(code: str):
    freesound.oauth.exchange_code(code)
    return RedirectResponse("/")


@app.post("/api/oauth/code")
def oauth_code(req: CodeReq):
    try:
        freesound.oauth.exchange_code(req.code)
    except freesound.FreesoundError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


# formats browsers can play natively; anything else is transcoded for playback
BROWSER_OK = {".mp3", ".wav", ".ogg", ".oga", ".flac", ".m4a", ".aac", ".opus", ".webm"}


# WAV encodings browsers reliably decode; 24/32-bit or >48kHz often fail silently
WAV_OK_SUBTYPES = {"PCM_16", "PCM_U8"}
WAV_MAX_SR = 48000


def _wav_browser_ok(path: Path) -> bool:
    import soundfile as sf

    try:
        info = sf.info(str(path))
    except Exception:
        return False
    return info.subtype in WAV_OK_SUBTYPES and info.samplerate <= WAV_MAX_SR


@functools.lru_cache(maxsize=4)  # transcoded ambiances can be tens of MB each
def _transcode_wav(path_str: str) -> bytes:
    import io

    import soundfile as sf

    data, sr = sf.read(path_str)
    if sr > WAV_MAX_SR:
        from scipy.signal import resample_poly

        data = resample_poly(data, WAV_MAX_SR, sr, axis=0)
        sr = WAV_MAX_SR
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@app.get("/audio/{sound_id}")
def get_audio(sound_id: int, request: Request):
    fp = store.filepath(sound_id)
    if fp is None or not (AUDIO_DIR / fp).exists():
        raise HTTPException(404, "no such sound")
    path = AUDIO_DIR / fp
    suffix = path.suffix.lower()
    if suffix in BROWSER_OK and (suffix != ".wav" or _wav_browser_ok(path)):
        return FileResponse(path)
    try:
        wav = _transcode_wav(str(path))
    except Exception as e:
        log.exception("transcode failed for %s", path)
        raise HTTPException(500, f"cannot decode {path.suffix} file: {e}")
    # honor Range requests: Safari refuses media from non-range-capable endpoints
    headers = {"Accept-Ranges": "bytes"}
    m = re.match(r"bytes=(\d*)-(\d*)", request.headers.get("range", ""))
    if m and (m.group(1) or m.group(2)):
        start = int(m.group(1) or 0)
        end = min(int(m.group(2)) if m.group(2) else len(wav) - 1, len(wav) - 1)
        if start > end:
            raise HTTPException(416, "invalid range")
        headers["Content-Range"] = f"bytes {start}-{end}/{len(wav)}"
        return Response(wav[start:end + 1], status_code=206,
                        media_type="audio/wav", headers=headers)
    return Response(content=wav, media_type="audio/wav", headers=headers)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main():
    global store, embed_worker, DATA_DIR, AUDIO_DIR
    logging.basicConfig(level=logging.INFO)
    # the frontend polls /api/state every ~1s; keep that out of the access log
    logging.getLogger("uvicorn.access").addFilter(
        lambda record: "/api/state" not in record.getMessage()
    )
    # httpx logs full request URLs at INFO — including the api token in search
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="dscurate: iterative audio dataset curation")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    DATA_DIR = args.data_dir
    AUDIO_DIR = DATA_DIR / "audio"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    store = Store(DATA_DIR / "dscurate.sqlite")

    embed_worker = EmbedWorker(store, AUDIO_DIR, on_embedded=lambda: mark_dirty("base"))
    embed_worker.enqueue_missing()
    threading.Thread(target=_auto_layout_loop, daemon=True).start()

    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
