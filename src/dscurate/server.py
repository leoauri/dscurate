"""FastAPI server: JSON API + static frontend for iterative dataset curation.

Three things run concurrently:
  * a user-triggered download job (Freesound originals via OAuth2),
  * an embed worker that picks up each file the moment it lands,
  * an auto-layout loop that refits UMAP whenever embeddings or labels change.
"""

import argparse
import logging
import os
import re
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import freesound, layout
from .embeddings import EmbedWorker
from .store import Store

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
AUDIO_DIR = DATA_DIR / "audio"
THUMB_DIR = DATA_DIR / "thumb"
STATIC_DIR = Path(__file__).parent / "static"

def _thumb_readme_text() -> str:
    return (
        "These files are low-quality versions generated for preview.\n"
        "They are cached transcodes used for fast in-browser auditioning, not originals.\n"
        f"Originals live in {os.path.relpath(AUDIO_DIR, THUMB_DIR)}\n"
    )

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
            _precache_wake.set()  # predictions may have changed; re-prioritize


class DownloadReq(BaseModel):
    query: str = "horn"
    max_mb: float = 1024  # total dataset size budget, in MB


class LabelReq(BaseModel):
    ids: list[int]
    label: str | None  # None clears the label


class IdsReq(BaseModel):
    ids: list[int]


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


@app.post("/api/delete")
def discard_sounds(req: IdsReq):
    """Delete the audio files of the selected sounds, sweeping a cluster clean.
    A labeled+embedded sound is kept (label + embedding) as a training anchor —
    that auditioning work is the whole point of curating, so it survives even
    when caught in the lasso. Everything else (unlabeled junk, or a sound with
    no embedding to anchor on) is removed outright: row and file both gone."""
    if not req.ids:
        raise HTTPException(400, "no ids given")
    items = store.filepaths_for_ids(req.ids)
    for sid, fp, _, _ in items:
        (AUDIO_DIR / fp).unlink(missing_ok=True)
        (THUMB_DIR / f"{sid}.mp3").unlink(missing_ok=True)
    keep = [sid for sid, _, label, has_emb in items if label and has_emb]
    drop = [sid for sid, _, label, has_emb in items if not (label and has_emb)]
    store.mark_files_deleted(keep)
    store.reject_sounds(drop)  # tombstone so a re-run of the query skips them
    store.delete_sounds(drop)
    # keep: embeddings + labels unchanged, so no layout refit (as delete_class);
    # drop: their points simply vanish from the next /api/state — no refit needed
    return {"ok": True, "deleted": len(items), "kept": len(keep)}


@app.delete("/api/class/{label}")
def delete_class(label: str):
    """Delete the audio files of a class, but keep embedded sounds (with their
    label + embedding) as training anchors so future downloads can still be
    predicted into this class. Rows without an embedding are dropped entirely."""
    items = store.filepaths_for_label(label)
    for sid, fp, _ in items:
        (AUDIO_DIR / fp).unlink(missing_ok=True)
        (THUMB_DIR / f"{sid}.mp3").unlink(missing_ok=True)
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

# playback goes through a disk-cached mono mp3: originals (multi-MB flac/wav)
# saturate slow tunnels and starve the /api/state poll
PLAY_SR = 32000
PLAY_MAX_BYTES = 1_500_000  # originals at most this big are served as-is
_play_lock = threading.Lock()


def _wav_browser_ok(path: Path) -> bool:
    import soundfile as sf

    try:
        info = sf.info(str(path))
    except Exception:
        return False
    return info.subtype in WAV_OK_SUBTYPES and info.samplerate <= WAV_MAX_SR


def _served_as_is(path: Path) -> bool:
    suffix = path.suffix.lower()
    return (path.stat().st_size <= PLAY_MAX_BYTES and suffix in BROWSER_OK
            and (suffix != ".wav" or _wav_browser_ok(path)))


def _play_file(sound_id: int, src: Path) -> Path:
    """Return a cached low-bitrate mono mp3 of src, transcoding on first use."""
    dest = THUMB_DIR / f"{sound_id}.mp3"
    with _play_lock:  # serialize: concurrent decodes of big files spike memory
        if dest.exists():
            return dest
        import librosa
        import soundfile as sf

        audio, _ = librosa.load(str(src), sr=PLAY_SR, mono=True)
        THUMB_DIR.mkdir(parents=True, exist_ok=True)
        readme = THUMB_DIR / "README"
        if not readme.exists():
            readme.write_text(_thumb_readme_text())
        tmp = dest.with_suffix(".tmp.mp3")
        sf.write(tmp, audio, PLAY_SR, format="MP3")
        tmp.rename(dest)
    return dest


@app.get("/audio/{sound_id}")
def get_audio(sound_id: int):
    fp = store.filepath(sound_id)
    if fp is None or not (AUDIO_DIR / fp).exists():
        raise HTTPException(404, "no such sound")
    path = AUDIO_DIR / fp
    if _served_as_is(path):
        return FileResponse(path)
    try:
        return FileResponse(_play_file(sound_id, path), media_type="audio/mpeg")
    except Exception as e:
        log.exception("transcode failed for %s", path)
        raise HTTPException(500, f"cannot decode {path.suffix} file: {e}")


# ---- playback pre-transcode ----
# warm the play cache ahead of auditioning, least confident prediction first:
# uncertain sounds sit between clusters and are the ones the user clicks, while
# confident ones merge into their cluster (layout.PRED_PULL) and rarely need a
# listen — those stay on-demand
PRECACHE_MAX_CONF = 0.9
_precache_wake = threading.Event()
_precache_failed: set[int] = set()


def _precache_loop():
    while True:
        _precache_wake.wait()
        _precache_wake.clear()
        for cand in store.audition_candidates(PRECACHE_MAX_CONF):
            if embed_worker.status["running"] or embed_worker.status["pending"]:
                break  # embedding is CPU-hungry; its layout refit re-wakes us
            if _precache_wake.is_set():
                break  # predictions changed; re-query for the new order
            sid = cand["id"]
            path = AUDIO_DIR / cand["filepath"]
            if (sid in _precache_failed or not path.exists()
                    or (THUMB_DIR / f"{sid}.mp3").exists() or _served_as_is(path)):
                continue
            try:
                _play_file(sid, path)
            except Exception:
                log.exception("pre-transcode failed for %s", path)
                _precache_failed.add(sid)
            time.sleep(0.2)  # let an on-demand /audio request grab the play lock


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main():
    global store, embed_worker, DATA_DIR, AUDIO_DIR, THUMB_DIR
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
    THUMB_DIR = DATA_DIR / "thumb"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    store = Store(DATA_DIR / "dscurate.sqlite")

    embed_worker = EmbedWorker(store, AUDIO_DIR, on_embedded=lambda: mark_dirty("base"))
    embed_worker.enqueue_missing()
    threading.Thread(target=_auto_layout_loop, daemon=True).start()
    threading.Thread(target=_precache_loop, daemon=True).start()
    _precache_wake.set()  # work through any backlog from previous sessions

    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
