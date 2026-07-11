"""Minimal Freesound API client: text search + preview download up to a byte budget.

Uses token authentication (https://freesound.org/apiv2/apply). Downloads the
high-quality MP3 previews, which are available with a plain API token —
original files would require the full OAuth2 dance.
"""

import logging
import os
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

API_ROOT = "https://freesound.org/apiv2"
FIELDS = "id,name,username,license,url,duration,tags,previews"
PAGE_SIZE = 150
CC0_FILTER = 'license:"Creative Commons 0"'


class FreesoundError(Exception):
    pass


def get_api_key() -> str:
    key = os.environ.get("FREESOUND_API_KEY", "").strip()
    if not key:
        keyfile = Path.home() / ".freesound_api_key"
        if keyfile.exists():
            key = keyfile.read_text().strip()
    if not key:
        raise FreesoundError(
            "No Freesound API key. Set FREESOUND_API_KEY or put the key in "
            "~/.freesound_api_key (get one at https://freesound.org/apiv2/apply)."
        )
    return key


def iter_search(query: str, client: httpx.Client, api_key: str):
    """Yield sound metadata dicts for a CC0 text search, in relevance order."""
    page = 1
    while True:
        resp = client.get(
            f"{API_ROOT}/search/text/",
            params={
                "query": query,
                "filter": CC0_FILTER,
                "fields": FIELDS,
                "page_size": PAGE_SIZE,
                "page": page,
                "token": api_key,
            },
            timeout=30,
        )
        if resp.status_code == 401:
            raise FreesoundError("Freesound rejected the API key (401).")
        resp.raise_for_status()
        data = resp.json()
        yield from data["results"]
        if not data.get("next"):
            return
        page += 1


def download_batch(
    query: str,
    max_bytes: int,
    audio_dir: Path,
    store,
    status: dict,
    stop_flag,
):
    """Download previews until `max_bytes` of *new* audio has been added.

    `status` is mutated in place for progress reporting; `stop_flag` is a
    threading.Event that aborts the run when set.
    """
    api_key = get_api_key()
    audio_dir.mkdir(parents=True, exist_ok=True)
    new_bytes = 0
    n_new = 0
    with httpx.Client(follow_redirects=True) as client:
        for meta in iter_search(query, client, api_key):
            if stop_flag.is_set():
                status["message"] = "stopped by user"
                break
            if new_bytes >= max_bytes:
                break
            if store.has_sound(meta["id"]):
                continue
            preview_url = meta.get("previews", {}).get("preview-hq-mp3")
            if not preview_url:
                continue
            fname = f"{meta['id']}.mp3"
            fpath = audio_dir / fname
            try:
                with client.stream("GET", preview_url, timeout=60) as resp:
                    resp.raise_for_status()
                    with open(fpath, "wb") as f:
                        for chunk in resp.iter_bytes(1 << 16):
                            f.write(chunk)
            except httpx.HTTPError as e:
                log.warning("failed to download sound %s: %s", meta["id"], e)
                fpath.unlink(missing_ok=True)
                continue
            nbytes = fpath.stat().st_size
            store.add_sound(meta, fname, nbytes)
            new_bytes += nbytes
            n_new += 1
            status.update(
                downloaded_bytes=new_bytes,
                downloaded_count=n_new,
                message=f"downloaded {meta['name']!r}",
            )
    status.update(downloaded_bytes=new_bytes, downloaded_count=n_new)
    return n_new, new_bytes
