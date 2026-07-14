"""Freesound API client: text search (token auth) + original-file downloads (OAuth2).

Credentials (get them at https://freesound.org/apiv2/apply):
  * client secret / api key: FREESOUND_API_KEY env or ~/.freesound_api_key
  * client id:               FREESOUND_CLIENT_ID env or ~/.freesound_client_id

Search uses plain token auth. Downloading *original* files requires OAuth2;
tokens are cached in ~/.freesound_oauth.json and refreshed automatically.
"""

import json
import logging
import os
import threading
import time
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

API_ROOT = "https://freesound.org/apiv2"
FIELDS = "id,name,username,license,url,duration,tags,type,filesize"
PAGE_SIZE = 150
CC0_FILTER = 'license:"Creative Commons 0"'
TOKEN_FILE = Path.home() / ".freesound_oauth.json"
MIN_REMAINING = 512 * 1024  # stop when budget headroom drops below this


class FreesoundError(Exception):
    pass


def _read_cred(env: str, filename: str, what: str) -> str:
    val = os.environ.get(env, "").strip()
    if not val:
        f = Path.home() / filename
        if f.exists():
            val = f.read_text().strip()
    if not val:
        raise FreesoundError(
            f"No Freesound {what}. Set {env} or put it in ~/{filename} "
            "(from https://freesound.org/apiv2/apply)."
        )
    return val


def get_client_secret() -> str:
    return _read_cred("FREESOUND_API_KEY", ".freesound_api_key", "API key (client secret)")


def get_client_id() -> str:
    return _read_cred("FREESOUND_CLIENT_ID", ".freesound_client_id", "client id")


class OAuth:
    """OAuth2 token management with on-disk cache and auto-refresh."""

    def __init__(self):
        self._tok: dict | None = None
        if TOKEN_FILE.exists():
            try:
                self._tok = json.loads(TOKEN_FILE.read_text())
            except json.JSONDecodeError:
                self._tok = None

    @property
    def connected(self) -> bool:
        return self._tok is not None

    def authorize_url(self) -> str:
        return (
            f"{API_ROOT}/oauth2/authorize/"
            f"?client_id={get_client_id()}&response_type=code"
        )

    def _grant(self, **data) -> None:
        resp = httpx.post(
            f"{API_ROOT}/oauth2/access_token/",
            data={
                "client_id": get_client_id(),
                "client_secret": get_client_secret(),
                **data,
            },
            timeout=30,
        )
        if resp.status_code != 200:
            raise FreesoundError(f"OAuth token request failed ({resp.status_code}): {resp.text[:300]}")
        tok = resp.json()
        tok["expires_at"] = time.time() + tok.get("expires_in", 86400)
        self._tok = tok
        TOKEN_FILE.write_text(json.dumps(tok))
        TOKEN_FILE.chmod(0o600)

    def exchange_code(self, code: str) -> None:
        self._grant(grant_type="authorization_code", code=code.strip())

    def refresh(self) -> None:
        if not self._tok or "refresh_token" not in self._tok:
            raise FreesoundError("Not connected to Freesound — authorize first.")
        self._grant(grant_type="refresh_token", refresh_token=self._tok["refresh_token"])

    def token(self) -> str:
        if not self._tok:
            raise FreesoundError("Not connected to Freesound — authorize first.")
        if time.time() > self._tok.get("expires_at", 0) - 60:
            self.refresh()
        return self._tok["access_token"]


oauth = OAuth()


class Stopped(Exception):
    """User pressed stop while we were waiting out a rate limit."""


# ---- request pacing + 429 backoff -----------------------------------------
# Freesound throttles per credential (~60 req/min + a daily quota), and every
# file download is one API request, so all API calls go through one pacer.
MIN_INTERVAL = 1.1  # seconds between requests, ~54/min
MAX_BACKOFF = 600
_pace_lock = threading.Lock()
_last_request = 0.0


def _pace():
    global _last_request
    with _pace_lock:
        wait = _last_request + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def _interruptible_sleep(seconds: float, stop_flag=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if stop_flag is not None and stop_flag.is_set():
            raise Stopped()
        time.sleep(min(1.0, end - time.monotonic()))


def _request(
    client: httpx.Client, url: str, *, params=None, headers=None,
    stream=False, status=None, stop_flag=None, timeout=30,
) -> httpx.Response:
    """Paced GET that waits out 429s. Caller must close streamed responses."""
    for attempt in range(6):
        _pace()
        req = client.build_request("GET", url, params=params, headers=headers, timeout=timeout)
        resp = client.send(req, stream=stream)
        if resp.status_code != 429:
            return resp
        resp.close()
        try:
            wait = min(float(resp.headers.get("Retry-After", 0)), MAX_BACKOFF)
        except ValueError:
            wait = 0
        wait = wait or min(15 * 2**attempt, MAX_BACKOFF)
        msg = f"rate limited by Freesound, retrying in {int(wait)}s"
        log.warning(msg)
        if status is not None:
            status["message"] = msg
        _interruptible_sleep(wait, stop_flag)
    raise FreesoundError("Freesound keeps rate limiting (429) — try again later.")


def iter_search(query: str, client: httpx.Client, api_key: str, status=None, stop_flag=None):
    """Yield sound metadata dicts for a CC0 text search, in relevance order."""
    page = 1
    while True:
        if status is not None:
            status["message"] = f"searching {query!r} (page {page})…"
        resp = _request(
            client,
            f"{API_ROOT}/search/text/",
            params={
                "query": query,
                "filter": CC0_FILTER,
                "fields": FIELDS,
                "page_size": PAGE_SIZE,
                "page": page,
                "token": api_key,
            },
            status=status,
            stop_flag=stop_flag,
        )
        if resp.status_code == 401:
            raise FreesoundError("Freesound rejected the API key (401).")
        if resp.status_code >= 400:
            # don't propagate httpx's message — its URL contains the api key
            raise FreesoundError(f"Freesound search failed (HTTP {resp.status_code}).")
        data = resp.json()
        yield from data["results"]
        if not data.get("next"):
            return
        page += 1


def _download_original(
    client: httpx.Client, meta: dict, dest: Path, status=None, stop_flag=None
) -> None:
    total_mb = (meta.get("filesize") or 0) / 1048576
    for attempt in (0, 1):
        resp = _request(
            client,
            f"{API_ROOT}/sounds/{meta['id']}/download/",
            headers={"Authorization": f"Bearer {oauth.token()}"},
            stream=True,
            status=status,
            stop_flag=stop_flag,
            timeout=300,
        )
        try:
            if resp.status_code == 401 and attempt == 0:
                oauth.refresh()
                continue
            resp.raise_for_status()
            done = 0
            with open(dest, "wb") as f:
                for chunk in resp.iter_bytes(1 << 16):
                    if stop_flag is not None and stop_flag.is_set():
                        raise Stopped()
                    f.write(chunk)
                    done += len(chunk)
                    if status is not None:
                        of_total = f" / {total_mb:.1f}" if total_mb else ""
                        status["message"] = (
                            f"downloading {meta['name']!r}: "
                            f"{done / 1048576:.1f}{of_total} MB"
                        )
            return
        finally:
            resp.close()


def download_batch(
    query: str,
    max_total_bytes: int,
    audio_dir: Path,
    store,
    status: dict,
    stop_flag,
    on_downloaded=None,
):
    """Download original files until the *total* dataset size reaches the budget.

    Files whose reported size doesn't fit the remaining budget are skipped;
    the run stops once headroom drops below MIN_REMAINING or results run out.
    `on_downloaded(sound_id)` is called after each file lands (e.g. to queue
    embedding). `status` is mutated for progress; `stop_flag` aborts.
    """
    api_key = get_client_secret()
    oauth.token()  # fail fast if not authorized
    audio_dir.mkdir(parents=True, exist_ok=True)
    n_new = 0
    try:
        with httpx.Client(follow_redirects=True) as client:
            for meta in iter_search(query, client, api_key, status, stop_flag):
                if stop_flag.is_set():
                    status["message"] = "stopped by user"
                    break
                remaining = max_total_bytes - store.total_bytes()
                if remaining < MIN_REMAINING:
                    status["message"] = "size budget reached"
                    break
                if store.has_sound(meta["id"]) or store.is_rejected(meta["id"]):
                    continue  # already have it, or user discarded it earlier
                if meta.get("filesize", 0) > remaining:
                    continue  # doesn't fit — try smaller results further down
                ext = meta.get("type") or "wav"
                fname = f"{meta['id']}.{ext}"
                fpath = audio_dir / fname
                status["message"] = f"requesting {meta['name']!r}…"
                try:
                    _download_original(client, meta, fpath, status, stop_flag)
                except (httpx.HTTPError, FreesoundError, Stopped) as e:
                    fpath.unlink(missing_ok=True)
                    if isinstance(e, (FreesoundError, Stopped)):
                        raise  # auth problem or persistent throttling — stop the run
                    log.warning("failed to download sound %s: %s", meta["id"], e)
                    continue
                nbytes = fpath.stat().st_size
                store.add_sound(meta, fname, nbytes)
                n_new += 1
                if on_downloaded is not None:
                    on_downloaded(meta["id"])
                status.update(
                    total_bytes=store.total_bytes(),
                    downloaded_count=n_new,
                    message=f"downloaded {meta['name']!r}",
                )
    except Stopped:
        status["message"] = "stopped by user"
    status.update(total_bytes=store.total_bytes(), downloaded_count=n_new)
    return n_new
