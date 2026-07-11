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


def _download_original(client: httpx.Client, sound_id: int, dest: Path) -> None:
    for attempt in (0, 1):
        with client.stream(
            "GET",
            f"{API_ROOT}/sounds/{sound_id}/download/",
            headers={"Authorization": f"Bearer {oauth.token()}"},
            timeout=300,
        ) as resp:
            if resp.status_code == 401 and attempt == 0:
                oauth.refresh()
                continue
            resp.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in resp.iter_bytes(1 << 16):
                    f.write(chunk)
            return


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
    with httpx.Client(follow_redirects=True) as client:
        for meta in iter_search(query, client, api_key):
            if stop_flag.is_set():
                status["message"] = "stopped by user"
                break
            remaining = max_total_bytes - store.total_bytes()
            if remaining < MIN_REMAINING:
                status["message"] = "size budget reached"
                break
            if store.has_sound(meta["id"]):
                continue
            if meta.get("filesize", 0) > remaining:
                continue  # doesn't fit — try smaller results further down
            ext = meta.get("type") or "wav"
            fname = f"{meta['id']}.{ext}"
            fpath = audio_dir / fname
            try:
                _download_original(client, meta["id"], fpath)
            except (httpx.HTTPError, FreesoundError) as e:
                log.warning("failed to download sound %s: %s", meta["id"], e)
                fpath.unlink(missing_ok=True)
                if isinstance(e, FreesoundError):
                    raise  # auth problem — no point continuing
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
    status.update(total_bytes=store.total_bytes(), downloaded_count=n_new)
    return n_new
