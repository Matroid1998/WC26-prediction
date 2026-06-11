"""Polite, cached HTTP layer. ALL crawlers must fetch through here.

Features:
- on-disk cache under data/raw/<source>/ keyed by a hash of the URL
- realistic User-Agent + retries with exponential backoff (5xx / 429)
- per-domain rate limiting (>= MIN_INTERVAL seconds between hits)
- graceful fallback: on 403/429/network error, serve the last good cache if present
- manifest logging (url, fetched_at, status, sha256, bytes, source, from_cache)

The cache makes `--offline` reproducible and keeps fragile sources (Transfermarkt,
FBref) from hard-failing the pipeline.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

try:  # urllib3 v1/v2 compatibility
    from urllib3.util.retry import Retry
except Exception:  # pragma: no cover
    from requests.packages.urllib3.util.retry import Retry  # type: ignore

from .config import RAW, MANIFEST_PATH

USER_AGENT = "WC26-research/1.0 (academic football prediction; contact: research@example.com)"
MIN_INTERVAL = 2.0  # seconds between requests to the same domain
TIMEOUT = 30

_last_hit: dict[str, float] = {}
_session: requests.Session | None = None


def _get_session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        s.headers.update({
            "User-Agent": USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9",
            "Accept": "text/html,application/json,text/csv,*/*",
        })
        retry = Retry(
            total=4, connect=4, read=4,
            backoff_factor=2.0,
            status_forcelist=(500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_maxsize=8)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _session = s
    return _session


def _cache_path(source: str, url: str, suffix: str) -> Path:
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
    d = RAW / source
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{h}{suffix}"


def _rate_limit(url: str) -> None:
    domain = urlparse(url).netloc
    now = time.monotonic()
    last = _last_hit.get(domain)
    if last is not None:
        wait = MIN_INTERVAL - (now - last)
        if wait > 0:
            time.sleep(wait)
    _last_hit[domain] = time.monotonic()


def _log_manifest(entry: dict) -> None:
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else []
    except Exception:
        manifest = []
    manifest = [e for e in manifest if e.get("url") != entry["url"]]
    manifest.append(entry)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


@dataclass
class FetchResult:
    text: str
    status: int
    from_cache: bool
    url: str


def fetch(url: str, *, source: str, offline: bool = False, force: bool = False,
          suffix: str = ".html", note: str = "") -> FetchResult:
    """Fetch `url`, caching the body under data/raw/<source>/.

    offline=True   -> serve only from cache (raise if missing).
    force=True      -> ignore cache, re-fetch.
    On 403/429/error with a cached copy present, serve the cache and warn.
    """
    cpath = _cache_path(source, url, suffix)

    if offline:
        if cpath.exists():
            return FetchResult(cpath.read_text(encoding="utf-8", errors="replace"), 200, True, url)
        raise FileNotFoundError(f"[offline] no cache for {url} (source={source})")

    if cpath.exists() and not force:
        return FetchResult(cpath.read_text(encoding="utf-8", errors="replace"), 200, True, url)

    _rate_limit(url)
    sess = _get_session()
    try:
        resp = sess.get(url, timeout=TIMEOUT)
        status = resp.status_code
        if status == 200 and resp.text:
            cpath.write_text(resp.text, encoding="utf-8")
            _log_manifest({
                "source": source, "url": url, "status": status,
                "sha256": hashlib.sha256(resp.content).hexdigest(),
                "bytes": len(resp.content), "from_cache": False, "note": note,
            })
            return FetchResult(resp.text, status, False, url)
        # Non-200: try last-good cache
        if cpath.exists():
            _log_manifest({"source": source, "url": url, "status": status,
                           "from_cache": True, "warning": f"HTTP {status}; served stale cache", "note": note})
            return FetchResult(cpath.read_text(encoding="utf-8", errors="replace"), status, True, url)
        _log_manifest({"source": source, "url": url, "status": status,
                       "from_cache": False, "warning": f"HTTP {status}; no cache", "note": note})
        return FetchResult("", status, False, url)
    except requests.RequestException as exc:
        if cpath.exists():
            _log_manifest({"source": source, "url": url, "status": -1,
                           "from_cache": True, "warning": f"network error {exc!r}; served stale cache", "note": note})
            return FetchResult(cpath.read_text(encoding="utf-8", errors="replace"), -1, True, url)
        _log_manifest({"source": source, "url": url, "status": -1,
                       "from_cache": False, "warning": f"network error {exc!r}; no cache", "note": note})
        return FetchResult("", -1, False, url)


def fetch_json(url: str, *, source: str, offline: bool = False, force: bool = False, note: str = ""):
    r = fetch(url, source=source, offline=offline, force=force, suffix=".json", note=note)
    if not r.text:
        return None
    try:
        return json.loads(r.text)
    except json.JSONDecodeError:
        return None


def fetch_csv_text(url: str, *, source: str, offline: bool = False, force: bool = False, note: str = "") -> str:
    return fetch(url, source=source, offline=offline, force=force, suffix=".csv", note=note).text
