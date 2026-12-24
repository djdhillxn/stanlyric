"""Polite JSON requests: rate limited, patient with busy servers, and cached on disk."""

import hashlib
import json
import threading
import time

import requests

USER_AGENT = "stan-lyrics-research/0.1"
BUSY = {429, 500, 502, 503, 504}


class JsonClient:
    """Gets JSON from one API and keeps every response, so a re-run only fetches what is missing.

    When a server says it is busy, the client waits as long as the server asks and tries again,
    for up to `patience` seconds. Pass `refresh=True` to ignore saved responses, for example
    after a new album comes out.
    """

    def __init__(self, base_url, cache_dir, min_interval, patience=900, refresh=False):
        self.base_url = base_url
        self.cache_dir = cache_dir
        self.min_interval = min_interval
        self.patience = patience
        self.refresh = refresh
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def get(self, path, **params):
        """Return the JSON at `path`, from disk if it was fetched before."""
        key = hashlib.sha256(json.dumps([path, params], sort_keys=True).encode()).hexdigest()[:24]
        saved = self.cache_dir / f"{key}.json"
        if saved.exists() and not self.refresh:
            return json.loads(saved.read_text())["response"]

        response = self._fetch(path, params)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        partial = saved.with_suffix(f".{threading.get_ident()}.tmp")
        partial.write_text(json.dumps({"path": path, "params": params, "response": response}))
        partial.replace(saved)
        return response

    def _fetch(self, path, params):
        give_up = time.monotonic() + self.patience
        while time.monotonic() < give_up:
            self._wait_for_slot()
            try:
                reply = self.session.get(self.base_url + path, params=params, timeout=30)
            except (requests.ConnectionError, requests.Timeout):
                time.sleep(5)
                continue
            if reply.status_code not in BUSY:
                reply.raise_for_status()
                return reply.json()
            time.sleep(_requested_wait(reply))
        raise TimeoutError(f"{self.base_url}{path} was still busy after {self.patience} seconds")

    def _wait_for_slot(self):
        """Space requests at least `min_interval` seconds apart, across all threads."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_interval
        time.sleep(slot - now)


def _requested_wait(reply, default=5):
    """Seconds the server asked us to wait before trying again."""
    header = reply.headers.get("Retry-After", "")
    return int(header) if header.isdigit() else default
