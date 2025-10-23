from __future__ import annotations
import json, threading, os
from functools import lru_cache
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class Http:
    _sess = None
    _lock = threading.Lock()

    def __init__(self, user_agent: str, retries_total: int = 5, backoff: float = 0.6):
        self.user_agent = user_agent
        self.retries_total = retries_total
        self.backoff = backoff

    def session(self) -> requests.Session:
        with Http._lock:
            if Http._sess is None:
                s = requests.Session()
                r = Retry(
                    total=self.retries_total,
                    backoff_factor=self.backoff,
                    status_forcelist=[429, 500, 502, 503, 504],
                    allowed_methods=["GET"],
                    raise_on_status=False,
                )
                a = HTTPAdapter(max_retries=r, pool_connections=50, pool_maxsize=50)
                s.mount("https://", a)
                s.mount("http://", a)
                s.headers.update(
                    {"Accept": "application/json", "User-Agent": self.user_agent}
                )
                Http._sess = s
            return Http._sess

    def get_json(self, url: str, headers: dict | None = None, timeout=30):
        r = self.session().get(url, headers=headers, timeout=timeout)
        if r.status_code in (400, 404, 410, 422, 451):
            return None
        r.raise_for_status()
        if r.headers.get("content-type", "").lower().startswith("application/json"):
            return r.json()
        # fallback: try json parse
        try:
            return json.loads(r.text)
        except Exception:
            return None


# tiny URL-level cache
@lru_cache(maxsize=8192)
def cached_get_json(url: str, ua: str) -> dict | list | None:
    return Http(ua).get_json(url)
