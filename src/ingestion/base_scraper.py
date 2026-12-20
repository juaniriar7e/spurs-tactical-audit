"""Base HTTP scraper with mandatory rate-limiting, exponential backoff retries, and local bronze caching."""

from __future__ import annotations

import hashlib
import logging
import random
import time
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class RateLimitedScraper:
    """Reusable HTTP client obeying FBref/Understat rate limits and caching raw responses."""

    def __init__(self, scraping_cfg: dict[str, Any], cache_dir: Path) -> None:
        self.sleep_min = float(scraping_cfg.get("sleep_min_sec", 4.0))
        self.sleep_max = float(scraping_cfg.get("sleep_max_sec", 6.0))
        self.max_retries = int(scraping_cfg.get("max_retries", 4))
        self.backoff_base = float(scraping_cfg.get("backoff_base_sec", 5.0))
        self.timeout = float(scraping_cfg.get("request_timeout_sec", 30.0))
        self.use_cache = bool(scraping_cfg.get("use_cache", True))
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_request_ts: float = 0.0
        self.client = httpx.Client(
            headers={
                "User-Agent": str(
                    scraping_cfg.get(
                        "user_agent",
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
                    )
                ),
                "Accept-Language": "en-US,en;q=0.9",
            },
            timeout=self.timeout,
            follow_redirects=True,
        )

    def _cache_path(self, url: str, suffix: str = ".html") -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / f"{digest}{suffix}"

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        target_wait = random.uniform(self.sleep_min, self.sleep_max)
        if self._last_request_ts > 0 and elapsed < target_wait:
            sleep_for = target_wait - elapsed
            logger.debug("Rate limit sleep %.2fs", sleep_for)
            time.sleep(sleep_for)

    def fetch_text(self, url: str, cache_suffix: str = ".html") -> str:
        """Fetch URL text with local disk cache, mandatory sleep(4-6s), and retry backoff."""
        cache_file = self._cache_path(url, suffix=cache_suffix)
        if self.use_cache and cache_file.exists():
            logger.info("Cache hit: %s -> %s", url, cache_file.name)
            return cache_file.read_text(encoding="utf-8")

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._respect_rate_limit()
            try:
                self._last_request_ts = time.monotonic()
                resp = self.client.get(url)
                if resp.status_code == 200:
                    text = resp.text
                    if self.use_cache:
                        cache_file.write_text(text, encoding="utf-8")
                    return text
                if resp.status_code == 403:
                    raise PermissionError(
                        f"HTTP 403 Forbidden on {url}. The target site is blocking automated HTTP "
                        "requests (e.g. Cloudflare / anti-bot protection). Use FBref's official "
                        "'Share & Export -> Get table as CSV' and run `spurs-audit ingest --mode local`, "
                        "or run `spurs-audit run-all --mode synthetic`."
                    )
                if resp.status_code in {429, 500, 502, 503, 504}:
                    wait = self.backoff_base * (2 ** (attempt - 1)) + random.uniform(0.5, 2.0)
                    logger.warning(
                        "HTTP %d on %s (attempt %d/%d). Backing off %.1fs.",
                        resp.status_code,
                        url,
                        attempt,
                        self.max_retries,
                        wait,
                    )
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
            except PermissionError:
                raise
            except httpx.HTTPError as exc:
                last_err = exc
                wait = self.backoff_base * (2 ** (attempt - 1)) + random.uniform(0.5, 2.0)
                logger.warning(
                    "Request error on %s (attempt %d/%d): %s. Retrying in %.1fs.",
                    url,
                    attempt,
                    self.max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"Failed to fetch {url} after {self.max_retries} attempts: {last_err}"
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> RateLimitedScraper:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
