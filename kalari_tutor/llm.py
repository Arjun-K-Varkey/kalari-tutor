"""A small client for any OpenAI-compatible /chat/completions endpoint, with a disk cache and usage counters.

Standard library only, so it installs on a Raspberry Pi with nothing extra. The cache means a rerun of the
evaluation costs nothing, and KALARI_CACHE_ONLY=1 guarantees it.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict

from . import config

MAX_RETRIES = 8
_LAST_REQUEST_AT: float | None = None


class DailyQuotaError(RuntimeError):
    """Raised when an API error indicates the model's daily quota is exhausted."""


def _is_daily_quota(body: str) -> bool:
    low = body.lower()
    return "resource_exhausted" in low and ("perday" in low or "per day" in low or "per-day" in low)


def _retry_wait(err: urllib.error.HTTPError, err_body: str, attempt: int) -> float:
    ra = err.headers.get("Retry-After") if err.headers else None
    if ra:
        try:
            return max(0.0, float(ra))
        except ValueError:
            pass
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', err_body)
    if m:
        return max(0.0, float(m.group(1)))
    return min(90.0, 15.0 * (2 ** (attempt - 1)))


class Client:
    def __init__(self, base_url: str = config.BASE_URL, api_key: str = config.API_KEY,
                 cache_dir=config.CACHE, cache_only: bool = config.CACHE_ONLY,
                 min_interval: float | None = None):
        self.base_url, self.api_key = base_url, api_key
        self.cache_dir, self.cache_only = cache_dir, cache_only
        self.min_interval = config.MIN_INTERVAL if min_interval is None else min_interval
        self.exhausted_models: set[str] = set()
        self.usage = defaultdict(lambda: {"calls": 0, "cached": 0, "real": 0,
                                          "prompt_tokens": 0, "completion_tokens": 0})

    def chat(self, model: str, system: str, messages: list[dict], role: str, temperature: float = 0.3,
             max_tokens: int = 1200) -> str:
        """One chat completion. `role` is a label for the usage table (tutor, student, judge...)."""
        if not model:
            raise RuntimeError("set KALARI_TUTOR_MODEL (and optionally KALARI_STUDENT_MODEL, KALARI_JUDGE_MODEL)")
        body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}] + messages}
        key = hashlib.sha256(json.dumps([self.base_url, body], ensure_ascii=False, sort_keys=True)
                             .encode("utf-8")).hexdigest()[:24]
        path = self.cache_dir / f"{key}.json"
        u = self.usage[role]
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            u["cached"] += 1
        else:
            if self.cache_only:
                raise RuntimeError(f"KALARI_CACHE_ONLY=1 and no cached answer for this {role} call")
            data = self._post(body)
            u["real"] += 1
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        u["calls"] += 1
        usage = data.get("usage") or {}
        u["prompt_tokens"] += usage.get("prompt_tokens") or 0
        u["completion_tokens"] += usage.get("completion_tokens") or 0
        return (data["choices"][0]["message"].get("content") or "").strip()

    def _pace(self) -> None:
        global _LAST_REQUEST_AT
        if self.min_interval > 0 and _LAST_REQUEST_AT is not None:
            gap = self.min_interval - (time.monotonic() - _LAST_REQUEST_AT)
            if gap > 0:
                time.sleep(gap)
        _LAST_REQUEST_AT = time.monotonic()

    def _post(self, body: dict) -> dict:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json",
                   **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})}
        for attempt in range(1, MAX_RETRIES + 1):
            self._pace()
            req = urllib.request.Request(self.base_url + "/chat/completions", method="POST",
                                         data=payload, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=config.TIMEOUT) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code not in (429, 503):
                    raise
                err_body = e.read().decode("utf-8", errors="replace")
                if _is_daily_quota(err_body):
                    raise DailyQuotaError(f"Daily quota exhausted for model {body.get('model', '?')}") from e
                if attempt >= MAX_RETRIES:
                    raise
                wait = _retry_wait(e, err_body, attempt)
                print(f"[{e.code}] waiting {wait:.0f}s (attempt {attempt}/{MAX_RETRIES})", flush=True)
                time.sleep(wait)
        raise RuntimeError("unreachable")


def parse_json(text: str) -> dict:
    """The first JSON object in a model reply (models often wrap it in ``` fences or add a sentence)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
