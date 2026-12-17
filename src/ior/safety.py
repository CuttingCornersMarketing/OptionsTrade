"""Research-only guarantees.

* The only HTTP client in the codebase is ReadOnlyHttp. It issues GET requests to data hosts only.
* Brokerage / trading hosts are blocked outright, and order/position/account paths are refused on
  any host. The single exception to GET-only is posting a notification to the URL the operator
  configured (IOR_NOTIFY_WEBHOOK_URL, or the ntfy server in IOR_NTFY_TOPIC_URL).
* Every request attempt is appended to an in-process audit log that tests inspect.
* Secrets are redacted from log output.
"""
from __future__ import annotations

import logging
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

import httpx

BLOCKED_HOSTS = {
    "broker-api.alpaca.markets",
    "broker-api.sandbox.alpaca.markets",
    "api-fxtrade.oanda.com",
    "api-fxpractice.oanda.com",
}
BLOCKED_PATH = re.compile(r"/(orders?|positions|account|activities|exercise|watchlists?)(/|$|\?)", re.I)

# Alpaca's asset/contract reference lists live on the trading host. Only these read-only reference paths
# are reachable there, GET only; every other path on these hosts (orders, positions, account...) is refused.
TRADING_HOSTS_REFERENCE_ONLY = {"api.alpaca.markets", "paper-api.alpaca.markets"}
REFERENCE_PATH_PREFIXES = ("/v2/assets", "/v2/options/contracts", "/v2/calendar")

ALLOWED_DATA_HOSTS = {
    "data.alpaca.markets",
    "api.twelvedata.com",
    "data.sec.gov",
    "www.sec.gov",
    "efts.sec.gov",
}


class TradingCapabilityBlocked(PermissionError):
    pass


class ProviderUnavailable(RuntimeError):
    pass


@dataclass
class AuditEntry:
    method: str
    host: str
    path: str
    allowed: bool
    status: Optional[int] = None


AUDIT_LOG: List[AuditEntry] = []
_audit_lock = threading.Lock()


def _audit(e: AuditEntry) -> None:
    with _audit_lock:
        AUDIT_LOG.append(e)


def check_request(method: str, url: str, notification_url: Optional[str] = None) -> None:
    p = urlparse(url)
    host = (p.hostname or "").lower()
    if host in BLOCKED_HOSTS:
        _audit(AuditEntry(method, host, p.path, False))
        raise TradingCapabilityBlocked(f"host {host} is a trading host and is blocked")
    if host in TRADING_HOSTS_REFERENCE_ONLY:
        if method.upper() != "GET" or not p.path.startswith(REFERENCE_PATH_PREFIXES):
            _audit(AuditEntry(method, host, p.path, False))
            raise TradingCapabilityBlocked(f"{method} {host}{p.path} is not a read-only reference path")
        return
    if BLOCKED_PATH.search(p.path):
        _audit(AuditEntry(method, host, p.path, False))
        raise TradingCapabilityBlocked(f"path {p.path} is not a market-data path")
    if method.upper() == "GET":
        if host not in ALLOWED_DATA_HOSTS:
            _audit(AuditEntry(method, host, p.path, False))
            raise TradingCapabilityBlocked(f"host {host} is not an allowed data host")
        return
    if method.upper() == "POST" and notification_url and url == notification_url:
        return
    _audit(AuditEntry(method, host, p.path, False))
    raise TradingCapabilityBlocked(f"{method} requests are not permitted (research-only server)")


class TokenBucket:
    def __init__(self, rate_per_minute: int):
        self.capacity = max(1, rate_per_minute)
        self.tokens = float(self.capacity)
        self.rate = self.capacity / 60.0
        self.ts = time.monotonic()
        self.lock = threading.Lock()

    def take(self, sleep: Callable[[float], None] = time.sleep) -> None:
        with self.lock:
            while True:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.ts) * self.rate)
                self.ts = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                sleep((1 - self.tokens) / self.rate)


class ReadOnlyHttp:
    def __init__(
        self,
        headers: Optional[Dict[str, str]] = None,
        rate_per_minute: int = 180,
        max_retries: int = 4,
        timeout: float = 20.0,
        transport: Optional[httpx.BaseTransport] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._client = httpx.Client(headers=headers or {}, timeout=timeout, transport=transport)
        self.bucket = TokenBucket(rate_per_minute)
        self.max_retries = max_retries
        self.sleep = sleep

    def get(self, url: str, params: Optional[Dict[str, Any]] = None) -> Any:
        check_request("GET", url)
        p = urlparse(url)
        last_err: Optional[str] = None
        for attempt in range(self.max_retries + 1):
            self.bucket.take(self.sleep)
            try:
                r = self._client.get(url, params=params)
            except httpx.HTTPError as e:
                last_err = f"{type(e).__name__}"
                _audit(AuditEntry("GET", p.hostname or "", p.path, True, None))
            else:
                _audit(AuditEntry("GET", p.hostname or "", p.path, True, r.status_code))
                if r.status_code == 200:
                    return r.json()
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {r.status_code}"
                    ra = r.headers.get("Retry-After")
                    if ra and ra.isdigit():
                        self.sleep(min(float(ra), 60.0))
                        continue
                else:
                    # 4xx other than 429: do not retry (bad request / auth); message only, no body echo
                    raise ProviderUnavailable(f"HTTP {r.status_code} from {p.hostname}{p.path}")
            if attempt < self.max_retries:
                self.sleep(min(30.0, (2 ** attempt) + random.random()))
        raise ProviderUnavailable(f"{p.hostname}{p.path} unavailable after retries ({last_err})")

    def post_notification(self, url: str, payload: Dict[str, Any], configured_url: Optional[str]) -> int:
        check_request("POST", url, notification_url=configured_url)
        p = urlparse(url)
        r = self._client.post(url, json=payload)
        _audit(AuditEntry("POST", p.hostname or "", p.path, True, r.status_code))
        return r.status_code


class RedactingFilter(logging.Filter):
    def __init__(self, secrets: List[str]):
        super().__init__()
        self.secrets = [s for s in secrets if s]

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for s in self.secrets:
            msg = msg.replace(s, "****")
        record.msg, record.args = msg, ()
        return True


def install_log_redaction(secret_env_names: List[str]) -> None:
    import os

    vals = [os.environ.get(n, "") for n in secret_env_names]
    root = logging.getLogger()
    root.addFilter(RedactingFilter(vals))
    for h in root.handlers:
        h.addFilter(RedactingFilter(vals))


SECRET_ENV_NAMES = ["ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY", "TWELVEDATA_API_KEY", "IOR_NOTIFY_WEBHOOK_URL",
                    "IOR_NTFY_TOPIC_URL", "SEC_USER_AGENT"]
