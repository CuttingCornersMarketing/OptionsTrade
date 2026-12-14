"""Notification channels: none | stdout | file | webhook (Slack-compatible JSON). Only a summary is sent."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict

from .safety import ReadOnlyHttp

log = logging.getLogger(__name__)


def summary_text(report: Dict[str, Any]) -> str:
    h = report["headline"]
    c = h["counts"]
    head = "INCOMPLETE " if report["status"] != "complete" else ""
    top = [r for r in report["rows"] if r["signal"] in ("CALL", "PUT")][:8]
    picks = ", ".join(f"{r['ticker']} {r['signal']} ({max(r['prob_up'], r['prob_down']):.2f})" for r in top) or "none"
    return (f"{head}{report['kind']} report {report['session_date']} — published {report.get('published_et')} / "
            f"{report.get('published_ct')}: {c['CALL']} CALL, {c['PUT']} PUT, {c['NO TRADE']} NO TRADE. "
            f"Signals: {picks}. Warnings: {len(report.get('warnings', []))}. Research only — enter trades manually.")


def notify(cfg, report: Dict[str, Any]) -> None:
    ch = cfg.notify_channel
    text = summary_text(report)
    if ch == "none":
        return
    if ch == "stdout":
        print(text)
    elif ch == "file":
        p = Path(cfg.report_dir) / "notifications.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as f:
            f.write(text + "\n")
    elif ch == "webhook":
        url = os.environ.get("IOR_NOTIFY_WEBHOOK_URL")
        if not url:
            log.warning("webhook channel selected but IOR_NOTIFY_WEBHOOK_URL is not set")
            return
        try:
            ReadOnlyHttp().post_notification(url, {"text": text}, configured_url=url)
        except Exception as e:  # notification failure must never block publication
            log.warning("notification failed: %s", type(e).__name__)
