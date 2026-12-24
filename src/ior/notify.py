"""Notification channels: none | stdout | file | webhook (Slack-compatible JSON) | ntfy (phone push via ntfy.sh
or a self-hosted ntfy server). Only a summary is sent; never credentials."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from .report import late_text
from .safety import ReadOnlyHttp

log = logging.getLogger(__name__)


def summary_text(report: Dict[str, Any]) -> str:
    h = report["headline"]
    c = h["counts"]
    head = ("INCOMPLETE " if report["status"] != "complete" else "") + ("LATE " if report.get("late_publication") else "")
    top = [r for r in report["rows"] if r["signal"] in ("CALL", "PUT")][:8]
    picks = ", ".join(f"{r['ticker']} {r['signal']} ({max(r['prob_up'], r['prob_down']):.2f})" for r in top) or "none"
    return (f"{head}{report['kind']} report {report['session_date']} — published {report.get('published_et')} / "
            f"{report.get('published_ct')}: {c['CALL']} CALL, {c['PUT']} PUT, {c['NO TRADE']} NO TRADE. "
            f"Signals: {picks}. Warnings: {len(report.get('warnings', []))}. Research only — enter trades manually.")


NTFY_MAX_BYTES = 3800  # ntfy accepts 4096 bytes per message; keep headroom


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _option_line(r: Dict[str, Any]) -> str:
    opt = r.get("options") or {}
    c = opt.get("candidate") or {}
    if not c:
        return f"   options: {opt.get('decision', 'n/a')} ({opt.get('reason') or 'no candidate'})"
    legs = " / ".join(f"{'+' if l['side'] > 0 else '-'}{l['contract']}" for l in c.get("legs", []))
    tag = "" if c.get("actionable") else " (provisional: re-check live quotes)"
    est = c.get("expected_pnl")
    est_txt = f", est ${est:+.0f}" if est is not None else ""
    return f"   {c.get('structure')}: {legs}; debit ${c.get('entry_debit')}, max loss ${c.get('max_loss')}{est_txt}{tag}"


def ntfy_message(report: Dict[str, Any]) -> Tuple[str, str, int, List[str]]:
    """(title, body, priority 1-5, tags) for a phone push. Body is plain text, trimmed to fit ntfy's limit."""
    h = report["headline"]
    c = h["counts"]
    kind = "Premarket" if report["kind"] == "premarket" else "Post-open update"
    incomplete = report["status"] != "complete"
    title = f"{'TEST ' if report.get('_test') else ''}{'INCOMPLETE ' if incomplete else ''}{kind} {report['session_date']}: {c['CALL']} CALL, {c['PUT']} PUT, {c['NO TRADE']} NO TRADE"
    lines = [f"Published {report.get('published_ct') or ''} ({report.get('published_et') or ''})".strip()]
    if report.get("late_publication"):
        lines.append(late_text(report))
    if h.get("market_summary"):
        lines.append(f"Market: {h['market_summary']}")
    sigs = [r for r in report["rows"] if r["signal"] in ("CALL", "PUT")]
    if sigs:
        lines.append("")
        for r in sigs:
            p = r["prob_up"] if r["signal"] == "CALL" else r["prob_down"]
            lines.append(f"{r['signal']} {r['ticker']}: P {_pct(p)}, exp move {r.get('expected_move_pct') or 0:.1f}%")
            lines.append(_option_line(r))
    else:
        watch = sorted(report["rows"], key=lambda r: -max(r["prob_up"], r["prob_down"]))[:5]
        if watch:
            lines.append("")
            lines.append("No signals. Closest to a signal:")
            for r in watch:
                side = "up" if r["prob_up"] >= r["prob_down"] else "down"
                lines.append(f"  {r['ticker']}: P {side} {_pct(max(r['prob_up'], r['prob_down']))}")
    warns = report.get("warnings") or []
    if warns:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in warns[:5])
    lines.append("")
    lines.append("Research only; no orders are placed. Check live quotes before acting.")
    body = "\n".join(lines)
    if len(body.encode()) > NTFY_MAX_BYTES:
        body = body.encode()[: NTFY_MAX_BYTES - 40].decode(errors="ignore") + "\n... (see the full report in the viewer)"
    priority = 4 if (incomplete or warns or sigs) else 3
    if report["kind"] != "premarket":
        priority = min(priority, 3)
    tags = ["warning"] if (incomplete or report.get("late_publication")) else (["chart_with_upwards_trend"] if sigs else ["memo"])
    return title, body, priority, tags


def ntfy_target(topic_url: str) -> Tuple[str, str]:
    """Split https://ntfy.sh/<topic> into (server root URL that receives the JSON publish, topic)."""
    p = urlparse(topic_url.strip())
    topic = p.path.strip("/")
    if p.scheme != "https" or not p.hostname or not topic or "/" in topic:
        raise ValueError("IOR_NTFY_TOPIC_URL must look like https://ntfy.sh/your-topic")
    return f"{p.scheme}://{p.netloc}/", topic


def send_ntfy(report: Dict[str, Any], topic_url: str, click_url: Optional[str] = None) -> int:
    root, topic = ntfy_target(topic_url)
    title, body, prio, tags = ntfy_message(report)
    payload: Dict[str, Any] = {"topic": topic, "title": title, "message": body, "priority": prio, "tags": tags}
    if click_url:
        payload["click"] = click_url
    return ReadOnlyHttp().post_notification(root, payload, configured_url=root)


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
    elif ch == "ntfy":
        url = os.environ.get("IOR_NTFY_TOPIC_URL")
        if not url:
            log.warning("ntfy channel selected but IOR_NTFY_TOPIC_URL is not set")
            return
        try:
            code = send_ntfy(report, url, os.environ.get("IOR_NTFY_CLICK_URL") or None)
            if code >= 300:
                log.warning("ntfy notification returned HTTP %s", code)
        except Exception as e:  # notification failure must never block publication
            log.warning("ntfy notification failed: %s", type(e).__name__)
    else:
        log.warning("unknown notify channel %r", ch)
