"""Telegram notifier for the NNUE training loop (Actions + local).

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from the environment (repo
secrets on Actions). Silent no-op with a warning when unset, so pipelines
never crash because of a missing notification channel.

Usage:
  python scripts/tg_notify.py "message text"
  python scripts/tg_notify.py --title "TRAINING DONE" "epoch 12, val 321cp"
  from tg_notify import notify; notify("...", title="...")
"""
import argparse
import html
import os
import sys
import time

import requests


def notify(text: str, title: str = "", retries: int = 3) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        print(f"[tg] (unconfigured) {title}: {text}", flush=True)
        return False
    body = html.escape(text)
    if title:
        body = f"<b>{html.escape(title)}</b>\n{body}"
    run_url = ""
    if os.environ.get("GITHUB_RUN_ID"):
        run_url = (f"\n\n<a href=\"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
                   f"{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/"
                   f"{os.environ['GITHUB_RUN_ID']}\">run log</a>")
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat, "text": body + run_url,
                      "parse_mode": "HTML", "disable_web_page_preview": True},
                timeout=15)
            if r.status_code == 200:
                return True
            print(f"[tg] attempt {attempt}: HTTP {r.status_code} {r.text[:200]}",
                  flush=True)
        except Exception as e:  # noqa: BLE001 - notifications must never crash the run
            print(f"[tg] attempt {attempt}: {e!r}", flush=True)
        time.sleep(2 * attempt)
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default="")
    ap.add_argument("text", nargs="+")
    args = ap.parse_args()
    ok = notify(" ".join(args.text), title=args.title)
    sys.exit(0 if ok or not os.environ.get("TELEGRAM_BOT_TOKEN") else 1)
