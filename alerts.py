"""The one alert that needs a person: the model provider is failing.

    python alerts.py --once        # check the last 5 minutes now (REDIS_URL), exit 1 if it fired
    (the API also runs the check every minute in the background)

Condition: over the last 5 minutes, at least MIN_REQUESTS requests and more than 20% of them went to the fallback
model or ended in 503. Who gets it: Telegram (TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID), always logs/alerts.log.
What to do: README, section "Алерт".
Fires once per 15 minutes at most: an alert that repeats every minute gets muted, and then it counts for nothing.
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
ALERT_LOG = Path(os.getenv("ALERT_LOG", ROOT / "logs" / "alerts.log"))
WINDOW_MIN = 5
MIN_REQUESTS = int(os.getenv("ALERT_MIN_REQUESTS", "10"))   # 1 failure of 2 requests is noise, not an outage
THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.2"))
MUTE_S = 900


async def check(r) -> dict | None:
    """-> the alert if the condition holds now (fired or muted), else None."""
    now = int(time.time() // 60)
    total = {"requests": 0, "bad": 0, "fallback": 0, "provider_down": 0}
    for minute in range(now - WINDOW_MIN + 1, now + 1):
        for k, v in (await r.hgetall(f"win:{minute}")).items():
            total[k] = total.get(k, 0) + int(v)
    bad = total["bad"]               # failed over or 503: a request that did both counts once
    if total["requests"] < MIN_REQUESTS or bad / total["requests"] <= THRESHOLD:
        return None
    alert = {"alert": "provider_failing", "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **total,
             "rate": round(bad / total["requests"], 3), "window_min": WINDOW_MIN,
             "action": "README.md#алерт: check OpenRouter status, the fallback model's error rate, then decide on "
                       "switching AGENT_MODEL"}
    alert["fired"] = bool(await r.set("alert:provider_failing", "1", nx=True, ex=MUTE_S))
    if alert["fired"]:
        await notify(alert)
    return alert


async def notify(alert: dict):
    ALERT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ALERT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(alert, ensure_ascii=False) + "\n")
    print(f"ALERT {alert['alert']}: {alert['rate']:.0%} of {alert['requests']} requests failed over "
          f"(fallback {alert['fallback']}, 503 {alert['provider_down']})", file=sys.stderr)
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        text = (f"🚨 Tutor agent: провайдер моделі падає. {alert['rate']:.0%} з {alert['requests']} запитів за "
                f"{WINDOW_MIN} хв пішли на fallback або 503. Що робити: README, розділ «Алерт».")
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                await client.post(f"https://api.telegram.org/bot{token}/sendMessage", json={"chat_id": chat, "text": text})
        except httpx.HTTPError as e:     # the log line is written already: a dead Telegram must not hide the alert
            print(f"ALERT: telegram failed: {type(e).__name__}", file=sys.stderr)


async def loop(r, every: float = 60):
    while True:
        try:
            await check(r)
        except Exception as e:  # noqa: BLE001 - a Redis blip must not kill the checker for good
            print(f"alerts: check failed: {type(e).__name__}: {e}", file=sys.stderr)
        await asyncio.sleep(every)


async def main() -> int:
    import redis.asyncio as aioredis
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.parse_args()
    r = aioredis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"), decode_responses=True)
    try:
        alert = await check(r)
        print(json.dumps(alert, ensure_ascii=False) if alert else "ok: no alert")
        return 1 if alert else 0
    finally:
        await r.aclose()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
