"""Refresh the static files the GitHub Pages build reads.

GitHub Pages cannot run server.py, so the published dashboard calls Binance
directly for candles and prices, and reads the forecast from api/*.json.
Run this after training new models, with server.py already running:

    python server.py          (in one terminal)
    python snapshot-site.py   (in another)

then commit and push the refreshed api/ folder.
"""

import json
import os
import urllib.request
from datetime import datetime, timezone

BASE = os.environ.get("DASH_URL", "http://127.0.0.1:8787")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api")


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def save(name, payload):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    print(f"wrote {name} ({os.path.getsize(path)} bytes)")


def main():
    os.makedirs(OUT, exist_ok=True)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    config = get("/api/config")
    config["generated_at"] = generated
    save("config.json", config)

    for trade in config.get("trades", []):
        payload = get(f"/api/longterm?trade={trade}")
        payload["generated_at"] = generated
        save(f"longterm-{trade}.json", payload)
        horizons = [(h.get("hours"), h.get("ok")) for h in payload.get("horizons", [])]
        print(f"  {trade} horizons: {horizons}")


if __name__ == "__main__":
    main()
