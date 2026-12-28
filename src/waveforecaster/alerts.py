"""Send a GitHub issue alert when a spot is forecast to be Good.

Runs after the forecast in the hourly Action. Each spot-day is alerted once
(state kept in data/alerts_sent.json). Days from the 48-hour buoy model are
"Good surf"; days from the 15-day outlook within OUTLOOK_DAYS are a "heads-up".
Alerts go out once a day at 9 AM Pacific. All new spot-days go into a single issue, assigned to the
repo owner, so the GitHub app sends one phone notification.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
FORECAST = ROOT / "site" / "forecast.json"
STATE = ROOT / "data" / "alerts_sent.json"
PAGE = "https://charles171819.github.io/wave-forecaster/"
OUTLOOK_DAYS = 5     # heads-ups only this many days ahead; further out is too uncertain
LABEL = "surf-alert"


def find_good(forecast: dict, today: date) -> list[dict]:
    """Every Good spot-day, with whether it comes from the buoy model."""
    out = []
    for st in forecast["order"]:
        b = forecast["buoys"][st]
        for key, days in b["days"].items():
            for d in days:
                day = date.fromisoformat(d["date"])
                if d.get("left_tier", d["tier"]) != "good" or day < today:
                    continue
                confirmed = d["source"] == "buoy model"
                if not confirmed and day > today + timedelta(days=OUTLOOK_DAYS):
                    continue
                out.append({"spot": key, "name": forecast["spots"][key]["name"],
                            "date": d["date"], "confirmed": confirmed,
                            "wave_ft": d.get("wave_ft"), "period_s": d.get("period_s")})
    return out


def new_alerts(good: list[dict], sent: dict) -> list[dict]:
    """Spot-days not yet alerted, or upgraded from heads-up to confirmed."""
    out = []
    for g in good:
        k = f'{g["spot"]}|{g["date"]}'
        prev = sent.get(k)
        if prev is None or (g["confirmed"] and prev == "heads-up"):
            out.append(g)
    return out


def _day(s: str) -> str:
    return date.fromisoformat(s).strftime("%a %b %-d")


def issue_text(alerts: list[dict]) -> tuple[str, str]:
    conf = [a for a in alerts if a["confirmed"]]
    first = (conf or alerts)[0]
    names = sorted({a["name"] for a in alerts})
    kind = "Good surf" if conf else "Heads-up: good surf possible"
    title = f"🌊 {kind}: {first['name']} {_day(first['date'])}"
    if len(alerts) > 1:
        title += f" (+{len(alerts) - 1} more)"
    lines = []
    for a in sorted(alerts, key=lambda a: (a["date"], a["name"])):
        tag = "✅ likely" if a["confirmed"] else "🔭 outlook"
        size = f'{a["wave_ft"]} ft @ {a["period_s"]} s' if a.get("wave_ft") else ""
        lines.append(f'- **{a["name"]}**, {_day(a["date"])}: {tag}, {size} ([details]({PAGE}#{a["spot"]}))')
    body = ("\n".join(lines) + "\n\n✅ = 48-hour buoy model. 🔭 = 15-day outlook, can change.\n"
            f"Spots: {', '.join(names)}\n\n@charles171819")
    return title, body


ALERT_HOUR_LOCAL = 9  # Charlie: one notification a day, around 9 AM Pacific


def main() -> None:
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    if now.hour != ALERT_HOUR_LOCAL and not os.environ.get("FORCE_ALERTS"):
        print(f"alerts only go out at {ALERT_HOUR_LOCAL} AM Pacific; now {now:%H:%M}")
        return
    today = now.date()
    forecast = json.loads(FORECAST.read_text())
    sent = json.loads(STATE.read_text()) if STATE.exists() else {}
    alerts = sorted(new_alerts(find_good(forecast, today), sent), key=lambda a: (not a["confirmed"], a["date"]))
    # forget old days
    sent = {k: v for k, v in sent.items() if date.fromisoformat(k.split("|")[1]) >= today - timedelta(days=3)}
    if not alerts:
        print("no new good days")
        STATE.write_text(json.dumps(sent, indent=1, sort_keys=True))
        return
    title, body = issue_text(alerts)
    print(title + "\n" + body)
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if not token or not repo:
        print("no GITHUB_TOKEN; not sending")
        return
    owner = repo.split("/")[0]
    r = requests.post(f"https://api.github.com/repos/{repo}/issues",
                      headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                      json={"title": title, "body": body, "assignees": [owner], "labels": [LABEL]},
                      timeout=30)
    r.raise_for_status()
    print("created", r.json()["html_url"])
    for a in alerts:
        sent[f'{a["spot"]}|{a["date"]}'] = "confirmed" if a["confirmed"] else "heads-up"
    STATE.write_text(json.dumps(sent, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
