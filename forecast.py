"""Hourly river level forecaster that grades itself. Run: python forecast.py"""
import csv
import json
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

STATIONS = {
    "01646500": "Potomac River near Washington, DC",
    "07010000": "Mississippi River at St. Louis, MO",
    "11425500": "Sacramento River at Verona, CA",
}
HORIZON = timedelta(hours=6)
LAGS = [timedelta(hours=h) for h in (1, 3, 6)]
ROOT = Path(__file__).parent
PREDICTIONS = ROOT / "data" / "predictions.csv"
ACTUALS = ROOT / "data" / "actuals.csv"
PAGE = ROOT / "site" / "index.html"
PRED_COLS = ["station", "issued_at", "origin", "target", "model", "naive"]
ACTUAL_COLS = ["station", "target", "actual"]
URL = ("https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items?f=json"
       "&monitoring_location_id=USGS-{}&parameter_code=00065&time=P30D&limit=10000"
       "&properties=time,value&skipGeometry=true")


def parse(payload):
    """On-the-hour gauge heights (feet) as {datetime: float}."""
    series = {}
    for feature in payload["features"]:
        props = feature["properties"]
        time = datetime.fromisoformat(props["time"])
        if time.minute or props["value"] is None:
            continue
        value = float(props["value"])
        if value > -1000:  # USGS marks bad readings with -999999
            series[time] = value
    return series


def features(series, t):
    if t not in series or any(t - lag not in series for lag in LAGS):
        return None
    return [1.0] + [series[t] - series[t - lag] for lag in LAGS]


def forecast(series, origin):
    """Level at origin + HORIZON, using only readings up to origin. None if too little data."""
    past = {t: v for t, v in series.items() if t <= origin}
    rows, changes = [], []
    for t in past:
        row = features(past, t)
        if row and t + HORIZON in past:
            rows.append(row)
            changes.append(past[t + HORIZON] - past[t])
    now_row = features(past, origin)
    if now_row is None or len(rows) < 100:
        return None
    weights = np.linalg.lstsq(np.array(rows), np.array(changes), rcond=None)[0]
    return past[origin] + float(np.dot(weights, now_row))


def read(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append(path, cols, rows):
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, cols)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def update(station, series, now, predictions, actuals):
    """Return (new predictions, new actuals) for one station. Never rewrites old rows."""
    done = {(r["station"], r["target"]) for r in actuals}
    new_actuals = []
    for r in predictions:
        target = datetime.fromisoformat(r["target"])
        if r["station"] == station and (station, r["target"]) not in done and target in series:
            new_actuals.append({"station": station, "target": r["target"], "actual": series[target]})

    if not series:
        return [], new_actuals
    origin = max(series)
    target = origin + HORIZON
    made = {(r["station"], r["target"]) for r in predictions}
    # a forecast for a time that has already passed would be cheating
    if target <= now or (station, target.isoformat()) in made:
        return [], new_actuals
    model = forecast(series, origin)
    if model is None:
        return [], new_actuals
    return [{"station": station, "issued_at": now.isoformat(timespec="seconds"),
             "origin": origin.isoformat(), "target": target.isoformat(),
             "model": round(model, 3), "naive": series[origin]}], new_actuals


SERIES = [("actual", "Actual"), ("model", "Model"), ("naive", "Simple guess")]
STYLE = """
:root{color-scheme:light dark;--bg:#f5f6f8;--card:#fff;--ink:#191919;--muted:#666;--line:#e3e5e9;
--actual:#257de0;--model:#f47230;--naive:#00b894}
@media (prefers-color-scheme:dark){:root{--bg:#101112;--card:#191919;--ink:#efefef;--muted:#9c9c9c;
--line:#303236;--actual:#338ced;--model:#e76624;--naive:#00a888}}
body{font-family:system-ui,sans-serif;background:var(--bg);color:var(--ink);max-width:52rem;margin:auto;
padding:1.5rem 1rem;line-height:1.5}
h1{margin:0;font-size:1.8rem}h2{font-size:1.15rem;margin:0}
.muted,small,summary,th{color:var(--muted)}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:1.25rem;margin:1.25rem 0}
.stats{display:grid;grid-template-columns:repeat(2,1fr);gap:.75rem;margin:1rem 0}
@media (min-width:44rem){.stats{grid-template-columns:repeat(4,1fr)}}
.stats div{border:1px solid var(--line);border-radius:8px;padding:.6rem .8rem}
.stats b{display:block;font-size:1.5rem}
.legend{display:flex;gap:1rem;flex-wrap:wrap;font-size:.85rem}
.legend i{display:inline-block;width:1rem;height:3px;vertical-align:middle;margin-right:.35rem}
.chart{display:grid;grid-template-columns:3rem 1fr;gap:.25rem .5rem;font-size:.75rem;margin:.5rem 0}
.y,.x{display:flex;justify-content:space-between;color:var(--muted)}
.y{flex-direction:column;text-align:right}.x{grid-column:2}
svg{width:100%;height:180px;overflow:visible}
path{fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;vector-effect:non-scaling-stroke}
.grid{stroke:var(--line);stroke-width:1}
rect{fill:var(--ink);opacity:0}rect:hover{opacity:.08}
table{width:100%;border-collapse:collapse;font-size:.85rem;font-variant-numeric:tabular-nums}
td,th{padding:.3rem;border-bottom:1px solid var(--line);text-align:right}
td:first-child,th:first-child{text-align:left}
"""


def label(target):
    return target[5:16].replace("T", " ")


def chart(rows):
    """Inline SVG of the given forecasts; rows are dicts with target, model, naive, actual (or None)."""
    times = [datetime.fromisoformat(r["target"]) for r in rows]
    values = [float(r[key]) for r in rows for key, _ in SERIES if r[key] is not None]
    low, high = min(values), max(values)
    pad = (high - low) * .1 or .5
    low, high = low - pad, high + pad
    span = (times[-1] - times[0]).total_seconds() or 1
    xs = [600 * (t - times[0]).total_seconds() / span for t in times]
    parts = [f"<line class='grid' x1='0' x2='600' y1='{y}' y2='{y}' stroke='currentColor' "
             "vector-effect='non-scaling-stroke'/>" for y in (0, 90, 180)]
    for key, _ in SERIES:
        d, previous = "", None
        for x, t, r in zip(xs, times, rows):
            if r[key] is None:
                continue
            y = 180 * (high - float(r[key])) / (high - low)
            if previous and t - previous <= timedelta(hours=1):
                d += f"L{x:.1f} {y:.1f}"
            else:
                d += f"M{x:.1f} {y:.1f}h0"  # h0 keeps a lone point visible
            previous = t
        parts.append(f"<path style='stroke:var(--{key})' d='{d}'/>")
    width = 600 / len(rows)
    for x, r in zip(xs, rows):
        tip = ", ".join(f"{name} {float(r[key]):.2f} ft" for key, name in SERIES if r[key] is not None)
        parts.append(f"<rect x='{x - width / 2:.1f}' y='0' width='{width:.1f}' height='180'>"
                     f"<title>{label(r['target'])} UTC: {tip}</title></rect>")
    legend = "".join(f"<span><i style='background:var(--{key})'></i>{name}</span>" for key, name in SERIES)
    return (f"<div class='legend'>{legend}</div><div class='chart'>"
            f"<div class='y'><span>{high:.2f}</span><span>{(high + low) / 2:.2f}</span><span>{low:.2f}</span></div>"
            "<svg viewBox='0 0 600 180' preserveAspectRatio='none' role='img' "
            f"aria-label='River height in feet; values are in the table below'>{''.join(parts)}</svg>"
            f"<div class='x'><span>{label(rows[0]['target'])}</span><span>{label(rows[-1]['target'])} UTC</span></div></div>")


def stat(title, value, note):
    return f"<div><small>{title}</small><b>{value}</b><small>{note}</small></div>"


def render(predictions, actuals, now):
    actual = {(r["station"], r["target"]): float(r["actual"]) for r in actuals}
    sections = []
    for station, name in STATIONS.items():
        mine = sorted((r for r in predictions if r["station"] == station), key=lambda r: r["target"])
        rows = [{**r, "actual": actual.get((station, r["target"]))} for r in mine]
        scored = [r for r in rows if r["actual"] is not None]
        body = ""
        if rows:
            latest = rows[-1]
            body += "<div class='stats'>" + stat("Latest reading used", f"{float(latest['naive']):.2f} ft", "river height")
            body += stat("Forecast", f"{float(latest['model']):.2f} ft", f"for {label(latest['target'])} UTC")
            if scored:
                model = sum(abs(float(r["model"]) - r["actual"]) for r in scored) / len(scored)
                naive = sum(abs(float(r["naive"]) - r["actual"]) for r in scored) / len(scored)
                body += stat("Model average miss", f"{model:.3f} ft", "lower is better")
                body += stat("Simple guess miss", f"{naive:.3f} ft", "same height as now")
            body += "</div>"
        if scored:
            verdict = "Model is ahead" if model < naive else "Model is not beating the simple guess"
            body += (f"<p><strong>{verdict}.</strong> Average miss over {len(scored)} forecasts: "
                     f"model {model:.3f} ft, simple guess {naive:.3f} ft.</p>")
        else:
            body += "<p>No forecasts graded yet.</p>"
        if rows:
            cells = "".join(
                f"<tr><td>{label(r['target'])}</td><td>{float(r['model']):.2f}</td><td>{float(r['naive']):.2f}</td>"
                f"<td>{'waiting' if r['actual'] is None else r['actual']}</td></tr>" for r in reversed(rows[-24:]))
            body += (chart(rows[-48:]) + "<details><summary>Show the numbers</summary><table><thead><tr>"
                     "<th>Time (UTC)</th><th>Model (ft)</th><th>Simple guess (ft)</th><th>Actual (ft)</th>"
                     f"</tr></thead><tbody>{cells}</tbody></table></details>")
        sections.append(f"<section><h2>{name}</h2>{body}</section>")
    return ("<!DOCTYPE html><html lang='en'><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>River forecast scoreboard</title><style>{STYLE}</style><h1>River forecast scoreboard</h1>"
            "<p>River height 6 hours ahead, saved before the real reading exists, then graded. "
            "The simple guess is 'same height as now'.</p>"
            f"<p class='muted'>Data: USGS, provisional. Last run: {now:%Y-%m-%d %H:%M} UTC</p>"
            f"{''.join(sections)}</html>")


def main():
    predictions, actuals = read(PREDICTIONS), read(ACTUALS)
    failed = []
    for station in STATIONS:
        try:
            with urllib.request.urlopen(URL.format(station), timeout=60) as response:
                series = parse(json.load(response))
        except (OSError, ValueError, KeyError) as error:
            print(f"{station}: fetch failed: {error}", file=sys.stderr)
            failed.append(station)
            continue
        new_p, new_a = update(station, series, datetime.now(timezone.utc), predictions, actuals)
        append(PREDICTIONS, PRED_COLS, new_p)
        append(ACTUALS, ACTUAL_COLS, new_a)
        predictions += new_p
        actuals += new_a
        print(f"{station}: {len(series)} readings, {len(new_p)} new forecast, {len(new_a)} graded")
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(render(predictions, actuals, datetime.now(timezone.utc)), encoding="utf-8")
    if len(failed) == len(STATIONS):
        sys.exit("every station failed")


if __name__ == "__main__":
    main()
