"""Run: python test_forecast.py"""
import math
from datetime import datetime, timedelta, timezone

from forecast import HORIZON, forecast, parse, render, update

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
series = {START + i * HOUR: 5 + math.sin(i / 10) for i in range(300)}
origin = START + 250 * HOUR

# no future data: changing everything after origin must not change the forecast
poisoned = {t: (v if t <= origin else 999.0) for t, v in series.items()}
assert forecast(series, origin) == forecast(poisoned, origin)
assert abs(forecast(series, origin) - series[origin + HORIZON]) < 0.05

latest = max(series)
new_p, _ = update("x", series, latest + HOUR, [], [])
assert len(new_p) == 1 and new_p[0]["target"] == (latest + HORIZON).isoformat()
assert update("x", series, latest + HOUR, new_p, [])[0] == [], "no duplicate forecast"
assert update("x", series, latest + HORIZON, [], [])[0] == [], "no forecast for the past"

later = {**series, latest + HORIZON: 7.0}
_, graded = update("x", later, latest + 7 * HOUR, new_p, [])
assert graded == [{"station": "x", "target": new_p[0]["target"], "actual": 7.0}]
assert update("x", later, latest + 7 * HOUR, new_p, graded)[1] == [], "graded once"

readings = [("2026-01-01T00:00:00+00:00", "1.5"), ("2026-01-01T00:15:00+00:00", "1.6"),
            ("2026-01-01T01:00:00+00:00", "-999999"), ("2026-01-01T02:00:00+00:00", None)]
assert parse({"features": [{"properties": {"time": t, "value": v}} for t, v in readings]}) == {START: 1.5}
preds = [{"station": "01646500", "target": f"2026-01-01T0{h}:00:00+00:00", "model": "5.0", "naive": "4.0"}
         for h in (1, 2)]
page = render(preds, [{"station": "01646500", "target": preds[0]["target"], "actual": "5.2"}], START)
assert "Average miss over 1 forecasts: model 0.200 ft, simple guess 1.200 ft" in page
assert "Model is ahead" in page and "<td>waiting</td>" in page and "<td>5.2</td>" in page
assert page.count("<svg") == 1 and page.count("<section>") == 3
print("all checks passed")
