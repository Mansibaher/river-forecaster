# River forecast scoreboard

Forecasts river height 6 hours ahead for three USGS stations, then grades itself against the real reading.

- Forecasts are appended before the target time and never rewritten; each hourly commit shows when they were made.
- Model: linear regression on the last 1, 3 and 6 hour changes, refit each run on 30 days of data.
- Baseline: "same height as now".
- Readings are provisional; the first value seen is the one graded.

## Run

```
pip install -r requirements.txt
python test_forecast.py
python forecast.py
```

Then open `site/index.html`.

## Put it online

1. Push this folder to a new public GitHub repository.
2. In the repository: Settings, Pages, Source: **GitHub Actions**.
3. Actions tab, `forecast`, **Run workflow**. After that it runs hourly (GitHub may delay or skip runs).
