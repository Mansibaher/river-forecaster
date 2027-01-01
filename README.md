# River forecast scoreboard

Forecasts river height 6 hours ahead for three USGS stations, then grades itself against the real reading.

**[See the live scoreboard](https://mansibaher.github.io/river-forecaster/)**

## How it works

```mermaid
flowchart LR
    A[USGS river readings] --> B[Hourly GitHub Actions job]
    B --> C[Forecast 6 hours ahead]
    C --> D[(CSV files in Git)]
    A --> E[Grade past forecasts]
    D --> E
    E --> F[Public scoreboard on GitHub Pages]
```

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

## Limits

- GitHub can run the hourly job late or skip it.
- If only one or two stations fail to load, the run still succeeds.
