# Demand shock planner (NYC taxi forecasting through a shock)

A Streamlit app that replays the results of our MIS 382N project: how much does a demand forecast cost when
demand breaks? It compares tuned LightGBM, two pretrained foundation models (Chronos-Bolt small, TimesFM 3.0, both
zero-shot) and fixed 50/50 blends on 24-hour-ahead hourly forecasts for the 100 busiest NYC yellow-taxi zones,
Jul 2019 to Dec 2024.

**Tabs:** Forecast a day (runs Chronos-Bolt live on the 512 hours before any day, shows it against the tuned GBM, the blend and actual trips, and recommends a forecast from the drift alarm), Shock planner (your two cost inputs turn over- and under-forecast trips into cost, with a break-even ratio),
Forecast vs actual, Drift alarm (the Page-Hinkley detector from the project, adjustable), About and limits.

Nothing is retrained in the app. The planner and charts replay forecasts the team already saved. Only the Forecast a day tab runs a model, and it falls back to the saved forecast if the model can't load.

**Deploying with the live model:** torch is large, so the first build takes several minutes. In Streamlit Cloud's Advanced settings choose Python 3.12. If the build fails or runs out of memory, delete the last three lines of requirements.txt (the extra index, torch, chronos-forecasting); the app still works on saved forecasts.

## Run it

    pip install -r requirements.txt
    streamlit run app.py

The small files in `data/` are included. To rebuild them from the team's saved files (panel.parquet and the
pred_h24_*.npy forecasts, including the TimesFM quantile files):

    python precompute.py --inputs /path/to/inputs --out data --timesfm-dir /path/to/timesfm_files

## Deploy free (Streamlit Community Cloud)

1. Put this folder in a GitHub repo (`data/` is under 1 MB).
2. At share.streamlit.io choose the repo and set the main file to `app.py`.

## Limits

- The cost inputs are assumptions you enter, not measured costs.
- One shock (COVID), yellow cabs only, 100 zones chosen on the same data they are scored on.
- TimesFM 3.0 has a non-commercial license. Chronos-Bolt is Apache-2.0.

Data: NYC TLC Trip Record Data. Pretrained models used unchanged. The pipeline, normalization, tuning, drift detector
and shock tests are our team's work.
