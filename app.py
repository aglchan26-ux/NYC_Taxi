"""
Demand-shock planner: what a taxi forecast costs you when demand breaks.

Replays the saved results of the NYC taxi shock project (24-hour-ahead hourly forecasts for the
100 busiest yellow-taxi zones, Jul 2019 - Dec 2024). Nothing here retrains a model: every number
comes from forecasts the team already produced. Run `python precompute.py` once to build ./data.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
if not DATA.exists():          # files were uploaded next to app.py instead of in a data/ folder
    DATA = Path(__file__).parent
PERIOD_ORDER = ["pre-shock", "shock", "recovery", "new normal"]
PERIOD_DATES = {"pre-shock": ("2019-07-01", "2020-02-29"), "shock": ("2020-03-01", "2020-12-31"),
                "recovery": ("2021-01-01", "2022-12-31"), "new normal": ("2023-01-01", "2024-12-31")}
KEY_MODELS = ["Seasonal naive", "GBM tuned", "Chronos-Bolt (pretrained)", "TimesFM 3.0 (pretrained)",
              "Blend: Chronos + tuned GBM", "Blend: TimesFM + tuned GBM"]
COLORS = {"Seasonal naive": "#9AA0A6", "GBM raw": "#555555", "GBM normalized": "#333333", "GBM tuned": "#141414",
          "GBM retrain every 6 months": "#8E6BBF", "GBM retrain every 3 months": "#B58BD8",
          "GBM retrain on drift alarm": "#C0504D", "Chronos-Bolt (pretrained)": "#3D7A1F",
          "TimesFM 3.0 (pretrained)": "#1F5FA8", "Blend: Chronos + tuned GBM": "#F5B700",
          "Blend: TimesFM + tuned GBM": "#E08A00"}

st.set_page_config(page_title="Demand shock planner", page_icon="🚖", layout="wide")


@st.cache_data
def load():
    gp = pd.read_csv(DATA / "by_group_period.csv")
    daily = pd.read_parquet(DATA / "daily.parquet")
    derr = pd.read_csv(DATA / "daily_error.csv", parse_dates=["day"])
    wape = pd.read_csv(DATA / "wape_table.csv", index_col=0)
    return gp, daily, derr, wape


def page_hinkley(x, delta=0.02, threshold=1.5, min_instances=14, cooldown=30):
    """Same detector as the team notebook: alarm when error rises persistently above its running mean."""
    alarms, mean, n, cum, cum_min, last = [], 0.0, 0, 0.0, 0.0, -10**9
    for i, v in enumerate(x):
        n += 1
        mean += (v - mean) / n
        cum += v - mean - delta
        cum_min = min(cum_min, cum)
        if n >= min_instances and cum - cum_min > threshold and i - last >= cooldown:
            alarms.append(i)
            mean, n, cum, cum_min, last = 0.0, 0, 0.0, 0.0, i
    return alarms


gp, daily, derr, wape = load()

st.title("🚖 Demand shock planner")
st.caption("What does a forecast cost when demand breaks? Replay of the NYC yellow-taxi shock project: 100 busiest zones, "
           "24-hour-ahead hourly forecasts, Jul 2019 to Dec 2024. All numbers are replayed from saved forecasts; nothing is retrained here.")

tab_plan, tab_fc, tab_drift, tab_about = st.tabs(["Shock planner", "Forecast vs actual", "Drift alarm", "About and limits"])

# ------------------------------------------------------------------ planner
with tab_plan:
    c1, c2 = st.columns([1, 1])
    with c1:
        group = st.selectbox("Zone group", ["All 100 zones", "Airports", "Manhattan", "Outer boroughs"])
        period = st.radio("Period", PERIOD_ORDER, index=1, horizontal=True)
    with c2:
        st.markdown("**Your costs (assumptions, not measured):**")
        c_over = st.number_input("Cost of an over-forecast trip (idle supply, per trip)", min_value=0.0, value=1.0, step=0.5)
        c_under = st.number_input("Cost of a missed trip (per trip)", min_value=0.0, value=3.0, step=0.5)
        window = st.number_input("Real trips in your planning window", min_value=100, value=10000, step=1000)

    models = st.multiselect("Models to compare", list(wape.index), default=KEY_MODELS)
    d = gp[(gp.group == group) & (gp.period == period) & (gp.model.isin(models))].copy()
    if d.empty:
        st.info("Pick at least one model.")
    else:
        d["over_per100"] = 100 * d.over / d.actual
        d["under_per100"] = 100 * d.under / d.actual
        d["WAPE"] = d.abs_err / d.actual
        d["net_bias_pct"] = 100 * (d.forecast / d.actual - 1)
        d["over_cost"] = d.over / d.actual * window * c_over
        d["under_cost"] = d.under / d.actual * window * c_under
        d["total_cost"] = d.over_cost + d.under_cost
        d = d.sort_values("total_cost")
        best, worst = d.iloc[0], d.iloc[-1]
        ref = d[d.model == "GBM tuned"]

        k1, k2, k3 = st.columns(3)
        k1.metric("Lowest-cost model", best.model.replace(" (pretrained)", "").replace("Blend: ", "Blend "))
        k2.metric("Cost per planning window", f"{best.total_cost:,.0f}")
        if not ref.empty and best.model != "GBM tuned":
            saved = ref.total_cost.iloc[0] - best.total_cost
            k3.metric("Saved vs tuned GBM", f"{saved:,.0f}", f"{100 * saved / ref.total_cost.iloc[0]:.0f}% lower")
        else:
            k3.metric("Highest-cost model", worst.model)

        fig = go.Figure()
        fig.add_bar(y=d.model, x=d.over_cost, name="Over-forecast cost (idle supply)", orientation="h", marker_color="#E08A00")
        fig.add_bar(y=d.model, x=d.under_cost, name="Missed-trip cost", orientation="h", marker_color="#1F5FA8")
        fig.update_layout(barmode="stack", height=60 + 48 * len(d), margin=dict(l=0, r=0, t=10, b=0),
                          yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.15),
                          xaxis_title=f"Cost per {window:,} real trips (your cost units)")
        st.plotly_chart(fig, width="stretch")

        show = d[["model", "WAPE", "over_per100", "under_per100", "net_bias_pct", "total_cost"]].rename(columns={
            "model": "Model", "over_per100": "Over per 100 real trips", "under_per100": "Missed per 100 real trips",
            "net_bias_pct": "Net bias %", "total_cost": "Total cost"})
        st.dataframe(show.style.format({"WAPE": "{:.3f}", "Over per 100 real trips": "{:.1f}", "Missed per 100 real trips": "{:.1f}",
                                        "Net bias %": "{:+.1f}", "Total cost": "{:,.0f}"}), hide_index=True, width="stretch")

        st.markdown("**Break-even between two models**")
        b1, b2 = st.columns(2)
        ma = b1.selectbox("Model A", list(d.model), index=0)
        mb = b2.selectbox("Model B", list(d.model), index=min(1, len(d) - 1))
        A, B = d[d.model == ma].iloc[0], d[d.model == mb].iloc[0]
        dO, dU = (A.over - B.over) / A.actual * 100, (A.under - B.under) / A.actual * 100
        if ma == mb:
            st.write("Pick two different models.")
        elif dO * dU < 0:
            ratio = -dO / dU
            cheaper_when_low = ma if dO < 0 else mb
            st.write(f"Per 100 real trips, {ma} makes {abs(dO):.1f} {'fewer' if dO < 0 else 'more'} over-forecasts and "
                     f"{abs(dU):.1f} {'fewer' if dU < 0 else 'more'} missed trips than {mb}. They cost the same when a missed trip "
                     f"costs **{ratio:.1f}x** an over-forecast trip. Below that ratio **{cheaper_when_low}** is cheaper, above it the other is.")
        else:
            winner = ma if (dO + dU) < 0 else mb
            st.write(f"**{winner}** is cheaper at every cost ratio here: it is no worse on both over-forecasts and missed trips.")
        st.caption("Over-forecast = forecast above actual trips (idle supply). Missed = forecast below actual. Both are summed over "
                   "zone-hours, so they add up to WAPE x 100. A real cost model would also need trips per driver-hour and the price "
                   "of a missed fare; the sliders above are placeholders you set.")

# ------------------------------------------------------------------ forecast vs actual
with tab_fc:
    f1, f2 = st.columns([1, 2])
    with f1:
        g = st.selectbox("Zone group ", ["Manhattan", "Airports", "Outer boroughs"], key="fcg")
        pick = st.radio("Window", ["Shock (Mar - Dec 2020)", "Pre-shock to recovery", "Everything"], index=0)
    with f2:
        ms = st.multiselect("Models ", list(wape.index), default=["GBM tuned", "Chronos-Bolt (pretrained)", "TimesFM 3.0 (pretrained)"], key="fcm")
    lo, hi = {"Shock (Mar - Dec 2020)": ("2020-02-15", "2020-12-31"), "Pre-shock to recovery": ("2019-07-01", "2022-12-31"),
              "Everything": ("2019-07-01", "2024-12-31")}[pick]
    dd = daily[(daily.group == g) & (daily.day >= lo) & (daily.day <= hi)]
    act = dd[dd.model == dd.model.cat.categories[0]].set_index("day").actual
    fig = go.Figure()
    fig.add_scatter(x=act.index, y=act.values, name="Actual trips", line=dict(color="#C9CDD2", width=6))
    for m in ms:
        s = dd[dd.model == m].set_index("day").forecast
        fig.add_scatter(x=s.index, y=s.values, name=m, line=dict(color=COLORS.get(m), width=1.5))
    fig.update_layout(height=440, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Trips per day (100-zone total)",
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    st.caption("Daily totals smooth out hour-to-hour noise, so these lines look closer than the zone-hour errors reported "
               "everywhere else (WAPE is scored on zone-hours). Actual demand is the thick grey line. In the shock the tuned GBM runs above it "
               "(about +7% in Manhattan, +14% at airports, +30% in the outer boroughs): it keeps expecting trips that don't come. "
               "In the outer boroughs the pretrained models overshoot the other way and run about 20% low.")

# ------------------------------------------------------------------ drift alarm
with tab_drift:
    st.markdown("A **drift alarm** watches each day's forecast error and fires when error stays above its own running average "
                "for long enough. Try the settings; the 9 combinations in the project report all fired within a few days of the shock.")
    s1, s2, s3, s4 = st.columns(4)
    delta = s1.select_slider("Wobble to ignore (delta)", [0.01, 0.02, 0.05], value=0.02)
    thr = s2.select_slider("Threshold", [1.0, 1.5, 2.0], value=1.5)
    mini = s3.slider("Min days before it can fire", 7, 30, 14)
    cool = s4.slider("Quiet days after an alarm", 7, 60, 30)
    x = derr.wape.clip(upper=0.5).to_numpy()
    idx = page_hinkley(x, delta, thr, mini, cool)
    alarm_days = list(derr.day.iloc[idx])
    tot = daily[daily.model == daily.model.cat.categories[0]].groupby("day").actual.sum()
    ma7 = tot.rolling(7).mean()
    onset = ma7[(ma7 < 0.85 * ma7.shift(14)) & (ma7.index >= "2020-02-15")].index[0]
    fig = go.Figure()
    fig.add_scatter(x=derr.day, y=derr.wape, name="Daily error (static raw-feature GBM)", line=dict(color="#555555", width=1))
    for i, a in enumerate(alarm_days):
        fig.add_vline(x=a, line_color="#C0504D", line_width=1.5, opacity=0.7)
    fig.add_vline(x=onset, line_dash="dash", line_color="#888888")
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(range=[0, 1.2], title="Daily WAPE"), showlegend=False)
    st.plotly_chart(fig, width="stretch")
    first = [a for a in alarm_days if a >= onset - pd.Timedelta(days=7)]
    early = [a for a in alarm_days if a < onset - pd.Timedelta(days=7)]
    st.write(f"Shock onset (dashed): **{onset.date()}**. First alarm at the shock: **{first[0].date() if first else 'none'}**"
             + (f" ({(first[0] - onset).days:+d} days)." if first else ".")
             + f" Alarms before the shock: {', '.join(str(a.date()) for a in early) if early else 'none'}.")
    st.info("**Business reading:** the alarm is the trigger for the planner. Detecting the shock was easy (days). What to do next was "
            "the hard part: retraining on fresh data barely helped, while a pretrained model that re-reads recent history did. "
            "So when the alarm fires, lean on the pretrained model or the blend.")

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown("""
### What this is
A replay of a class project (MIS 382N, UT Austin): can taxi demand forecasts keep working through a shock? COVID cut NYC yellow-cab
trips by 97% in April 2020 and demand never fully came back. We forecast hourly pickups 24 hours ahead for the 100 busiest zones and
scored four periods: pre-shock, shock, recovery, new normal.

### What the replay shows
- **Error doubled at the shock** (tuned GBM 0.135 to 0.285 WAPE) and stayed about 30% higher in 2023-24, mostly because quiet hours got quieter.
- **Pretrained models (Chronos, TimesFM) beat the tuned GBM in the shock** and not in calm periods. Their edge comes from over-forecasting far less.
- **Retraining bought little.** No schedule beat the static model significantly.
- **A fixed 50/50 blend** of a pretrained model and the tuned GBM was best or tied for best in all four periods.

### Read this before using it
- **The costs are your assumptions.** The app turns over- and under-forecast trips into cost with the two numbers you enter. It does not know your real economics.
- **Replay, not a live model.** Forecasts were produced earlier; this app does not retrain or call a model.
- **One shock.** COVID is a single extreme event. A slower shift might favor retraining more.
- **Yellow cabs only** (about 14% of for-hire trips), 90% of pickups in Manhattan. Uber and Lyft are not in the data.
- **The 100 zones were chosen on the same data they are scored on**, and the shock edge for Chronos and TimesFM is statistically narrow (p-values just under 0.05).
- **TimesFM 3.0 has a non-commercial license**; Chronos-Bolt is Apache-2.0. A company would need a permissively licensed model.

### Reuse and credits
Data: NYC TLC Trip Record Data. Pretrained models: Chronos-Bolt small (Amazon, Apache-2.0) and TimesFM 3.0 (Google), both used unchanged, zero-shot.
Libraries: LightGBM, pandas, NumPy, SciPy, Streamlit, Plotly. The forecasting pipeline, normalization, tuning, drift detector and shock tests are the team's.
""")
