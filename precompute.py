"""
Build the small data files the Streamlit app reads.

Run once, from the folder that holds panel.parquet and the pred_h24_*.npy files
(the same files the team notebook and the TimesFM notebook use):

    python precompute.py --inputs /path/to/inputs --out data

Outputs (all small, safe to commit to GitHub):
  by_group_period.csv   per model x zone group x period: actual trips, over-forecast trips,
                        under-forecast trips, absolute error (the app turns these into cost)
  daily.parquet         per day x zone group x model: actual and forecast trips
  daily_error.csv       city-level daily WAPE of the static raw-feature GBM, the series the team drift detector watches (drift simulator input)
  wape_table.csv        the final WAPE table (copied from the notebook output, recomputed here)
Nothing here trains a model. It only re-reads saved forecasts.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PERIODS = {
    "pre-shock": ("2019-07", "2020-02"),
    "shock": ("2020-03", "2020-12"),
    "recovery": ("2021-01", "2022-12"),
    "new normal": ("2023-01", "2024-12"),
}
TEAM_FILES = {
    "Seasonal naive": "pred_h24_seasonal_naive.npy",
    "GBM raw": "pred_h24_GBM_raw.npy",
    "GBM normalized": "pred_h24_GBM_normalized.npy",
    "GBM tuned": "pred_h24_GBM_normalized_tuned.npy",
    "GBM retrain every 6 months": "pred_h24_GBM_normalized_retrain_every_6_months_last_12_months.npy",
    "GBM retrain every 3 months": "pred_h24_GBM_normalized_retrain_every_3_months_last_6_months.npy",
    "GBM retrain on drift alarm": "pred_h24_GBM_normalized_drift_triggered.npy",
}
GROUP_LABEL = {"airport": "Airports", "manhattan": "Manhattan", "other_boroughs": "Outer boroughs"}


def load_q(path, name, q, dst):
    a = np.load(Path(path) / f"pred_h24_{name}_q{q}.npy").astype("float64")
    a[dst] = np.nan
    return a


def main(inputs, out, timesfm_dir):
    inputs, out = Path(inputs), Path(out)
    timesfm_dir = Path(timesfm_dir) if timesfm_dir else inputs
    out.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(inputs / "panel.parquet")
    Y = panel.pivot(index="hour", columns="PULocationID", values="pickups").sort_index()
    hours, (T, Z) = Y.index, Y.shape
    y = Y.to_numpy("float64").reshape(-1)
    hf = np.repeat(hours.to_numpy(), Z)
    flags = panel.drop_duplicates("hour").set_index("hour").sort_index().reindex(hours)
    dst = np.repeat(flags["dst_transition_hour"].to_numpy().astype(bool), Z)
    zinfo = panel.drop_duplicates("PULocationID").set_index("PULocationID").loc[Y.columns]
    group = np.tile(zinfo["zone_group"].to_numpy(), T)

    P = {k: np.load(inputs / f).astype("float64") for k, f in TEAM_FILES.items()}
    cq = load_q(inputs, "chronos-bolt-small", 50, dst)
    tq = load_q(timesfm_dir, "timesfm-3", 50, dst)
    P["Chronos-Bolt (pretrained)"], P["TimesFM 3.0 (pretrained)"] = cq, tq
    P["Blend: Chronos + tuned GBM"] = 0.5 * cq + 0.5 * P["GBM tuned"]
    P["Blend: TimesFM + tuned GBM"] = 0.5 * tq + 0.5 * P["GBM tuned"]
    common = np.logical_and.reduce([~np.isnan(v) for v in P.values()])

    def pmask(a, b):
        lo = np.datetime64(pd.Period(a, "M").start_time)
        hi = np.datetime64((pd.Period(b, "M") + 1).start_time)
        return common & (hf >= lo) & (hf < hi)

    # 1. period x group x model sums
    rows = []
    for per, (a, b) in PERIODS.items():
        for g in list(GROUP_LABEL) + ["all"]:
            m = pmask(a, b) & ((group == g) if g != "all" else True)
            act = y[m].sum()
            for k, p in P.items():
                e = p[m] - y[m]
                rows.append(dict(period=per, group=GROUP_LABEL.get(g, "All 100 zones"), model=k, actual=act,
                                 over=np.clip(e, 0, None).sum(), under=np.clip(-e, 0, None).sum(),
                                 abs_err=np.abs(e).sum(), forecast=p[m].sum()))
    pd.DataFrame(rows).to_csv(out / "by_group_period.csv", index=False)

    # 2. daily totals by group (forecast vs actual chart)
    allm = common & (hf >= np.datetime64("2019-07-01"))
    day = pd.DatetimeIndex(hf[allm]).floor("D")
    frames = []
    for g in list(GROUP_LABEL):
        gm = (group[allm] == g)
        d = pd.DataFrame({"day": day[gm], "actual": y[allm][gm]})
        for k, p in P.items():
            d[k] = p[allm][gm]
        d = d.groupby("day").sum().reset_index()
        d["group"] = GROUP_LABEL[g]
        frames.append(d)
    daily = pd.concat(frames)
    daily = daily.melt(id_vars=["day", "group", "actual"], var_name="model", value_name="forecast")
    daily["actual"] = daily["actual"].round(0).astype("int32")
    daily["forecast"] = daily["forecast"].round(1).astype("float32")
    daily["model"] = daily["model"].astype("category")
    daily["group"] = daily["group"].astype("category")
    daily.to_parquet(out / "daily.parquet", index=False)

    # 3. daily city-level WAPE of the static normalized GBM (drift detector input)
    p = P["GBM raw"]
    dd = pd.DataFrame({"day": day, "y": y[allm], "ae": np.abs(y[allm] - p[allm])}).groupby("day").sum()
    dd["wape"] = dd["ae"] / dd["y"]
    dd[["wape"]].reset_index().to_csv(out / "daily_error.csv", index=False)

    # 4. WAPE table
    w = pd.DataFrame({per: {k: np.abs(v[pmask(a, b)] - y[pmask(a, b)]).sum() / y[pmask(a, b)].sum()
                            for k, v in P.items()} for per, (a, b) in PERIODS.items()})
    w.to_csv(out / "wape_table.csv")
    print(w.round(3))
    print("zone-hours scored:", int(pmask("2019-07", "2024-12").sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--timesfm-dir", default=None, help="folder with pred_h24_timesfm-3_q50.npy (default: --inputs)")
    a = ap.parse_args()
    main(a.inputs, a.out, a.timesfm_dir)
