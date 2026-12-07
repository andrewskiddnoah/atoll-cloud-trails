import os, sys, glob, json, argparse
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloudtrail_index as ci
import numpy_boxes as nb

MIN_VALID, OBSCURED, TRAIL_E, MIN_AFT = (0.7, 0.33, 0.08, 100)


def read_dir(d, usecols=None, years=None):
    files = sorted(glob.glob(os.path.join(d, "*.csv")))
    if not files:
        raise SystemExit(f"no CSV files in {d}")
    parts = []
    for f in files:
        x = pd.read_csv(f, dtype={"key": str}, usecols=(lambda c: c in usecols) if usecols else None)
        if years and "time_ms" in x.columns:
            x = x[pd.to_datetime(x["time_ms"], unit="ms", utc=True).dt.year.isin(years).to_numpy()]
        parts.append(x)
    return pd.concat(parts, ignore_index=True)


def scene_quantities(tab, delta, ir_offset):
    c = nb.dcode(delta, ir_offset)
    out = pd.DataFrame(index=tab.index)
    for r in nb.REGIONS:
        n, k, cl = (tab[f"n_{r}"].astype(float), tab[f"k_{r}"].astype(float), tab[f"{c}_{r}"].astype(float))
        ok = (n > 0) & (k / n.where(n > 0) >= MIN_VALID)
        out[f"cf_{r}"] = np.where(ok, cl / k.where(k > 0), np.nan)
    out["cf_NM"] = (20 * out["cf_N"] + 30 * out["cf_M"]) / 50
    out["e"] = out["cf_NM"] - out["cf_U"]
    out["obscured"] = out["cf_C"] > OBSCURED
    return out


def load_scenes(tables_dir, scenes_dir, sites_csv, cal, years=""):
    yrs = [int(y) for y in str(years).split(",")] if years else None
    c = nb.dcode(cal["delta"], cal["ir_offset"])
    need = {"site_id", "key", "time_ms", "band"} | {f"{s}_{r}" for r in nb.REGIONS for s in ("n", "k", c)}
    tab = read_dir(tables_dir, usecols=need, years=yrs).drop_duplicates(["site_id", "key"])
    sc = read_dir(
        scenes_dir,
        usecols={
            "site_id",
            "key",
            "time_ms",
            "lst",
            "local_date",
            "wind_ok",
            "drop",
            "speed",
            "lcl_m",
            "sat",
            "dir10",
            "dir_from",
        },
        years=yrs,
    ).drop_duplicates(["site_id", "key"])
    sites = pd.read_csv(sites_csv).set_index("site_id")
    extra = [c for c in ["dir10", "dir_from"] if c in sc.columns]
    df = tab.merge(
        sc[["site_id", "key", "lst", "local_date", "wind_ok", "drop", "speed", "lcl_m", "sat"] + extra],
        on=["site_id", "key"],
        how="left",
    )
    if years:
        yrs = [int(y) for y in str(years).split(",")]
        df = df[pd.to_datetime(df["time_ms"], unit="ms", utc=True).dt.year.isin(yrs)]
    q = scene_quantities(df, cal["delta"], cal["ir_offset"])
    df = pd.concat([df, q], axis=1).copy()
    df["keep"] = (
        df["wind_ok"].astype(bool)
        & (df["drop"] == 0)
        & df["e"].notna()
        & df["cf_C"].notna()
        & ~df["obscured"].fillna(True)
    )
    df["date"] = df["local_date"]
    df["kind"] = df["site_id"].map(sites["kind"])
    df["flag"] = df["e"] > TRAIL_E
    return (df, sites)


def site_results(df, sites, show, min_aft=MIN_AFT, n_boot=1000):
    rows = []
    for sid, g in df.groupby("site_id"):
        kind = sites.loc[sid, "kind"]
        if kind not in show and kind != "ghost":
            continue
        ti = ci.trail_index(g, n_boot=n_boot, seed=0)
        aft = g[g["keep"] & (g["lst"] >= 13) & (g["lst"] < 16)]
        rows.append(
            dict(
                site_id=sid,
                kind=kind,
                atoll=sites.loc[sid].get("atoll", ""),
                TI=ti["TI"],
                lo=ti["lo"],
                hi=ti["hi"],
                n_aft=ti["n_aft"],
                n_mor=ti["n_mor"],
                scenes=len(g),
                kept=int(g["keep"].sum()),
                obscured_share=round(float(g["obscured"].mean()), 3),
                trail_share_aft=round(float((aft["e"] > TRAIL_E).mean()), 3) if len(aft) else np.nan,
            )
        )
    res = pd.DataFrame(rows)
    gh = res[(res["kind"] == "ghost") & (res["n_aft"] >= min_aft)]
    p95 = float(np.nanpercentile(gh["TI"], 95)) if len(gh) else np.nan
    res["above_ghost_p95"] = res["TI"] > p95
    res["ghost_rank_pct"] = [float((gh["TI"] < v).mean() * 100) if len(gh) else np.nan for v in res["TI"]]
    return (res, gh, p95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tables")
    ap.add_argument("scenes")
    ap.add_argument("sites")
    ap.add_argument("calibration")
    ap.add_argument("out")
    ap.add_argument("--show", default="anchor,ghost,control")
    ap.add_argument("--years", default="")
    ap.add_argument("--min-aft", type=int, default=MIN_AFT)
    a = ap.parse_args()
    if not os.path.exists(a.calibration):
        raise SystemExit("calibration.json missing: run 09_calibrate.py first (the cloud test is fixed before any TI)")
    cal = json.load(open(a.calibration))
    df, sites = load_scenes(a.tables, a.scenes, a.sites, cal, a.years)
    show = set(a.show.split(","))
    res, gh, p95 = site_results(df, sites, show, a.min_aft)
    os.makedirs(a.out, exist_ok=True)
    shown = res[res["kind"].isin(show)]
    shown.round(4).to_csv(os.path.join(a.out, "trail_index_by_site.csv"), index=False)
    gate = dict(
        calibration=cal,
        ghosts_used=int(len(gh)),
        ghost_TI_p50=float(np.nanmedian(gh["TI"])) if len(gh) else None,
        ghost_TI_p95=p95,
        years=a.years or "all",
    )
    for sid in ["Kiritimati", "Anaa", "Bermuda"]:
        if sid in set(res["site_id"]):
            r = res[res["site_id"] == sid].iloc[0]
            gate[sid] = {
                k: (
                    round(float(r[k]), 4)
                    if isinstance(r[k], (float, np.floating))
                    else int(r[k]) if isinstance(r[k], (int, np.integer, np.bool_)) else r[k]
                )
                for k in [
                    "TI",
                    "lo",
                    "hi",
                    "n_aft",
                    "n_mor",
                    "kept",
                    "obscured_share",
                    "trail_share_aft",
                    "ghost_rank_pct",
                    "above_ghost_p95",
                ]
            }
    if "Kiritimati" in gate:
        k = gate["Kiritimati"]
        gate["gate2_passed"] = bool(k["above_ghost_p95"] and k["n_aft"] >= a.min_aft)
    with open(os.path.join(a.out, "gate2.json"), "w") as f:
        json.dump(gate, f, indent=1, default=str)
    pd.set_option("display.width", 160)
    print(shown[shown["kind"] != "ghost"].round(3).to_string(index=False))
    print(
        f"\nghosts with >= {a.min_aft} afternoon scenes: {len(gh)}; ghost TI median {gate['ghost_TI_p50']}, 95th pct {p95:.4f}"
    )
    if "gate2_passed" in gate:
        print("Phase C gate 2 (Kiritimati > ghost 95th percentile):", "PASS" if gate["gate2_passed"] else "FAIL")


if __name__ == "__main__":
    main()
