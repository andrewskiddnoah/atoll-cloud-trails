import os, io, time, zipfile, tempfile, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
from pyproj import Geod

DATASET = "reanalysis-era5-single-levels-timeseries"
MONTHLY = "reanalysis-era5-single-levels-monthly-means"
VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "2m_dewpoint_temperature",
    "sea_surface_temperature",
    "surface_pressure",
]
SHORT = {"u10": "u10", "v10": "v10", "t2m": "t2m", "d2m": "d2m", "sst": "sst", "sp": "sp"}
GEOD = Geod(ellps="WGS84")
UPWIND_KM = 30.0
PASS1_YEAR = "2023"
QUEUE_WAIT_S = 120
QUEUE_MAX_WAITS = 90


def snap(v):
    return float(np.round(v * 4) / 4)


def is_queue_full(err):
    m = str(err).lower()
    return "queued requests" in m or ("rejected" in m and "maximum" in m)


def retrieve(variables, lon, lat, date_range, tries=4):
    import cdsapi, xarray as xr

    c = cdsapi.Client(quiet=True, progress=False)
    req = {
        "variable": variables,
        "location": {"longitude": round(lon, 3), "latitude": round(lat, 3)},
        "date": [date_range],
        "data_format": "netcdf",
    }
    k = waits = 0
    while True:
        try:
            with tempfile.TemporaryDirectory() as td:
                target = os.path.join(td, "out.bin")
                c.retrieve(DATASET, req, target)
                raw = open(target, "rb").read()
                if raw[:2] == b"PK":
                    frames = []
                    with zipfile.ZipFile(io.BytesIO(raw)) as z:
                        for n in z.namelist():
                            if n.endswith(".nc"):
                                p = os.path.join(td, os.path.basename(n))
                                open(p, "wb").write(z.read(n))
                                frames.append(xr.open_dataset(p).load().to_dataframe())
                    df = pd.concat(frames, axis=1)
                else:
                    df = xr.open_dataset(target).load().to_dataframe()
            df = df.reset_index()
            tcol = "valid_time" if "valid_time" in df.columns else "time"
            df = df.rename(columns={tcol: "time_utc"})
            keep = ["time_utc"] + [v for v in SHORT if v in df.columns]
            df = df.loc[:, ~df.columns.duplicated()][keep]
            df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
            return df.drop_duplicates("time_utc").sort_values("time_utc").reset_index(drop=True)
        except Exception as e:
            if is_queue_full(e) and waits < QUEUE_MAX_WAITS:
                waits += 1
                if waits == 1 or waits % 10 == 0:
                    print(
                        f"    queue full at Copernicus, waiting ({waits * QUEUE_WAIT_S // 60} min so far)", flush=True
                    )
                time.sleep(QUEUE_WAIT_S)
                continue
            k += 1
            if k >= tries:
                raise
            print(f"    retry {k} after: {str(e)[:120]}", flush=True)
            time.sleep(30 * k)


def circ_diff(a, b):
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def derive(df):
    df = df.copy()
    df["speed"] = np.hypot(df["u10"], df["v10"])
    df["dir_from"] = np.mod(np.degrees(np.arctan2(-df["u10"], -df["v10"])), 360.0)
    full = df.set_index("time_utc")["dir_from"]
    d = full.values
    worst = np.zeros(len(d))
    for k in (1, 2, 3):
        prev = full.reindex(full.index - pd.Timedelta(hours=k)).values
        worst = np.fmax(worst, np.where(np.isnan(prev), np.inf, circ_diff(d, prev)))
    df["max_dir_change_3h"] = worst
    df["steady"] = worst <= 30.0
    df["lcl_m"] = 125.0 * (df["t2m"] - df["d2m"])
    df["wind_ok"] = df["speed"].between(3.0, 12.0) & df["steady"]
    return df


def _covers(path, sites, margin=0.5):
    import xarray as xr

    with xr.open_dataset(path) as ds:
        lat, lon = (ds["latitude"].values, ds["longitude"].values)
    lons = sites["lon"].to_numpy() % 360 if lon.max() > 180 else sites["lon"].to_numpy()
    return (
        sites["lat"].min() >= lat.min() + margin
        and sites["lat"].max() <= lat.max() - margin
        and (lons.min() >= lon.min() + margin)
        and (lons.max() <= lon.max() - margin)
    )


def monthly_wind_2023(sites, out_dir):
    import cdsapi, xarray as xr
    import glob as _glob

    path = next(
        (f for f in sorted(_glob.glob(os.path.join(out_dir, "era5_monthly_wind_2023*.nc"))) if _covers(f, sites)), None
    )
    if path is None:
        area = [
            float(np.ceil(sites["lat"].max() + 1)),
            float(np.floor(sites["lon"].min() - 1)),
            float(np.floor(sites["lat"].min() - 1)),
            float(np.ceil(sites["lon"].max() + 1)),
        ]
        path = os.path.join(out_dir, "era5_monthly_wind_2023_%g_%g_%g_%g.nc" % tuple(area))
        req = {
            "product_type": ["monthly_averaged_reanalysis"],
            "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind", "10m_wind_speed"],
            "year": [PASS1_YEAR],
            "month": ["%02d" % m for m in range(1, 13)],
            "time": ["00:00"],
            "area": area,
            "data_format": "netcdf",
            "download_format": "unarchived",
        }
        print(f"monthly-mean winds for 2023 over {area} (one request)...", flush=True)
        c = cdsapi.Client(quiet=True, progress=False)
        waits = 0
        while True:
            try:
                c.retrieve(MONTHLY, req, path + ".part")
                break
            except Exception as e:
                if is_queue_full(e) and waits < QUEUE_MAX_WAITS:
                    waits += 1
                    time.sleep(QUEUE_WAIT_S)
                    continue
                raise
        os.replace(path + ".part", path)
    ds = xr.open_dataset(path).load()
    if "expver" in ds.dims:
        ds = ds.max("expver")
    tdim = "valid_time" if "valid_time" in ds.dims else "time"
    names = list(ds.data_vars)
    sp_name = next((n for n in names if n not in ("u10", "v10") and ds[n].ndim >= 3))
    return (ds["u10"], ds["v10"], ds[sp_name], tdim)


def reference_cell(lon, lat, u, v, spd, tdim):
    if float(u["longitude"].max()) > 180:
        lon = lon % 360
    glat, glon = (u["latitude"].values, u["longitude"].values)
    if not (glat.min() - 0.25 <= lat <= glat.max() + 0.25 and glon.min() - 0.25 <= lon <= glon.max() + 0.25):
        raise ValueError(f"site ({lon}, {lat}) is outside the monthly-mean grid")
    pick = dict(latitude=lat, longitude=lon, method="nearest")
    t = pd.to_datetime(u[tdim].values)
    w = np.asarray(t.days_in_month, float)
    um = float(np.sum(u.sel(**pick).values * w) / w.sum())
    vm = float(np.sum(v.sel(**pick).values * w) / w.sum())
    sm = float(np.sum(spd.sel(**pick).values * w) / w.sum())
    mean_from = float(np.mod(np.degrees(np.arctan2(-um, -vm)), 360.0))
    rlon, rlat, _ = GEOD.fwd(lon, lat, mean_from, UPWIND_KM * 1000.0)
    return dict(
        mean_wind_from_2023=round(mean_from, 1),
        wind_constancy_2023=round(np.hypot(um, vm) / sm, 3),
        ref_lon=snap(rlon),
        ref_lat=snap(rlat),
        ref_method="monthly_means_2023",
    )


def do_site(row, out_dir, ref):
    path = os.path.join(out_dir, f"{row.site_id}.parquet")
    if os.path.exists(path):
        return (row.site_id, "exists", None)
    t0 = time.time()
    df = derive(retrieve(VARS, ref["ref_lon"], ref["ref_lat"], f"{row.start}/{row.end}"))
    df.insert(0, "site_id", row.site_id)
    df.to_parquet(path, index=False)
    info = dict(
        site_id=row.site_id,
        site_lon=row.lon,
        site_lat=row.lat,
        **ref,
        hours=len(df),
        share_wind_ok=round(float(df["wind_ok"].mean()), 3),
        sst_missing=round(float(df["sst"].isna().mean()), 3),
        seconds=round(time.time() - t0),
    )
    return (row.site_id, "done", info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sites")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    sites = pd.read_csv(a.sites)
    if a.only:
        sites = sites[sites["site_id"].isin(a.only.split(","))]
    ref_path = os.path.join(a.out_dir, "reference_cells.csv")
    refs = pd.read_csv(ref_path) if os.path.exists(ref_path) else pd.DataFrame()
    todo = sites[[not os.path.exists(os.path.join(a.out_dir, f"{sid}.parquet")) for sid in sites["site_id"]]]
    known = refs.set_index("site_id") if len(refs) else pd.DataFrame()
    need = todo[[sid not in known.index for sid in todo["site_id"]]]
    ref_of = {}
    if len(need):
        u, v, spd, tdim = monthly_wind_2023(need, a.out_dir)
        for r in need.itertuples():
            ref_of[r.site_id] = reference_cell(r.lon, r.lat, u, v, spd, tdim)
    for r in todo.itertuples():
        if r.site_id in known.index:
            k = known.loc[r.site_id]
            ref_of[r.site_id] = dict(
                mean_wind_from_2023=k["mean_wind_from_2023"],
                wind_constancy_2023=k["wind_constancy_2023"],
                ref_lon=k["ref_lon"],
                ref_lat=k["ref_lat"],
                ref_method=k.get("ref_method", "hourly_2023"),
            )
    print(
        f"{len(sites)} sites, {len(sites) - len(todo)} already done, {len(todo)} to fetch, {a.workers} at a time",
        flush=True,
    )
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(do_site, r, a.out_dir, ref_of[r.site_id]): r.site_id for r in todo.itertuples()}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                sid, status, info = f.result()
            except Exception as e:
                print(
                    f"[{k}/{len(todo)}] {futs[f]}: FAILED {str(e)[:200]}  (re-run the cell later to retry)", flush=True
                )
                continue
            if info:
                refs = pd.concat(
                    [refs[refs["site_id"] != sid] if len(refs) else refs, pd.DataFrame([info])], ignore_index=True
                )
                refs.to_csv(ref_path, index=False)
                print(
                    f"[{k}/{len(todo)}] {sid}: ref cell {info['ref_lon']},{info['ref_lat']}  mean wind from {info['mean_wind_from_2023']} deg, usable hours {info['share_wind_ok']:.0%}, {info['seconds']} s",
                    flush=True,
                )
            else:
                print(f"[{k}/{len(todo)}] {sid}: {status}", flush=True)


if __name__ == "__main__":
    main()
