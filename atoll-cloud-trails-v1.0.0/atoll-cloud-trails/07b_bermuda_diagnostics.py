import os, sys, glob, json, importlib.util
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloudtrail_index as ci

spec = importlib.util.spec_from_file_location("rep", os.path.join(HERE, "07_bermuda_reproduction.py"))
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)
SITE = rep.SITE
JOHNSTON = {
    "morning (06-09 LST)": dict(CT=0.24, NT=0.38, OB=0.4),
    "afternoon (13-16 LST)": dict(CT=0.36, NT=0.28, OB=0.34),
}
VARIANTS = {
    "gate (as run)": dict(albedo=0.15, sun=False, turn=0),
    "wind reversed": dict(albedo=0.15, sun=False, turn=180),
    "wind turned 90": dict(albedo=0.15, sun=False, turn=90),
    "threshold 0.12": dict(albedo=0.12, sun=False, turn=0),
    "threshold 0.10": dict(albedo=0.1, sun=False, turn=0),
    "sun-corrected, 0.15": dict(albedo=0.15, sun=True, turn=0),
}


def shares(cls, lst):
    rows = {}
    c = np.isin(cls, ["CT", "NT", "OB"])
    for name, (a, b, _) in rep.TARGET.items():
        m = c & (lst >= a) & (lst < b)
        n = int(m.sum())
        rows[name] = {k: round(float(np.mean(cls[m] == k)), 3) if n else np.nan for k in ["CT", "NT", "OB"]}
        rows[name]["scenes"] = n
    return rows


def main(chip_dir, era5_dir, ne_dir, res_dir):
    era5 = pd.read_parquet(os.path.join(era5_dir, "Bermuda.parquet"))
    outline = rep.bermuda_outline(ne_dir)
    tifs = sorted(glob.glob(os.path.join(chip_dir, "Bermuda_*.tif")))
    cache = {}
    acc = {v: [] for v in VARIANTS}
    lst_all = []
    for k, tif in enumerate(tifs, 1):
        times, refl, bt, lon, lat = ci.decode_chip(tif, tif[:-4] + ".json")
        keep = np.asarray(pd.DatetimeIndex(times).month.isin([5, 6, 7, 8, 9, 10]))
        times, refl = (times[keep], refl[keep])
        key = (len(lon), len(lat), round(lon[0], 4), round(lat[0], 4))
        if key not in cache:
            frames, _ = ci.frames_from_polygon(outline, SITE["lon"], SITE["lat"])
            land = ci.land_mask_on_chip(lon, lat, SITE["lon"], SITE["lat"], [outline], own_hull_buffer_m=1000.0)
            cache[key] = ci.PixelGeometry(lon, lat, SITE["lon"], SITE["lat"], frames, land)
        geom = cache[key]
        w = ci.winds_at(era5, times)["dir_from"].values
        sza, _ = ci.sun_zenith_azimuth(times, np.array(SITE["lon"]), np.array(SITE["lat"]))
        sza = np.ravel(sza)
        alb = None
        for name, v in VARIANTS.items():
            r = refl
            if v["sun"]:
                alb = ci.to_albedo(refl, times, lon, lat) if alb is None else alb
                r = alb
            p = dict(ci.JOHNSTON, albedo=v["albedo"])
            cls, *_ = ci.johnston_classify(r, geom, np.mod(w + v["turn"], 360), sza, params=p)
            acc[name].append(cls)
        lst_all.append(ci.local_solar_hour(times, SITE["lon"]))
        print(f"[{k}/{len(tifs)}] {os.path.basename(tif)}", flush=True)
    lst = np.concatenate(lst_all)
    rows = []
    for name in VARIANTS:
        s = shares(np.concatenate(acc[name]), lst)
        for win, d in s.items():
            rows.append(dict(variant=name, window=win, **d))
    for win, d in JOHNSTON.items():
        rows.append(dict(variant="Johnston 2018 (approx.)", window=win, **d, scenes=np.nan))
    tab = pd.DataFrame(rows)
    sc = pd.read_csv(os.path.join(res_dir, "bermuda_scenes.csv"), parse_dates=["time_utc"])
    sc = sc[sc["cls"].isin(["CT", "NT", "OB"])]
    yr = []
    for name, (a, b, _) in rep.TARGET.items():
        m = sc[(sc["lst"] >= a) & (sc["lst"] < b)]
        g = m.groupby(m["time_utc"].dt.year)["cls"].apply(lambda x: round(float((x == "CT").mean()), 3))
        yr.append(g.rename(name))
    years = pd.concat(yr, axis=1)
    tab.to_csv(os.path.join(res_dir, "bermuda_diagnostics.csv"), index=False)
    years.to_csv(os.path.join(res_dir, "bermuda_ct_by_year.csv"))
    out = dict(variants=tab.to_dict("records"), ct_by_year=years.reset_index().to_dict("records"))
    with open(os.path.join(res_dir, "bermuda_diagnostics.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    pd.set_option("display.width", 140)
    print(tab.to_string(index=False))
    print("\nCT share by year:\n" + years.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:5])
