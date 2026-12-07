import os, sys, glob, json
import numpy as np, pandas as pd, geopandas as gpd, shapely

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloudtrail_index as ci

SITE = dict(site_id="Bermuda", lon=-64.77, lat=32.32)
TARGET = {"morning (06-09 LST)": (6, 9, 0.24), "afternoon (13-16 LST)": (13, 16, 0.36)}
TOL = 0.05


def bermuda_outline(ne_dir):
    parts = []
    for f in ["ne_10m_land", "ne_10m_minor_islands"]:
        g = gpd.read_file(os.path.join(ne_dir, f + ".shp")).explode(index_parts=False)
        parts += [p for p in g.geometry if p.intersects(shapely.box(-65.0, 32.1, -64.5, 32.6))]
    if not parts:
        raise SystemExit("no Bermuda land found in Natural Earth files")
    out = shapely.union_all(parts)
    if not 30 < out.area * 111.2**2 * np.cos(np.radians(32.3)) < 100:
        raise SystemExit(f"Bermuda outline looks wrong: bounds {out.bounds}")
    return out


def classify_chip(tif, side, era5, outline, geom_cache):
    times, refl, bt, lon, lat = ci.decode_chip(tif, side)
    key = (len(lon), len(lat), round(lon[0], 4), round(lat[0], 4))
    if key not in geom_cache:
        frames, _ = ci.frames_from_polygon(outline, SITE["lon"], SITE["lat"])
        land = ci.land_mask_on_chip(lon, lat, SITE["lon"], SITE["lat"], [outline], own_hull_buffer_m=1000.0)
        geom_cache[key] = ci.PixelGeometry(lon, lat, SITE["lon"], SITE["lat"], frames, land)
    geom = geom_cache[key]
    w = ci.winds_at(era5, times)
    sza, _ = ci.sun_zenith_azimuth(times, np.array(SITE["lon"]), np.array(SITE["lat"]))
    cls, cfc, dmax, umax = ci.johnston_classify(refl, geom, w["dir_from"].values, np.ravel(sza))
    return pd.DataFrame(
        dict(
            time_utc=times,
            lst=ci.local_solar_hour(times, SITE["lon"]),
            sza=np.ravel(sza),
            wind_from=w["dir_from"].values,
            speed=w["speed"].values,
            cls=cls,
            cf_circle=cfc,
            down_max=dmax,
            up_max=umax,
        )
    )


def summarise(sc):
    c = sc[sc["cls"].isin(["CT", "NT", "OB"])]
    rows = []
    for name, (a, b, ref) in TARGET.items():
        s = c[(c["lst"] >= a) & (c["lst"] < b)]
        share = (s["cls"] == "CT").mean() if len(s) else np.nan
        rows.append(
            dict(
                window=name,
                scenes=len(s),
                CT=round(share, 3),
                OB=round((s["cls"] == "OB").mean(), 3) if len(s) else np.nan,
                johnston=ref,
                diff_points=round(100 * (share - ref), 1),
                within_5_points=bool(abs(share - ref) <= TOL),
            )
        )
    out = pd.DataFrame(rows)
    hourly = (
        c.assign(hour=np.floor(c["lst"]).astype(int))
        .groupby("hour")["cls"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .reindex(columns=["CT", "NT", "OB"], fill_value=0)
    )
    hourly["scenes"] = c.assign(hour=np.floor(c["lst"]).astype(int)).groupby("hour").size()
    return (out, hourly)


def figure(hourly, out, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, series = ("#0b0b0b", "#52514e", "#2a78d6")
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    x = hourly.index.values + 0.5
    ax.plot(x, 100 * hourly["CT"].values, color=series, lw=2, marker="o", ms=5, zorder=3)
    for _, r in out.iterrows():
        a, b, ref = TARGET[r["window"]]
        ax.fill_between([a, b], 100 * (ref - TOL), 100 * (ref + TOL), color=ink2, alpha=0.12, lw=0, zorder=1)
        ax.plot([a, b], [100 * ref, 100 * ref], color=ink2, lw=1, ls="--", zorder=2)
        ax.text(
            b + 0.1,
            100 * ref,
            f"Johnston {100 * ref:.0f}%\nours {100 * r['CT']:.0f}%\n(band = pass +/-5)",
            va="center",
            fontsize=8,
            color=ink2,
        )
    ax.set_xlim(5.5, 19)
    ax.set_xlabel("local solar time (h)", color=ink2, fontsize=9)
    ax.set_ylabel("cloud-trail scenes (%)", color=ink2, fontsize=9)
    ax.set_title(
        "Bermuda, May-Oct: share of scenes with a cloud trail (Johnston classifier)", fontsize=10, color=ink, loc="left"
    )
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#c9c8c3")
    ax.spines["bottom"].set_color("#c9c8c3")
    ax.tick_params(colors=ink2, labelsize=8)
    ax.grid(axis="y", color="#e6e5e1", lw=0.6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(chip_dir, era5_dir, ne_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    era5 = pd.read_parquet(os.path.join(era5_dir, "Bermuda.parquet"))
    outline = bermuda_outline(ne_dir)
    tifs = sorted(glob.glob(os.path.join(chip_dir, "Bermuda_*.tif")))
    if not tifs:
        raise SystemExit(f"no Bermuda chips in {chip_dir}")
    cache, scenes = ({}, [])
    for k, tif in enumerate(tifs, 1):
        side = tif[:-4] + ".json"
        sc = classify_chip(tif, side, era5, outline, cache)
        sc = sc[sc["time_utc"].dt.month.isin([5, 6, 7, 8, 9, 10])]
        scenes.append(sc)
        print(
            f"[{k}/{len(tifs)}] {os.path.basename(tif)}: {len(sc)} scenes, CT {np.mean(sc['cls'] == 'CT'):.0%}",
            flush=True,
        )
    sc = pd.concat(scenes, ignore_index=True)
    sc.to_csv(os.path.join(out_dir, "bermuda_scenes.csv"), index=False)
    out, hourly = summarise(sc)
    out.to_csv(os.path.join(out_dir, "bermuda_gate.csv"), index=False)
    hourly.round(3).to_csv(os.path.join(out_dir, "bermuda_by_hour.csv"))
    figure(hourly, out, os.path.join(out_dir, "bermuda_diurnal.png"))
    passed = bool(out["within_5_points"].all())
    with open(os.path.join(out_dir, "bermuda_gate.json"), "w") as f:
        json.dump(
            dict(
                passed=passed,
                windows=out.to_dict("records"),
                n_scenes=len(sc),
                n_classified=int(sc["cls"].isin(["CT", "NT", "OB"]).sum()),
            ),
            f,
            indent=1,
        )
    print(out.to_string(index=False))
    print("\nBermuda gate:", "PASS" if passed else "FAIL")


if __name__ == "__main__":
    main(*sys.argv[1:5])
