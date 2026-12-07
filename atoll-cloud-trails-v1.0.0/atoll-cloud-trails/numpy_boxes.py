import numpy as np, pandas as pd
import cloudtrail_boxes as cb
import cloudtrail_index as ci
import site_prep as sp

DELTAS = (0.04, 0.06, 0.08, 0.1, 0.12, 0.15)
IR_OFFSETS = (2, 4, 6)
COMBOS = [(d, o) for d in DELTAS for o in IR_OFFSETS]
REGIONS = ["U", "N", "M", "F", "L", "R", "C"]


def dcode(d, o):
    return "c%02di%d" % (int(round(d * 100)), int(o))


def columns(combos=COMBOS):
    cols = ["site_id", "key", "time_ms", "band"]
    for r in REGIONS:
        cols += [f"n_{r}", f"k_{r}"] + [f"{dcode(d, o)}_{r}" for d, o in combos]
    return cols


def chip_counts(tif, sidecar, prep, scenes, combos=COMBOS):
    times, refl, bt, lon, lat = ci.decode_chip(tif, sidecar)
    alb = ci.to_albedo(refl, times, lon, lat, sza_max=80.0)
    bg = ci.clear_sky_background(alb, times)
    land = sp.land_mask_from_prep(prep, lon, lat)
    frames = {int(d): f for d, f in prep["frames"].items()}
    geom = ci.PixelGeometry(lon, lat, prep["lon0"], prep["lat0"], frames, land)
    circle = (geom.r <= sp.ci_radius()) & ~land
    keys = pd.DatetimeIndex(times).strftime("%Y%m%d%H%M")
    want = scenes[scenes["send"]].set_index("key")
    rows = []
    for i, k in enumerate(keys):
        if k not in want.index:
            continue
        s = want.loc[k]
        lab = geom.labels[int(s["dir10"])]
        diff = alb[i] - bg[i]
        visv = np.isfinite(diff) & bool(s["vis_ok"])
        irv = np.isfinite(bt[i])
        btv = np.nan_to_num(bt[i], nan=999.0)
        irc = {o: irv & (btv < s["sst"] - o) for o in IR_OFFSETS}
        known = visv | irv
        dv = np.nan_to_num(diff, nan=-9.0)
        clouds = [visv & (dv > d) | irc[o] for d, o in combos]
        row = dict(site_id=prep["site_id"], key=k, time_ms=int(s["time_ms"]), band=s["band"])
        for r in REGIONS:
            m = circle if r == "C" else (lab == cb.BOX_CODES[r]) & ~land
            row[f"n_{r}"] = int(m.sum())
            row[f"k_{r}"] = int((known & m).sum())
            for (d, o), c in zip(combos, clouds):
                row[f"{dcode(d, o)}_{r}"] = int((c & m).sum())
        rows.append(row)
    return pd.DataFrame(rows, columns=columns(combos))
