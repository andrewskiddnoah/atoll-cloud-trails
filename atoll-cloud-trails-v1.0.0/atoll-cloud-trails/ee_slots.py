import math
import numpy as np
import pandas as pd
import ee
import goes_export as ge
import numpy_boxes as nb
import cloudtrail_boxes as cb
import ee_boxes as eb

FOLDER = "cloudtrail_slots"
TI_WINDOWS = ((6.0, 8.0), (13.0, 16.0))
COLUMNS = ["site_id", "year", "month", "slot", "n_scenes", "json"]


def ti_grid(prep, margin_px=2):
    g = prep["grid"]
    dx, lon0, lat0 = (g["dx"], prep["lon0"], prep["lat0"])
    dlon = dlat = 0.0
    for boxes in prep["boxes"].values():
        for b in ("U", "N", "M"):
            xy = np.asarray(boxes[b])
            dlon = max(dlon, float(np.abs(xy[:, 0] - lon0).max()))
            dlat = max(dlat, float(np.abs(xy[:, 1] - lat0).max()))
    c = np.asarray(prep["circle"]["coordinates"][0])
    dlon = max(dlon, float(np.abs(c[:, 0] - lon0).max()))
    dlat = max(dlat, float(np.abs(c[:, 1] - lat0).max()))
    hx = min(int(math.ceil(dlon / dx)) + margin_px, g["nx"] // 2)
    hy = min(int(math.ceil(dlat / dx)) + margin_px, g["ny"] // 2)
    return dict(
        nx=2 * hx + 1,
        ny=2 * hy + 1,
        dx=dx,
        x0=g["x0"] + (g["nx"] // 2 - hx) * dx,
        y0=g["y0"] - (g["ny"] // 2 - hy) * dx,
    )


def time_filter(lon0, slots="ti", minutes=(0,)):
    hours = [ee.Filter.calendarRange(h0, h1, "hour") for h0, h1 in ge.utc_hour_ranges(lon0, slots)]
    mins = [ee.Filter.calendarRange(m, m, "minute") for m in minutes]
    hf = hours[0] if len(hours) == 1 else ee.Filter.Or(*hours)
    mf = mins[0] if len(mins) == 1 else ee.Filter.Or(*mins)
    return ee.Filter.And(hf, mf)


def _scene_maker(bg, info, labels, circle, notland, combos):

    def per_scene(img):
        key = ee.String(img.get("key"))
        inf = ee.List(info.get(key))
        band = ee.String(inf.get(0))
        sst = ee.Number(inf.get(1))
        visok = ee.Number(inf.get(2))
        diff = img.select("alb").subtract(bg)
        visv = diff.mask().gt(0).And(ee.Image.constant(visok).gt(0))
        bt = img.select("bt")
        irv = bt.mask().gt(0)
        btu = bt.unmask(999)
        dv = diff.unmask(-9)
        known = visv.Or(irv)
        clouds = [visv.And(dv.gt(d)).Or(irv.And(btu.lt(sst.subtract(o)))) for d, o in combos]
        lab = labels.select([band])
        out, names = ([], [])
        for r in nb.REGIONS:
            m = (circle.eq(1) if r == "C" else lab.eq(cb.BOX_CODES[r])).And(notland)
            out += [m, known.And(m)] + [c.And(m) for c in clouds]
            names += [f"n_{r}", f"k_{r}"] + [f"{nb.dcode(d, o)}_{r}" for d, o in combos]
        stacked = ee.Image.cat(out).rename(names)
        return stacked.rename(ee.List(names).map(lambda n: key.cat("_").cat(ee.String(n))))

    return per_scene


def site_month_features(prep, scenes, year, month, combos, slots="ti", minutes=(0,)):
    grid = ti_grid(prep)
    region, ct, proj = (eb._region(grid), eb._crs_transform(grid), eb.grid_proj(grid))
    start, end = ge._month_range(year, month)
    pc = (
        ge.collection(prep["satellite"], start, end)
        .filter(time_filter(prep["lon0"], slots, minutes))
        .map(lambda i: eb._prep_image(i, proj))
    )
    labels, circle, land = eb.static_layers(prep, proj)
    notland = land.Not()
    info = ee.Dictionary({r.key: [r.band, float(r.sst), int(r.vis_ok)] for r in scenes.itertuples()})
    feats = []
    sc = scenes.assign(slot=scenes["key"].str[8:12])
    for slot, grp in sc.groupby("slot"):
        sub = pc.filter(ee.Filter.eq("slot", slot))
        r = sub.select("alb").reduce(ee.Reducer.percentile([10]).combine(ee.Reducer.count(), sharedInputs=True))
        bg = r.select("alb_p10").updateMask(r.select("alb_count").gte(5)).reproject(proj)
        per_scene = _scene_maker(bg, info, labels, circle, notland, combos)
        stack = sub.filter(ee.Filter.inList("key", list(grp["key"]))).map(per_scene).toBands()
        sums = stack.reduceRegion(
            ee.Reducer.sum().unweighted(), region, crs="EPSG:4326", crsTransform=ct, maxPixels=1000000000.0
        )
        feats.append(
            ee.Feature(
                None,
                {
                    "site_id": prep["site_id"],
                    "year": year,
                    "month": month,
                    "slot": slot,
                    "n_scenes": len(grp),
                    "json": ee.String.encodeJSON(sums),
                },
            )
        )
    return feats


def month_scenes(scenes, year, month, minutes=(0,), windows=TI_WINDOWS):
    t = pd.to_datetime(scenes["time_ms"], unit="ms", utc=True)
    mins = scenes["key"].str[10:12].astype(int)
    lst = scenes["lst"].to_numpy()
    in_win = np.zeros(len(scenes), bool)
    for a, b in windows:
        in_win |= (lst >= a) & (lst < b)
    return scenes[
        scenes["send"].astype(bool).values
        & (t.dt.year == year).values
        & (t.dt.month == month).values
        & mins.isin(minutes).values
        & in_win
    ]


def preview_slot(prep, scenes, year, month, combos, slot, slots="ti", minutes=(0,)):
    sc = month_scenes(scenes, year, month, minutes)
    sc = sc[sc["key"].str[8:12] == slot]
    f = site_month_features(prep, sc, year, month, combos, slots, minutes)[0]
    return f.getInfo()["properties"]


def expected_tasks(preps, scenes_by_site, months, batch=10, minutes=(0,), tag="s2"):
    ids = [s for s in preps if s in scenes_by_site]
    out = []
    for y, m in months:
        for b in range(0, len(ids), batch):
            if any((len(month_scenes(scenes_by_site[s], y, m, minutes)) for s in ids[b : b + batch])):
                out.append(f"{tag}_{y}{m:02d}_b{b // batch:02d}")
    return out


def submit(preps, scenes_by_site, months, combos, batch=10, slots="ti", minutes=(0,), folder=FOLDER, tag="s2", skip=()):
    jobs = []
    skip = set(skip)
    ids = [s for s in preps if s in scenes_by_site]
    for y, m in months:
        for b in range(0, len(ids), batch):
            if f"{tag}_{y}{m:02d}_b{b // batch:02d}" in skip:
                continue
            feats = []
            for sid in ids[b : b + batch]:
                sc = month_scenes(scenes_by_site[sid], y, m, minutes)
                if len(sc):
                    feats += site_month_features(preps[sid], sc, y, m, combos, slots, minutes)
            if not feats:
                continue
            name = f"{tag}_{y}{m:02d}_b{b // batch:02d}"
            task = ee.batch.Export.table.toDrive(
                collection=ee.FeatureCollection(feats),
                description=name,
                folder=folder,
                fileNamePrefix=name,
                fileFormat="CSV",
                selectors=COLUMNS,
            )
            task.start()
            jobs.append((task, dict(name=name, year=y, month=m, sites=ids[b : b + batch])))
            print(f"  {name}: {len(feats)} slot rows, task {task.id}", flush=True)
    return jobs


def operations(prefixes):
    out = []
    for o in ee.data.listOperations():
        md = o.get("metadata", {})
        d = md.get("description", "")
        if any((d.startswith(p) for p in prefixes)):
            out.append(
                dict(
                    name=o.get("name"),
                    description=d,
                    state=md.get("state"),
                    eecu_s=float(md.get("batchEecuUsageSeconds", 0) or 0),
                    start=md.get("startTime"),
                    end=md.get("endTime"),
                )
            )
    return pd.DataFrame(out, columns=["name", "description", "state", "eecu_s", "start", "end"])


def usage_report(prefixes):
    ops = operations(prefixes)
    if ops.empty:
        print("no tasks with", prefixes)
        return ops
    ops["prefix"] = [next((p for p in prefixes if d.startswith(p))) for d in ops["description"]]
    t0, t1 = (pd.to_datetime(ops["start"], utc=True), pd.to_datetime(ops["end"], utc=True))
    ops["minutes"] = (t1 - t0).dt.total_seconds() / 60
    g = ops.groupby("prefix").agg(
        tasks=("state", "size"),
        done=("state", lambda s: int((s == "SUCCEEDED").sum())),
        eecu_hours=("eecu_s", lambda s: round(s.sum() / 3600, 2)),
        median_minutes=("minutes", "median"),
    )
    print(g.to_string())
    return ops


def cancel_prefix(prefixes):
    ops = operations(prefixes)
    live = ops[ops["state"].isin(["PENDING", "RUNNING", "READY"])]
    for n in live["name"]:
        ee.data.cancelOperation(n)
    print(f"cancelled {len(live)} tasks; {len(ops) - len(live)} already finished")
