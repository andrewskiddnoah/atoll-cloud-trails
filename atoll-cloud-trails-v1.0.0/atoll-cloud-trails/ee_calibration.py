import numpy as np, pandas as pd
import ee
import goes_export as ge
import numpy_boxes as nb
import ee_boxes as eb
import cloudtrail_index as ci

S2 = "COPERNICUS/S2_HARMONIZED"
CSP = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CS_CLEAR = 0.6
HALF_CELLS = 14
FOLDER = "cloudtrail_calibration"


def calib_grid(prep):
    g = prep["grid"]
    i0 = g["nx"] // 2 - HALF_CELLS
    j0 = g["ny"] // 2 - HALF_CELLS
    n = 2 * HALF_CELLS + 1
    return dict(nx=n, ny=n, x0=g["x0"] + i0 * g["dx"], y0=g["y0"] - j0 * g["dx"], dx=g["dx"])


def month_times_all(satellite, year, month):
    start, end = ge._month_range(year, month)
    return ge.collection(satellite, start, end).aggregate_array("system:time_start").getInfo()


def find_matchups(preps, era5_by_site, years, per_site=8, total=200, max_minutes=10, seed=20261119):
    goes_times = {}
    rows = []
    for sid, p in preps.items():
        cg = calib_grid(p)
        region = eb._region(cg)
        col = ee.ImageCollection(S2).filterBounds(region).filterDate(f"{min(years)}-01-01", f"{max(years) + 1}-01-01")
        info = ee.Dictionary(
            {"i": col.aggregate_array("system:index"), "t": col.aggregate_array("system:time_start")}
        ).getInfo()
        if not info["i"]:
            continue
        s2 = pd.DataFrame({"idx": info["i"], "t": pd.to_datetime(info["t"], unit="ms", utc=True)})
        s2["date"] = s2["t"].dt.strftime("%Y-%m-%d")
        for date, grp in s2.groupby("date"):
            t = grp["t"].mean()
            sat = (
                "goes16"
                if p["satellite"] == "goes16"
                else "goes17" if t < pd.Timestamp(ge.WEST_SWITCH, tz="UTC") else "goes18"
            )
            key = (p["satellite"], t.year, t.month)
            if key not in goes_times:
                goes_times[key] = pd.to_datetime(month_times_all(p["satellite"], t.year, t.month), unit="ms", utc=True)
            gt = goes_times[key]
            if len(gt) == 0:
                continue
            k = np.argmin(np.abs((gt - t).total_seconds()))
            dt_min = abs((gt[k] - t).total_seconds()) / 60
            if dt_min > max_minutes:
                continue
            rows.append(
                dict(
                    site_id=sid,
                    date=date,
                    s2_indices=list(grp["idx"]),
                    s2_time_ms=int(t.value // 10**6),
                    goes_time_ms=int(gt[k].value // 10**6),
                    dt_min=round(dt_min, 2),
                    sat=sat,
                )
            )
    m = pd.DataFrame(rows)
    if m.empty:
        return m
    sst, vis = ([], [])
    for r in m.itertuples():
        p = preps[r.site_id]
        t = pd.to_datetime([r.goes_time_ms], unit="ms", utc=True)
        sst.append(float(ci.winds_at(era5_by_site[r.site_id], t)["sst"].iloc[0]))
        g = float(np.ravel(ci.glint_angle(t, np.array(p["lon0"]), np.array(p["lat0"]), ge.SAT_LON[r.sat]))[0])
        vis.append(int(g >= 28.0))
    m["sst"], m["vis_ok"] = (sst, vis)
    m = m[m["sst"].notna() & (m["vis_ok"] == 1)]
    rng = np.random.default_rng(seed)
    m = m.iloc[rng.permutation(len(m))]
    m = m.groupby("site_id", group_keys=False).head(per_site)
    return m.iloc[:total].reset_index(drop=True)


def contingency_columns(combos=nb.COMBOS):
    cols = ["site_id", "date", "s2_time_ms", "goes_time_ms", "vis_ok", "n_cells"]
    for d, o in combos:
        c = nb.dcode(d, o)
        cols += [f"H_{c}", f"F_{c}", f"M_{c}", f"C_{c}"]
    return cols


def matchup_feature(prep, row, combos=nb.COMBOS):
    cg = calib_grid(prep)
    region = eb._region(cg)
    ct = eb._crs_transform(cg)
    csc = ee.ImageCollection(CSP).filter(ee.Filter.inList("system:index", list(row.s2_indices)))
    s2proj = ee.Image(csc.first()).select("cs").projection()
    cs = csc.select("cs").mosaic().setDefaultProjection(s2proj)
    frac = cs.lt(CS_CLEAR).reduceResolution(ee.Reducer.mean(), False, 65535).reproject(crs="EPSG:4326", crsTransform=ct)
    cov = (
        cs.mask()
        .setDefaultProjection(s2proj)
        .reduceResolution(ee.Reducer.mean(), False, 65535)
        .reproject(crs="EPSG:4326", crsTransform=ct)
    )
    proj = eb.grid_proj(cg)
    _, _, land = eb.static_layers(prep, proj, land_only=True)
    truth_ok = cov.gt(0.95).And(land.Not()).And(frac.mask().gt(0))
    truth = frac.unmask(0).gt(0.5)
    t = pd.Timestamp(row.goes_time_ms, unit="ms", tz="UTC")
    a = (t - pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S")
    b = (t + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S")
    sat = prep["satellite"]
    img = eb._prep_image(ee.Image(ge.collection(sat, a, b).first()), proj)
    ms, me = ge._month_range(t.year, t.month)
    same_time = (
        ge.collection(sat, ms, me)
        .filter(ee.Filter.calendarRange(t.hour, t.hour, "hour"))
        .filter(ee.Filter.calendarRange(t.minute, t.minute, "minute"))
        .map(lambda i: eb._prep_image(i, proj))
        .select("alb")
        .reduce(ee.Reducer.percentile([10]).combine(ee.Reducer.count(), sharedInputs=True))
    )
    bg = same_time.select("alb_p10").updateMask(same_time.select("alb_count").gte(5)).reproject(proj)
    diff = img.select("alb").subtract(bg)
    visv = diff.mask().gt(0).And(ee.Image.constant(int(row.vis_ok)).gt(0))
    bt = img.select("bt")
    irv = bt.mask().gt(0)
    btu = bt.unmask(999)
    known = visv.Or(irv)
    dv = diff.unmask(-9)
    ok = truth_ok.And(known)
    out = [ok.rename("n_cells")]
    for d, o in combos:
        pred = visv.And(dv.gt(d)).Or(irv.And(btu.lt(row.sst - o)))
        c = nb.dcode(d, o)
        out += [
            pred.And(truth).And(ok).rename(f"H_{c}"),
            pred.And(truth.Not()).And(ok).rename(f"F_{c}"),
            pred.Not().And(truth).And(ok).rename(f"M_{c}"),
            pred.Not().And(truth.Not()).And(ok).rename(f"C_{c}"),
        ]
    sums = ee.Image.cat(out).reduceRegion(
        ee.Reducer.sum().unweighted(), region, crs="EPSG:4326", crsTransform=ct, maxPixels=1000000000.0
    )
    return ee.Feature(None, sums).set(
        {
            "site_id": prep["site_id"],
            "date": row.date,
            "s2_time_ms": row.s2_time_ms,
            "goes_time_ms": row.goes_time_ms,
            "vis_ok": int(row.vis_ok),
        }
    )


def preview(prep, row):
    return matchup_feature(prep, row).getInfo()["properties"]


def submit(preps, matchups, batch=25, folder=FOLDER, tag="calib"):
    jobs = []
    for b in range(0, len(matchups), batch):
        part = matchups.iloc[b : b + batch]
        fc = ee.FeatureCollection([matchup_feature(preps[r.site_id], r) for r in part.itertuples()])
        name = f"{tag}_{b // batch:02d}"
        task = ee.batch.Export.table.toDrive(
            collection=fc,
            description=name,
            folder=folder,
            fileNamePrefix=name,
            fileFormat="CSV",
            selectors=contingency_columns(),
        )
        task.start()
        jobs.append((task, dict(name=name, rows=len(part))))
        print(f"  {name}: {len(part)} matchups, task {task.id}", flush=True)
    return jobs


def save_matchups(m, path):
    m.to_json(path, orient="records")


def load_matchups(path):
    return pd.read_json(path, orient="records")
