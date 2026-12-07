import math
import ee
import goes_export as ge
import numpy_boxes as nb
import cloudtrail_boxes as cb

COS80 = math.cos(math.radians(80.0))
FOLDER = "cloudtrail_tables"


def _region(grid):
    return ee.Geometry.Rectangle(
        [grid["x0"], grid["y0"] - grid["ny"] * grid["dx"], grid["x0"] + grid["nx"] * grid["dx"], grid["y0"]],
        "EPSG:4326",
        False,
    )


def _crs_transform(grid):
    return [grid["dx"], 0, grid["x0"], 0, -grid["dx"], grid["y0"]]


def grid_proj(grid):
    return ee.Projection("EPSG:4326", _crs_transform(grid))


def _poly(geojson):
    if geojson["type"] == "Polygon":
        return ee.Geometry.Polygon(geojson["coordinates"], None, False)
    return ee.Geometry.MultiPolygon(geojson["coordinates"], None, False)


def static_layers(prep, proj, land_only=False):
    land_feats = [ee.Feature(_poly(prep["own_excl"]))] + [
        ee.Feature(_poly(g)) for g in prep["other"] if g["type"] in ("Polygon", "MultiPolygon")
    ]
    land = ee.Image(0).byte().paint(ee.FeatureCollection(land_feats), 1).reproject(proj)
    if land_only:
        return (None, None, land)
    bands = []
    for d in range(0, 360, 10):
        feats = [
            ee.Feature(ee.Geometry.Polygon([ring], None, False), {"code": cb.BOX_CODES[b]})
            for b, ring in prep["boxes"][str(d)].items()
        ]
        bands.append(ee.Image(0).byte().paint(ee.FeatureCollection(feats), "code").rename("d%03d" % d))
    labels = ee.Image.cat(bands).reproject(proj)
    circle = ee.Image(0).byte().paint(ee.FeatureCollection([ee.Feature(_poly(prep["circle"]))]), 1).reproject(proj)
    return (labels, circle, land)


def cos_sun_zenith(date, proj):
    doy = date.getRelative("day", "year").add(1)
    hr = date.getFraction("day").multiply(24)
    g = doy.subtract(1).add(hr.subtract(12).divide(24)).multiply(2 * math.pi / 365.0)
    eqt = (
        ee.Number(7.5e-05)
        .add(g.cos().multiply(0.001868))
        .subtract(g.sin().multiply(0.032077))
        .subtract(g.multiply(2).cos().multiply(0.014615))
        .subtract(g.multiply(2).sin().multiply(0.040849))
        .multiply(229.18)
    )
    decl = (
        ee.Number(0.006918)
        .subtract(g.cos().multiply(0.399912))
        .add(g.sin().multiply(0.070257))
        .subtract(g.multiply(2).cos().multiply(0.006758))
        .add(g.multiply(2).sin().multiply(0.000907))
        .subtract(g.multiply(3).cos().multiply(0.002697))
        .add(g.multiply(3).sin().multiply(0.00148))
    )
    ll = ee.Image.pixelLonLat().reproject(proj)
    tst = ll.select("longitude").multiply(4).add(hr.multiply(60).add(eqt))
    ha = tst.divide(4).subtract(180).multiply(math.pi / 180)
    phi = ll.select("latitude").multiply(math.pi / 180)
    return phi.sin().multiply(decl.sin()).add(phi.cos().multiply(decl.cos()).multiply(ha.cos())).rename("cosz")


def _prep_image(img, proj):

    def scaled(b):
        return (
            img.select(f"CMI_{b}")
            .multiply(ee.Number(img.get(f"CMI_{b}_scale")))
            .add(ee.Number(img.get(f"CMI_{b}_offset")))
        )

    refl = scaled("C02").updateMask(img.select("DQF_C02").lte(1)).reproject(proj)
    bt = scaled("C13").updateMask(img.select("DQF_C13").lte(1)).reproject(proj)
    date = img.date()
    cosz = cos_sun_zenith(date, proj)
    alb = refl.divide(cosz).updateMask(cosz.gt(COS80))
    return (
        alb.rename("alb")
        .addBands(bt.rename("bt"))
        .set(
            {
                "key": date.format("YYYYMMddHHmm"),
                "slot": date.format("HHmm"),
                "system:time_start": img.get("system:time_start"),
            }
        )
    )


def site_month_fc(prep, scenes, year, month, slots="ti", combos=nb.COMBOS):
    grid = prep["grid"]
    region = _region(grid)
    proj = grid_proj(grid)
    start, end = ge._month_range(year, month)
    pc = (
        ge.collection(prep["satellite"], start, end)
        .filter(ge.time_filter(prep["lon0"], slots))
        .map(lambda i: _prep_image(i, proj))
    )
    slot_list = pc.aggregate_array("slot").distinct()

    def bg_for(s):
        r = (
            pc.filter(ee.Filter.eq("slot", s))
            .select("alb")
            .reduce(ee.Reducer.percentile([10]).combine(ee.Reducer.count(), sharedInputs=True))
        )
        return r.select("alb_p10").updateMask(r.select("alb_count").gte(5)).reproject(proj)

    bgd = ee.Dictionary.fromLists(slot_list, slot_list.map(bg_for))
    labels, circle, land = static_layers(prep, proj)
    notland = land.Not()
    info = ee.Dictionary({r.key: [r.band, float(r.sst), int(r.vis_ok)] for r in scenes.itertuples()})
    keys = ee.List(list(scenes["key"]))
    ct = _crs_transform(grid)

    def reduce_one(img):
        inf = ee.List(info.get(img.get("key")))
        band = ee.String(inf.get(0))
        sst = ee.Number(inf.get(1))
        visok = ee.Number(inf.get(2))
        bg = ee.Image(bgd.get(img.get("slot")))
        diff = img.select("alb").subtract(bg)
        visv = diff.mask().gt(0).And(ee.Image.constant(visok).gt(0))
        bt = img.select("bt")
        irv = bt.mask().gt(0)
        btu = bt.unmask(999)
        irc = {o: irv.And(btu.lt(sst.subtract(o))) for o in nb.IR_OFFSETS}
        known = visv.Or(irv)
        dv = diff.unmask(-9)
        clouds = [visv.And(dv.gt(d)).Or(irc[o]) for d, o in combos]
        lab = labels.select([band])
        out = []
        for r in nb.REGIONS:
            m = (circle.eq(1) if r == "C" else lab.eq(cb.BOX_CODES[r])).And(notland)
            out += [m.rename(f"n_{r}"), known.And(m).rename(f"k_{r}")]
            out += [c.And(m).rename(f"{nb.dcode(d, o)}_{r}") for (d, o), c in zip(combos, clouds)]
        sums = ee.Image.cat(out).reduceRegion(
            ee.Reducer.sum().unweighted(), region, crs="EPSG:4326", crsTransform=ct, maxPixels=1000000000.0
        )
        return ee.Feature(None, sums).set(
            {"site_id": prep["site_id"], "key": img.get("key"), "time_ms": img.get("system:time_start"), "band": band}
        )

    return pc.filter(ee.Filter.inList("key", keys)).map(reduce_one)


def diagnose(prep, scenes, year, month, slots="all"):
    grid = prep["grid"]
    region, ct, proj = (_region(grid), _crs_transform(grid), grid_proj(grid))
    kw = dict(geometry=region, crs="EPSG:4326", crsTransform=ct, maxPixels=1000000000.0)
    start, end = ge._month_range(year, month)
    coll = ge.collection(prep["satellite"], start, end).filter(ge.time_filter(prep["lon0"], slots))
    raw = ee.Image(coll.first())
    pt = ee.Geometry.Point([prep["lon0"], prep["lat0"] - 0.3])

    def run(name, fn):
        try:
            print("OK  ", name, str(fn())[:160], flush=True)
            return True
        except Exception as e:
            print("FAIL", name, "->", str(e)[:300], flush=True)
            return False

    run("1 images in month", lambda: coll.size().getInfo())
    run(
        "2 raw red reflectance near site",
        lambda: raw.select("CMI_C02").reduceRegion(ee.Reducer.first(), pt, 2000).getInfo(),
    )
    run(
        "3 sun zenith layer on grid",
        lambda: cos_sun_zenith(raw.date(), proj).reduceRegion(ee.Reducer.mean(), **kw).getInfo(),
    )
    p = _prep_image(raw, proj)
    run("4 albedo and BT on grid", lambda: p.reduceRegion(ee.Reducer.mean(), **kw).getInfo())
    labels, circle, land = static_layers(prep, proj)
    run(
        "5 box labels, circle, land",
        lambda: ee.Image.cat([labels.select("d090").gt(0), circle, land])
        .reduceRegion(ee.Reducer.sum(), **kw)
        .getInfo(),
    )
    pc = coll.map(lambda i: _prep_image(i, proj))
    slot = ee.String(ee.Image(pc.first()).get("slot"))
    bg = pc.filter(ee.Filter.eq("slot", slot)).select("alb").reduce(ee.Reducer.percentile([10])).reproject(proj)
    run("6 background composite", lambda: bg.reduceRegion(ee.Reducer.mean(), **kw).getInfo())
    run(
        "7 one full scene",
        lambda: site_month_fc(prep, scenes.head(1), year, month, slots).first().getInfo()["properties"]["n_N"],
    )


def month_times(satellite, year, month):
    start, end = ge._month_range(year, month)
    minutes = ee.Filter.Or(ee.Filter.calendarRange(0, 0, "minute"), ee.Filter.calendarRange(30, 30, "minute"))
    return ge.collection(satellite, start, end).filter(minutes).aggregate_array("system:time_start").getInfo()


def preview(prep, scenes, year, month, n=3, slots="all"):
    fc = site_month_fc(prep, scenes.head(n), year, month, slots)
    return fc.getInfo()["features"]


def submit(preps, scenes_by_site, months, batch=25, slots="ti", folder=FOLDER, tag="ct", combos=nb.COMBOS):
    import pandas as pd

    jobs = []
    ids = [s for s in preps if s in scenes_by_site]
    for y, m in months:
        for b in range(0, len(ids), batch):
            fcs = []
            for sid in ids[b : b + batch]:
                sc = scenes_by_site[sid]
                t = pd.to_datetime(sc["time_ms"], unit="ms", utc=True)
                sc = sc[sc["send"] & (t.dt.year == y).values & (t.dt.month == m).values]
                if len(sc):
                    fcs.append(site_month_fc(preps[sid], sc, y, m, slots, combos))
            if not fcs:
                continue
            name = f"{tag}_{y}{m:02d}_b{b // batch:02d}"
            task = ee.batch.Export.table.toDrive(
                collection=ee.FeatureCollection(fcs).flatten(),
                description=name,
                folder=folder,
                fileNamePrefix=name,
                fileFormat="CSV",
                selectors=nb.columns(combos),
            )
            task.start()
            jobs.append((task, dict(year=y, month=m, sites=ids[b : b + batch], name=name)))
            print(f"  {name}: {len(fcs)} sites, task {task.id}", flush=True)
    return jobs


def status_by_prefix(prefixes):
    counts = {}
    try:
        ops = ee.data.listOperations()
        items = [(o.get("metadata", {}).get("description", ""), o.get("metadata", {}).get("state", "")) for o in ops]
    except Exception:
        items = [(t.get("description", ""), t.get("state", "")) for t in ee.data.getTaskList()]
    for desc, state in items:
        if any((desc.startswith(p) for p in prefixes)):
            counts[state] = counts.get(state, 0) + 1
    return counts


def wait_prefix(prefixes, every=300):
    import time

    while True:
        c = status_by_prefix(prefixes)
        print(time.strftime("%H:%M:%S"), c, flush=True)
        if not any((k in c for k in ("PENDING", "RUNNING", "READY", "CANCELLING"))):
            return c
        time.sleep(every)
