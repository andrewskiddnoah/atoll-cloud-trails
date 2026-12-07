import json, math, os, time

try:
    import ee
except ImportError:
    ee = None
COLL = {"goes16": "NOAA/GOES/16/MCMIPF", "goes17": "NOAA/GOES/17/MCMIPF", "goes18": "NOAA/GOES/18/MCMIPF"}
WEST_SWITCH = "2023-01-04"
SAT_LON = {"goes16": -75.2, "goes17": -137.2, "goes18": -137.0}
DX = 0.018
HALF_KM = 145.0
SLOTS = {"all": [(5.75, 18.25)], "ti": [(5.75, 8.25), (12.75, 16.25)]}


def chip_grid(lon0, lat0, half_km=HALF_KM, dx=DX):
    ny = 2 * round(half_km / 111.195 / dx) + 1
    nx = 2 * round(half_km / (111.195 * math.cos(math.radians(lat0))) / dx) + 1
    x0 = lon0 - nx / 2 * dx
    y0 = lat0 + ny / 2 * dx
    if x0 < -180 or x0 + nx * dx > 180:
        raise NotImplementedError("chip crosses the antimeridian; shift longitudes before exporting")
    return dict(nx=nx, ny=ny, x0=round(x0, 6), y0=round(y0, 6), dx=dx)


def _month_range(year, month):
    start = f"{year:04d}-{month:02d}-01"
    end = f"{year + (month == 12):04d}-{month % 12 + 1:02d}-01"
    return (start, end)


def collection(satellite, start, end):

    def tag(key):
        return lambda img: img.set("sat", key)

    if satellite == "goes16":
        return ee.ImageCollection(COLL["goes16"]).filterDate(start, end).map(tag("goes16"))
    parts = []
    if start < WEST_SWITCH:
        parts.append(ee.ImageCollection(COLL["goes17"]).filterDate(start, min(end, WEST_SWITCH)).map(tag("goes17")))
    if end > WEST_SWITCH:
        parts.append(ee.ImageCollection(COLL["goes18"]).filterDate(max(start, WEST_SWITCH), end).map(tag("goes18")))
    c = parts[0]
    for p in parts[1:]:
        c = c.merge(p)
    return c


def utc_hour_ranges(lon0, slots="all"):
    out = []
    for a, b in SLOTS[slots]:
        out.append((int(math.floor((a - lon0 / 15.0) % 24)), int(math.floor((b - lon0 / 15.0) % 24))))
    return out


def time_filter(lon0, slots="all"):
    hour_filters = []
    for a, b in SLOTS[slots]:
        h0 = int(math.floor((a - lon0 / 15.0) % 24))
        h1 = int(math.floor((b - lon0 / 15.0) % 24))
        hour_filters.append(ee.Filter.calendarRange(h0, h1, "hour"))
    minutes = ee.Filter.Or(ee.Filter.calendarRange(0, 0, "minute"), ee.Filter.calendarRange(30, 30, "minute"))
    hours = hour_filters[0] if len(hour_filters) == 1 else ee.Filter.Or(*hour_filters)
    return ee.Filter.And(minutes, hours)


def encode(img):

    def scaled(b):
        return (
            img.select(f"CMI_{b}")
            .multiply(ee.Number(img.get(f"CMI_{b}_scale")))
            .add(ee.Number(img.get(f"CMI_{b}_offset")))
        )

    refl = scaled("C02").updateMask(img.select("DQF_C02").lte(1))
    bt = scaled("C13").updateMask(img.select("DQF_C13").lte(1))
    r = refl.multiply(200).round().clamp(0, 254).rename("r")
    t = bt.subtract(200).multiply(2).round().clamp(0, 254).rename("bt")
    return r.addBands(t).unmask(255, False).toUint8().copyProperties(img, ["system:time_start", "sat"])


def build(site, year, month, slots="all"):
    g = chip_grid(site["lon"], site["lat"])
    start, end = _month_range(year, month)
    region = ee.Geometry.Rectangle(
        [g["x0"], g["y0"] - g["ny"] * DX, g["x0"] + g["nx"] * DX, g["y0"]], "EPSG:4326", False
    )
    coll = (
        collection(site["satellite"], start, end)
        .filterBounds(region)
        .filter(time_filter(site["lon"], slots))
        .sort("system:time_start")
    )
    info = ee.Dictionary({"t": coll.aggregate_array("system:time_start"), "s": coll.aggregate_array("sat")}).getInfo()
    if not info["t"]:
        return (None, None, None)
    img = coll.map(encode).toBands()
    side = dict(
        site_id=site["site_id"],
        year=year,
        month=month,
        slots=slots,
        time_start_ms=info["t"],
        satellite=info["s"],
        sat_lon={k: SAT_LON[k] for k in set(info["s"])},
        grid=g,
        encoding="refl=r/200, BT=200+bt/2, 255=nodata, bands interleaved r,bt per time",
    )
    return (img.clip(region), side, region)


def export_one(site, year, month, dest="drive", folder="cloudtrail_chips", bucket=None, slots="all", sidecar_dir=None):
    out = build(site, year, month, slots)
    if out[0] is None:
        print(f"  {site['site_id']} {year}-{month:02d}: no images")
        return None
    img, side, region = out
    g = side["grid"]
    name = f"{site['site_id']}_{year}{month:02d}"
    kw = dict(
        image=img,
        description=name[:100],
        region=region,
        crs="EPSG:4326",
        crsTransform=[DX, 0, g["x0"], 0, -DX, g["y0"]],
        maxPixels=10000000000.0,
        fileFormat="GeoTIFF",
    )
    if dest == "drive":
        task = ee.batch.Export.image.toDrive(folder=folder, fileNamePrefix=name, **kw)
    else:
        task = ee.batch.Export.image.toCloudStorage(bucket=bucket, fileNamePrefix=f"{folder}/{name}", **kw)
    task.start()
    if sidecar_dir:
        os.makedirs(sidecar_dir, exist_ok=True)
        with open(os.path.join(sidecar_dir, name + ".json"), "w") as f:
            json.dump(side, f)
    print(f"  {name}: {len(side['time_start_ms'])} images, {g['nx']}x{g['ny']} px, task {task.id}")
    return task


def submit(sites, months, **kw):
    tasks = []
    for _, s in sites.iterrows():
        for y, m in months:
            t = export_one(s.to_dict(), y, m, **kw)
            if t is not None:
                tasks.append(t)
    return tasks


def wait(tasks, every=60):
    while True:
        st = [t.status()["state"] for t in tasks]
        counts = {k: st.count(k) for k in sorted(set(st))}
        print(time.strftime("%H:%M:%S"), counts, flush=True)
        if all((s in ("COMPLETED", "FAILED", "CANCELLED") for s in st)):
            for t, s in zip(tasks, st):
                if s != "COMPLETED":
                    print(
                        "  ",
                        t.config.get("description", t.id) if hasattr(t, "config") else t.id,
                        s,
                        t.status().get("error_message", ""),
                    )
            return counts
        time.sleep(every)
