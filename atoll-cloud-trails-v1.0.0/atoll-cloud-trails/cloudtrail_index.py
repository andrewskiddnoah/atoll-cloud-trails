import json
import numpy as np
import pandas as pd
from pyproj import Transformer
import cloudtrail_boxes as cb

R_E_KM, R_GEO_KM = (6378.137, 42164.0)
NODATA = 255


def decode_chip(tif_path, sidecar_path):
    import rasterio

    with rasterio.open(tif_path) as src:
        raw = src.read()
        tr = src.transform
        ny, nx = (src.height, src.width)
    times = pd.to_datetime(json.load(open(sidecar_path))["time_start_ms"], unit="ms", utc=True)
    if raw.shape[0] != 2 * len(times):
        raise ValueError(f"{tif_path}: {raw.shape[0]} bands but {len(times)} times in sidecar")
    r = raw[0::2].astype(np.float32)
    b = raw[1::2].astype(np.float32)
    refl = np.where(r == NODATA, np.nan, r / 200.0)
    bt = np.where(b == NODATA, np.nan, 200.0 + b / 2.0)
    lon = tr.c + tr.a * (np.arange(nx) + 0.5)
    lat = tr.f + tr.e * (np.arange(ny) + 0.5)
    return (times, refl, bt, lon, lat)


def local_solar_hour(times_utc, lon):
    t = pd.DatetimeIndex(times_utc)
    h = t.hour + t.minute / 60.0 + t.second / 3600.0
    return np.mod(np.asarray(h) + lon / 15.0, 24.0)


def sun_zenith_azimuth(times_utc, lon, lat):
    t = pd.DatetimeIndex(times_utc)
    doy = np.asarray(t.dayofyear, float)
    hr = np.asarray(t.hour + t.minute / 60.0 + t.second / 3600.0, float)
    g = 2 * np.pi / 365.0 * (doy - 1 + (hr - 12) / 24.0)
    eqt = 229.18 * (
        7.5e-05 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(g)
        + 0.070257 * np.sin(g)
        - 0.006758 * np.cos(2 * g)
        + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g)
        + 0.00148 * np.sin(3 * g)
    )
    shp = (-1,) + (1,) * np.ndim(lon)
    eqt, decl, hr = (eqt.reshape(shp), decl.reshape(shp), hr.reshape(shp))
    tst = hr * 60 + eqt + 4 * np.asarray(lon)
    ha = np.radians(tst / 4.0 - 180.0)
    phi = np.radians(np.asarray(lat))
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    zen = np.arccos(np.clip(cosz, -1, 1))
    az = np.arctan2(np.sin(ha), np.cos(ha) * np.sin(phi) - np.tan(decl) * np.cos(phi))
    az = np.mod(np.degrees(az) + 180.0, 360.0)
    return (np.degrees(zen), az)


def _enu_basis(lon, lat):
    lo, la = (np.radians(lon), np.radians(lat))
    e = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], -1)
    n = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
    u = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    return (e, n, u)


def satellite_view(lon, lat, sat_lon):
    lon, lat = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float))
    lo, la = (np.radians(lon), np.radians(lat))
    p = R_E_KM * np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    s = np.array([R_GEO_KM * np.cos(np.radians(sat_lon)), R_GEO_KM * np.sin(np.radians(sat_lon)), 0.0])
    d = s - p
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    e, n, u = _enu_basis(lon, lat)
    v = np.stack([(d * e).sum(-1), (d * n).sum(-1), (d * u).sum(-1)], -1)
    return (v, np.degrees(np.arccos(np.clip(v[..., 2], -1, 1))))


def glint_angle(times_utc, lon, lat, sat_lon):
    v, _ = satellite_view(lon, lat, sat_lon)
    zen, az = sun_zenith_azimuth(times_utc, lon, lat)
    z, a = (np.radians(zen), np.radians(az))
    s = np.stack([np.sin(z) * np.sin(a), np.sin(z) * np.cos(a), np.cos(z)], -1)
    r = s * np.array([-1.0, -1.0, 1.0])
    cosg = (r * v[None]).sum(-1)
    return np.degrees(np.arccos(np.clip(cosg, -1, 1)))


class PixelGeometry:

    def __init__(self, lon, lat, site_lon, site_lat, frames_by_dir, land_mask):
        self.lon2, self.lat2 = np.meshgrid(lon, lat)
        tr = Transformer.from_crs("EPSG:4326", cb.local_crs(site_lon, site_lat), always_xy=True)
        self.x, self.y = tr.transform(self.lon2, self.lat2)
        self.r = np.hypot(self.x, self.y)
        self.bearing = np.mod(np.degrees(np.arctan2(self.x, self.y)), 360.0)
        self.land = land_mask
        from scipy import ndimage

        self.land_or_coast = ndimage.binary_dilation(land_mask, iterations=1)
        self.labels = {
            d: np.where(land_mask, 0, cb.label_points(self.x, self.y, d, fr)) for d, fr in frames_by_dir.items()
        }
        self.sector = (self.bearing // 10).astype(int)

    def labels_for(self, wind_from_deg):
        d = int(np.round(wind_from_deg / 10.0) * 10) % 360
        return self.labels[d]


JOHNSTON = dict(albedo=0.15, radius_deg=0.25, alpha=0.33, beta=0.08, sza_max=75.0)


def _nearest_sectors(direction_deg, k=9):
    centres = np.arange(36) * 10 + 5.0
    d = np.abs((centres - direction_deg + 180) % 360 - 180)
    return np.argsort(d, kind="stable")[:k]


def johnston_classify(refl, geom, wind_from_deg, sza_centre, params=JOHNSTON):
    radius_m = params["radius_deg"] * 111195.0
    inside = (geom.r <= radius_m) & ~geom.land_or_coast
    T = refl.shape[0]
    cls = np.full(T, "NA", dtype=object)
    cfc = np.full(T, np.nan)
    dmax = np.full(T, np.nan)
    umax = np.full(T, np.nan)
    sec = geom.sector[inside]
    for t in range(T):
        if not np.isfinite(wind_from_deg[t]) or sza_centre[t] >= params["sza_max"]:
            continue
        rv = refl[t][inside]
        ok = np.isfinite(rv)
        if rv.size == 0 or ok.mean() < 0.7:
            continue
        cloud = rv[ok] > params["albedo"]
        cfc[t] = cloud.mean()
        if cfc[t] > params["alpha"]:
            cls[t] = "OB"
            continue
        s = sec[ok]
        frac = np.full(36, np.nan)
        for k in range(36):
            m = s == k
            if m.any():
                frac[k] = cloud[m].mean()
        up = frac[_nearest_sectors(wind_from_deg[t])]
        dn = frac[_nearest_sectors((wind_from_deg[t] + 180) % 360)]
        umax[t], dmax[t] = (np.nanmax(up), np.nanmax(dn))
        cls[t] = "CT" if dmax[t] - umax[t] > params["beta"] else "NT"
    return (cls, cfc, dmax, umax)


def box_fractions(cloud, geom, wind_from_deg, min_valid=0.7):
    T = cloud.shape[0]
    out = {f"cf_{b}": np.full(T, np.nan) for b in cb.BOX_NAMES}
    out["cf_circle25"] = np.full(T, np.nan)
    circle = (geom.r <= cb.OBSCURED_RADIUS_M) & ~geom.land
    for t in range(T):
        if not np.isfinite(wind_from_deg[t]):
            continue
        lab = geom.labels_for(wind_from_deg[t])
        c = cloud[t]
        for b in cb.BOX_NAMES:
            m = lab == cb.BOX_CODES[b]
            vals = c[m]
            ok = np.isfinite(vals)
            if m.sum() and ok.mean() >= min_valid:
                out[f"cf_{b}"][t] = vals[ok].mean()
        vc = c[circle]
        okc = np.isfinite(vc)
        if okc.mean() >= min_valid:
            out["cf_circle25"][t] = vc[okc].mean()
    df = pd.DataFrame(out)
    df["cf_NM"] = (20 * df["cf_N"] + 30 * df["cf_M"]) / 50
    df["e"] = df["cf_NM"] - df["cf_U"]
    return df


def to_albedo(refl, times_utc, lon, lat, sza_max=80.0, chunk=100):
    lon2, lat2 = np.meshgrid(np.asarray(lon, float), np.asarray(lat, float))
    out = np.empty(refl.shape, np.float32)
    t = pd.DatetimeIndex(times_utc)
    for a in range(0, len(t), chunk):
        z, _ = sun_zenith_azimuth(t[a : a + chunk], lon2, lat2)
        c = np.cos(np.radians(z)).astype(np.float32)
        out[a : a + chunk] = np.where(z < sza_max, refl[a : a + chunk] / c, np.nan)
    return out


def clear_sky_background(refl, times_utc, pct=10):
    t = pd.DatetimeIndex(times_utc)
    key = t.month * 100 + t.hour * 2 + (t.minute >= 30)
    bg = np.full_like(refl, np.nan)
    for k in np.unique(key):
        idx = np.where(key == k)[0]
        if len(idx) >= 5:
            with np.errstate(all="ignore"):
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    p = np.nanpercentile(refl[idx], pct, axis=0)
            p[np.isfinite(refl[idx]).sum(axis=0) < 5] = np.nan
            bg[idx] = p[None]
    return bg


def cloud_mask(refl, bt, background, sst_k, glint_deg, delta=0.08, ir_offset=4.0, glint_min=25.0):
    vis_ok = np.isfinite(refl) & np.isfinite(background) & (glint_deg >= glint_min)
    vis_cloud = vis_ok & (refl - background > delta)
    ir_ok = np.isfinite(bt) & np.isfinite(sst_k)[:, None, None]
    ir_cloud = ir_ok & (bt < sst_k[:, None, None] - ir_offset)
    known = vis_ok | ir_ok
    out = np.where(known, (vis_cloud | ir_cloud).astype(np.float32), np.nan)
    return out


def trail_index(scenes, n_boot=1000, seed=0):
    s = scenes[scenes["keep"] & scenes["e"].notna()]
    aft = s[(s["lst"] >= 13) & (s["lst"] < 16)]
    mor = s[(s["lst"] >= 6) & (s["lst"] < 8)]
    if len(aft) == 0 or len(mor) == 0:
        return dict(TI=np.nan, lo=np.nan, hi=np.nan, n_aft=len(aft), n_mor=len(mor))
    ti = aft["e"].mean() - mor["e"].mean()
    da = aft.groupby("date")["e"].agg(["sum", "count"])
    dm = mor.groupby("date")["e"].agg(["sum", "count"])
    days = np.union1d(da.index, dm.index)
    da = da.reindex(days, fill_value=0)
    dm = dm.reindex(days, fill_value=0)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(days), len(days))
        na, nm = (da["count"].values[i].sum(), dm["count"].values[i].sum())
        if na and nm:
            bs.append(da["sum"].values[i].sum() / na - dm["sum"].values[i].sum() / nm)
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return dict(TI=ti, lo=lo, hi=hi, n_aft=len(aft), n_mor=len(mor))


def winds_at(era5, times_utc, speed_range=(3.0, 12.0)):
    e = era5.set_index(pd.to_datetime(era5["time_utc"], utc=True)).sort_index()
    t = pd.to_datetime(times_utc, utc=True)
    h0 = t.floor("h")
    h1 = h0 + pd.Timedelta(hours=1)
    w = np.asarray((t - h0) / pd.Timedelta(hours=1), float)
    out = {}
    for c in ["u10", "v10", "t2m", "d2m", "sst"]:
        a = e[c].reindex(h0).values
        b = e[c].reindex(h1).values
        out[c] = np.where(w > 0, (1 - w) * a + w * b, a)
    s0 = e["steady"].reindex(h0).fillna(False).astype(bool).values
    s1 = e["steady"].reindex(h1).fillna(False).astype(bool).values
    out["steady"] = np.where(w > 0, s0 & s1, s0)
    df = pd.DataFrame(out, index=t)
    df["speed"] = np.hypot(df["u10"], df["v10"])
    df["dir_from"] = np.mod(np.degrees(np.arctan2(-df["u10"], -df["v10"])), 360.0)
    df["lcl_m"] = 125.0 * (df["t2m"] - df["d2m"])
    df["wind_ok"] = df["speed"].between(*speed_range) & df["steady"]
    return df


def frames_from_polygon(poly_lonlat, lon0, lat0, dirs=range(0, 360, 10)):
    import shapely

    tr = Transformer.from_crs("EPSG:4326", cb.local_crs(lon0, lat0), always_xy=True)
    loc = shapely.transform(poly_lonlat, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
    parts = [np.asarray(p.exterior.coords) for p in getattr(loc, "geoms", [loc])]
    return ({d: cb.land_frame(parts, d) for d in dirs}, loc)


def frames_from_table(frames_csv_rows):
    return {
        int(r.wind_from_deg): dict(x_up=r.x_up, x_dn=r.x_dn, y_lo=r.y_lo, y_hi=r.y_hi, W=r.W)
        for r in frames_csv_rows.itertuples()
    }


def land_mask_on_chip(lon, lat, site_lon, site_lat, land_polys_lonlat, own_hull_buffer_m=2000.0):
    import shapely

    lon2, lat2 = np.meshgrid(lon, lat)
    tr = Transformer.from_crs("EPSG:4326", cb.local_crs(site_lon, site_lat), always_xy=True)
    x, y = tr.transform(lon2, lat2)
    mask = np.zeros(lon2.shape, bool)
    for k, g in enumerate(land_polys_lonlat):
        gl = shapely.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
        if k == 0:
            gl = gl.convex_hull.buffer(own_hull_buffer_m)
        else:
            gl = gl.buffer(1000.0)
        mask |= shapely.contains_xy(gl, x, y)
    return mask
