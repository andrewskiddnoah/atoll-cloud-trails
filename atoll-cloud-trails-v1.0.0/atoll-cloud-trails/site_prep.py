import os, json
import numpy as np, pandas as pd, geopandas as gpd, shapely
from shapely.geometry import mapping, shape
from pyproj import Transformer
import cloudtrail_boxes as cb
import cloudtrail_index as ci
import goes_export as ge

DIRS = list(range(0, 360, 10))
SAT_LON = ge.SAT_LON
WEST_SWITCH = pd.Timestamp(ge.WEST_SWITCH, tz="UTC")
OTHER_RANGE_DEG = 2.5
GLINT_MIN = 25.0
GLINT_SCENE_MIN = 28.0


def _to_local(g, lon0, lat0):
    tr = Transformer.from_crs("EPSG:4326", cb.local_crs(lon0, lat0), always_xy=True)
    return shapely.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))


def _to_lonlat(g, lon0, lat0):
    tr = Transformer.from_crs(cb.local_crs(lon0, lat0), "EPSG:4326", always_xy=True)
    return shapely.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))


class LandIndex:

    def __init__(self, out_dir, ne_dir):
        cg = gpd.read_file(os.path.join(out_dir, "atoll_land_simplified.gpkg"))
        self.atolls = dict(zip(cg["Atoll"], cg.geometry))
        ato = pd.read_csv(os.path.join(out_dir, "atolls_cloudtrail.csv"))
        self.no_poly = ato[~ato["Atoll"].isin(self.atolls.keys())][["Atoll", "Lon", "Lat"]]
        parts = []
        for f in ["ne_10m_land", "ne_10m_minor_islands"]:
            g = gpd.read_file(os.path.join(ne_dir, f + ".shp"))[["geometry"]].explode(index_parts=False)
            parts += list(g.geometry.values)
        self.ne_all = parts
        win = shapely.union_all([shapely.box(120, -35, 180, 35), shapely.box(-180, -35, -60, 35)])
        near = shapely.union_all(
            [g.buffer(0.09) for g in self.atolls.values()]
            + [shapely.Point(r.Lon, r.Lat).buffer(0.09) for r in self.no_poly.itertuples()]
        )
        self.high = [p for p in parts if p.intersects(win) and (not p.intersects(near))]
        self._names = list(self.atolls.keys())
        self._atree = shapely.STRtree(list(self.atolls.values()))
        self._htree = shapely.STRtree(self.high)

    def other_land(self, lon0, lat0, exclude_atoll=None, exclude_geom=None):
        pt = shapely.Point(lon0, lat0)
        area = pt.buffer(OTHER_RANGE_DEG)
        out = []
        for i in self._atree.query(area):
            if self._names[i] != exclude_atoll and self.atolls[self._names[i]].distance(pt) < OTHER_RANGE_DEG:
                out.append(self.atolls[self._names[i]])
        for r in self.no_poly.itertuples():
            if r.Atoll != exclude_atoll and pt.distance(shapely.Point(r.Lon, r.Lat)) < OTHER_RANGE_DEG:
                loc = shapely.Point(0, 0).buffer(1000.0, quad_segs=8)
                out.append(_to_lonlat(loc, r.Lon, r.Lat))
        for i in self._htree.query(area):
            q = self.high[i].intersection(pt.buffer(OTHER_RANGE_DEG + 1.0))
            if exclude_geom is not None:
                q = q.difference(exclude_geom.buffer(0.02))
            if not q.is_empty:
                out.append(q.simplify(0.002))
        return out


def bermuda_outline(land):
    parts = [p for p in land.ne_all if p.intersects(shapely.box(-65.0, 32.1, -64.5, 32.6))]
    return shapely.union_all(parts)


def prepare(site, frames_df, land):
    lon0, lat0, kind = (float(site["lon"]), float(site["lat"]), site["kind"])
    if kind == "control":
        own = bermuda_outline(land)
        frames, own_loc = ci.frames_from_polygon(own, lon0, lat0, DIRS)
        other = land.other_land(lon0, lat0, exclude_geom=own)
    else:
        donor = site["geometry"]
        rows = frames_df[frames_df["Atoll"] == donor]
        frames = ci.frames_from_table(rows)
        dlon, dlat = (float(rows["lon0"].iloc[0]), float(rows["lat0"].iloc[0]))
        own_loc = _to_local(land.atolls[donor], dlon, dlat)
        other = land.other_land(lon0, lat0, exclude_atoll=donor if kind != "ghost" else None)
    excl_loc = own_loc.convex_hull.buffer(2000.0)
    own_excl = _to_lonlat(excl_loc, lon0, lat0)
    if kind == "ghost":
        other = [g for g in other if not g.intersects(own_excl)]
    else:
        other = [g.difference(own_excl) for g in other]
        other = [g for g in other if not g.is_empty]
    circle = _to_lonlat(shapely.Point(0, 0).buffer(ci_radius(), quad_segs=16), lon0, lat0)
    boxes, drop = ({}, {})
    other_u = shapely.union_all(other) if other else shapely.GeometryCollection()
    for d in DIRS:
        rings = cb.box_polygons_lonlat(frames[d], d, lon0, lat0, n=2)
        boxes[str(d)] = {b: [list(map(float, xy)) for xy in r] for b, r in rings.items()}
        drop[str(d)] = int(any((shapely.Polygon(rings[b]).intersects(other_u) for b in ["U", "N", "M", "L", "R"])))
    return dict(
        site_id=site["site_id"],
        kind=kind,
        lon0=lon0,
        lat0=lat0,
        satellite=site["satellite"],
        geometry=site.get("geometry"),
        grid=ge.chip_grid(lon0, lat0),
        frames={str(d): frames[d] for d in DIRS},
        boxes=boxes,
        circle=mapping(circle.simplify(20 / 111000.0)),
        own_excl=mapping(own_excl.simplify(50 / 111000.0)),
        other=[mapping(_mask_shape(g)) for g in other],
        drop=drop,
    )


def _mask_shape(g):
    parts = getattr(g, "geoms", [g])
    hulls = [p.convex_hull for p in parts if p.area > 0]
    u = shapely.union_all(hulls) if hulls else g
    return u.convex_hull if u.area < 0.01 else u.simplify(0.003)


def ci_radius():
    return 25000.0


def prepare_all(sites, out_dir, ne_dir, kinds=None):
    frames_df = pd.read_csv(os.path.join(out_dir, "atoll_box_frames.csv"))
    land = LandIndex(out_dir, ne_dir)
    rows = sites if kinds is None else sites[sites["kind"].isin(kinds)]
    return {r["site_id"]: prepare(r, frames_df, land) for _, r in rows.iterrows()}


def save_preps(preps, path):
    with open(path, "w") as f:
        json.dump(preps, f)


def load_preps(path):
    with open(path) as f:
        return json.load(f)


def land_mask_from_prep(prep, lon, lat):
    lon2, lat2 = np.meshgrid(lon, lat)
    m = shapely.contains_xy(shape(prep["own_excl"]), lon2, lat2)
    for g in prep["other"]:
        m |= shapely.contains_xy(shape(g), lon2, lat2)
    return m


def in_slots(times_utc, lon0, slots="ti"):
    t = pd.DatetimeIndex(times_utc)
    ok = np.isin(t.minute, [0, 30])
    hr_ok = np.zeros(len(t), bool)
    for h0, h1 in ge.utc_hour_ranges(lon0, slots):
        hr_ok |= (t.hour >= h0) & (t.hour <= h1) if h0 <= h1 else (t.hour >= h0) | (t.hour <= h1)
    return ok & hr_ok


def satellite_of(prep, times_utc):
    t = pd.DatetimeIndex(times_utc)
    if prep["satellite"] == "goes16":
        return np.array(["goes16"] * len(t))
    return np.where(t < WEST_SWITCH, "goes17", "goes18")


def scene_table(prep, times_utc, era5):
    t = pd.DatetimeIndex(times_utc)
    lon0, lat0 = (prep["lon0"], prep["lat0"])
    w = ci.winds_at(era5, t)
    d10 = np.mod(np.round(w["dir_from"].values / 10.0) * 10, 360)
    sat = satellite_of(prep, t)
    glint = np.full(len(t), np.nan)
    for s in np.unique(sat):
        m = sat == s
        glint[m] = np.ravel(ci.glint_angle(t[m], np.array(lon0), np.array(lat0), SAT_LON[s]))
    sza, _ = ci.sun_zenith_azimuth(t, np.array(lon0), np.array(lat0))
    lst = ci.local_solar_hour(t, lon0)
    local = (t + pd.to_timedelta(lon0 / 15.0, unit="h")).tz_localize(None).normalize()
    df = pd.DataFrame(
        dict(
            site_id=prep["site_id"],
            key=t.strftime("%Y%m%d%H%M"),
            time_ms=t.as_unit("ns").asi8 // 10**6,
            sat=sat,
            dir_from=w["dir_from"].values,
            speed=w["speed"].values,
            wind_ok=w["wind_ok"].values,
            sst=w["sst"].values,
            lcl_m=w["lcl_m"].values,
            glint=glint,
            sza=np.ravel(sza),
            lst=lst,
            local_date=local.strftime("%Y-%m-%d"),
        )
    )
    df["dir10"] = pd.array(np.where(np.isfinite(d10), d10, np.nan)).astype("Int64")
    df["band"] = ["d%03d" % v if pd.notna(v) else "" for v in df["dir10"]]
    df["vis_ok"] = (df["glint"] >= GLINT_SCENE_MIN).astype(int)
    df["drop"] = [prep["drop"].get(str(int(v)), 1) if pd.notna(v) else 1 for v in df["dir10"]]
    df["send"] = (
        df["wind_ok"].fillna(False).astype(bool)
        & (df["drop"] == 0)
        & df["sst"].notna()
        & (df["sza"] < 80)
        & (df["vis_ok"] == 1)
    )
    return df
