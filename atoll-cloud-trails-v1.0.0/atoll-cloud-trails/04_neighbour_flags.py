import sys, os, importlib.util
import numpy as np, pandas as pd, geopandas as gpd, shapely
from pyproj import Transformer, Geod

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloudtrail_boxes as cb

DIRS = list(range(0, 360, 10))
SEED = 20261119
GEOD = Geod(ellps="WGS84")


def load_land_lonlat(gpkg_dir, scripts_dir, ato, islands_csv):
    spec = importlib.util.spec_from_file_location("build", os.path.join(scripts_dir, "01_build_islands.py"))
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    isl = pd.read_csv(islands_csv)
    by_file = isl.dropna(subset=["Atoll"]).groupby("source_file")["Atoll"].agg(lambda s: s.mode().iloc[0])
    pos = {r.Atoll: (r.Lon, r.Lat) for r in ato.itertuples()}
    land = {}
    for src, name in by_file.items():
        g, _ = build.load_utm(os.path.join(gpkg_dir, src), pos[name])
        parts = g.geometry.make_valid().simplify(5.0).buffer(0).values
        geom = shapely.union_all(parts).simplify(10.0)
        land[name] = gpd.GeoSeries([geom], crs=g.crs).to_crs(4326).iloc[0]
    return land


def load_high_islands(ne_dir, land, no_poly):
    parts = []
    for f in ["ne_10m_land", "ne_10m_minor_islands"]:
        g = gpd.read_file(os.path.join(ne_dir, f + ".shp"))[["geometry"]].explode(index_parts=False)
        parts += list(g.geometry.values)
    win = shapely.union_all([shapely.box(120, -35, 180, 30), shapely.box(-180, -35, -110, 30)])
    parts = [p for p in parts if p.intersects(win)]
    atoll_pts = list(land.values()) + [shapely.Point(r.Lon, r.Lat) for r in no_poly.itertuples()]
    near_atoll = shapely.union_all([g.buffer(0.09) for g in atoll_pts])
    every = parts
    high = [p for p in parts if not p.intersects(near_atoll)]
    names = [f"island@{p.representative_point().x:.2f},{p.representative_point().y:.2f}" for p in high]
    return (high, names, every)


def main(gpkg_dir, atoll_csv, islands_csv, scripts_dir, out_dir, ne_dir):
    ato = pd.read_csv(atoll_csv)
    import time

    t = time.time()
    cache = os.path.join(out_dir, "atoll_land_simplified.gpkg")
    if os.path.exists(cache):
        cg = gpd.read_file(cache)
        land = dict(zip(cg["Atoll"], cg.geometry))
    else:
        land = load_land_lonlat(gpkg_dir, scripts_dir, ato, islands_csv)
        os.makedirs(out_dir, exist_ok=True)
        gpd.GeoDataFrame({"Atoll": list(land)}, geometry=list(land.values()), crs=4326).to_file(cache)
    print(
        f"loaded land in {time.time() - t:.0f}s; vertices: {sum((shapely.get_num_coordinates(g) for g in land.values()))}",
        flush=True,
    )
    print("atolls with land polygons matched:", len(land))
    no_poly = ato[~ato["Atoll"].isin(land.keys())]
    high, high_names, ne_all = load_high_islands(ne_dir, land, no_poly)
    high_cent = np.array([[p.centroid.x, p.centroid.y] for p in high])
    print("non-atoll land parts from Natural Earth:", len(high), flush=True)
    frames, flags = ([], [])
    import time

    t0 = time.time()
    for k, (name, geo) in enumerate(land.items()):
        if k % 25 == 0:
            print(f"  {k:3d}/{len(land)} atolls  {time.time() - t0:5.0f}s", flush=True)
        c = geo.centroid
        lon0, lat0 = (c.x, c.y)
        to_loc = Transformer.from_crs("EPSG:4326", cb.local_crs(lon0, lat0), always_xy=True).transform

        def shp_transform(f, gg):
            return shapely.transform(gg, lambda xy: np.column_stack(f(xy[:, 0], xy[:, 1])))

        own = shp_transform(to_loc, geo)
        own_parts = [np.asarray(p.exterior.coords) for p in getattr(own, "geoms", [own])]
        excl = own.convex_hull.buffer(2000)
        others = []
        for oname, ogeo in land.items():
            if oname == name:
                continue
            if GEOD.inv(lon0, lat0, ogeo.centroid.x, ogeo.centroid.y)[2] < 350000.0:
                others.append((oname, shp_transform(to_loc, ogeo)))
        for r in no_poly.itertuples():
            if GEOD.inv(lon0, lat0, r.Lon, r.Lat)[2] < 350000.0:
                x, y = to_loc(r.Lon, r.Lat)
                others.append((r.Atoll + " (table position)", shapely.Point(x, y).buffer(1000)))
        for hname, hp, hc in zip(high_names, high, high_cent):
            if abs(hc[1] - lat0) > 8 or abs((hc[0] - lon0 + 180) % 360 - 180) > 8:
                if hp.area < 50:
                    continue
            if hp.distance(shapely.Point(lon0, lat0)) > 3.5:
                continue
            hl = shp_transform(to_loc, hp).difference(excl)
            if not hl.is_empty:
                others.append((hname, hl))
        for d in DIRS:
            fr = cb.land_frame(own_parts, d)
            frames.append(dict(Atoll=name, wind_from_deg=d, lon0=lon0, lat0=lat0, **fr))
            lims = cb.box_limits(fr)
            b = np.radians((d + 180.0) % 360.0)
            ux, uy = (np.sin(b), np.cos(b))
            row = dict(Atoll=name, wind_from_deg=d)
            names_in = []
            for bn, (a0, a1, c0, c1) in lims.items():
                corners = [(a0, c0), (a1, c0), (a1, c1), (a0, c1)]
                poly = shapely.Polygon([(a * ux - cc * uy, a * uy + cc * ux) for a, cc in corners])
                hit = [on for on, og in others if poly.intersects(og)]
                row[f"land_in_{bn}"] = len(hit)
                row[f"flag_{bn}"] = int(len(hit) > 0)
                names_in += [f"{bn}:{h}" for h in hit]
            row["other_land"] = "; ".join(names_in)
            row["drop_scene"] = int(any((row[f"flag_{b}"] for b in ["U", "N", "M", "L", "R"])))
            flags.append(row)
    fr = pd.DataFrame(frames)
    fl = pd.DataFrame(flags)
    os.makedirs(out_dir, exist_ok=True)
    fr = fr.round({"lon0": 6, "lat0": 6, "x_up": 1, "x_dn": 1, "y_lo": 1, "y_hi": 1, "W": 1})
    fr.to_csv(os.path.join(out_dir, "atoll_box_frames.csv"), index=False)
    fl.to_csv(os.path.join(out_dir, "neighbour_flags_by_direction.csv"), index=False)
    gh = make_ghosts(land, no_poly, ato, out_dir, ne_all)
    print("frames", fr.shape, "flags", fl.shape, "ghosts", gh.shape)


def make_ghosts(land, no_poly, ato, out_dir, ne_all):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(SEED)
    lons = [np.array([g.centroid.x for g in land.values()]), no_poly["Lon"].values]
    lats = [np.array([g.centroid.y for g in land.values()]), no_poly["Lat"].values]
    win = shapely.box(-175, -30, -125, 15)
    for g in list(land.values()) + [p.intersection(win) for p in ne_all if p.intersects(win)]:
        xy = shapely.get_coordinates(g)
        xy = np.r_[xy[::20], [[g.centroid.x, g.centroid.y]]] if len(xy) else xy
        lons.append(xy[:, 0])
        lats.append(xy[:, 1])
    pts_lon, pts_lat = (np.concatenate(lons), np.concatenate(lats))

    def unit(lon, lat):
        lo, la = (np.radians(lon), np.radians(lat))
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]

    tree = cKDTree(unit(pts_lon, pts_lat))
    chord100 = 2 * np.sin(100.0 / 6371.0 / 2)
    ghosts = []
    while len(ghosts) < 300:
        lat = rng.uniform(-25, 10)
        lon = rng.uniform(-170, -130)
        dist, _ = tree.query(unit(np.array([lon]), np.array([lat])))
        if dist[0] >= chord100:
            ghosts.append((lon, lat, 2 * 6371.0 * np.arcsin(dist[0] / 2)))
    main_sample = ato[
        (ato["best_satellite"] == "goes_west") & (ato["best_vza_deg"] <= 60) & ato["Atoll"].isin(land.keys())
    ]["Atoll"].values
    donors = rng.choice(np.sort(main_sample), size=300, replace=True)
    gh = pd.DataFrame(ghosts, columns=["lon", "lat", "nearest_land_km"])
    gh.insert(0, "ghost_id", [f"G{i:03d}" for i in range(300)])
    gh["donor_atoll"] = donors
    gh.to_csv(os.path.join(out_dir, "ghost_atolls.csv"), index=False, float_format="%.5f")
    print("ghosts", gh.shape, "land points in tree", len(pts_lon), "donor pool", len(main_sample), flush=True)
    return gh


if __name__ == "__main__":
    main(*sys.argv[1:7])
