import numpy as np

KM = 1000.0
BOX_NAMES = ["U", "N", "M", "F", "L", "R"]
BOX_CODES = {name: i + 1 for i, name in enumerate(BOX_NAMES)}
OBSCURED_RADIUS_M = 25 * KM
MARGIN_M = 2 * KM


def local_crs(lon0, lat0):
    return f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs"


def rotate(x, y, wind_from_deg):
    b = np.radians((np.asarray(wind_from_deg) + 180.0) % 360.0)
    ux, uy = (np.sin(b), np.cos(b))
    along = x * ux + y * uy
    cross = -x * uy + y * ux
    return (along, cross)


def land_frame(land_xy_list, wind_from_deg):
    pts = np.vstack(land_xy_list)
    a, c = rotate(pts[:, 0], pts[:, 1], wind_from_deg)
    return dict(x_up=a.min(), x_dn=a.max(), y_lo=c.min(), y_hi=c.max(), W=c.max() - c.min())


def box_limits(frame):
    yc = 0.5 * (frame["y_lo"] + frame["y_hi"])
    h = 0.5 * frame["W"] + MARGIN_M
    up, dn = (frame["x_up"], frame["x_dn"])
    return {
        "U": (up - 30 * KM, up - 10 * KM, yc - h, yc + h),
        "N": (dn, dn + 20 * KM, yc - h, yc + h),
        "M": (dn + 20 * KM, dn + 50 * KM, yc - h, yc + h),
        "F": (dn + 50 * KM, dn + 100 * KM, yc - h, yc + h),
        "L": (dn, dn + 50 * KM, yc + h, yc + 3 * h),
        "R": (dn, dn + 50 * KM, yc - 3 * h, yc - h),
    }


def label_points(x, y, wind_from_deg, frame):
    a, c = rotate(np.asarray(x, float), np.asarray(y, float), wind_from_deg)
    lab = np.zeros(a.shape, dtype=np.uint8)
    for name, (a0, a1, c0, c1) in box_limits(frame).items():
        inside = (a >= a0) & (a < a1) & (c >= c0) & (c < c1)
        lab[inside] = BOX_CODES[name]
    return lab


def box_polygons_lonlat(frame, wind_from_deg, lon0, lat0, n=8):
    from pyproj import Transformer

    tr = Transformer.from_crs(local_crs(lon0, lat0), "EPSG:4326", always_xy=True)
    b = np.radians((wind_from_deg + 180.0) % 360.0)
    ux, uy = (np.sin(b), np.cos(b))
    out = {}
    for name, (a0, a1, c0, c1) in box_limits(frame).items():
        aa = np.r_[np.linspace(a0, a1, n), np.full(n, a1), np.linspace(a1, a0, n), np.full(n, a0)]
        cc = np.r_[np.full(n, c0), np.linspace(c0, c1, n), np.full(n, c1), np.linspace(c1, c0, n)]
        x = aa * ux - cc * uy
        y = aa * uy + cc * ux
        lon, lat = tr.transform(x, y)
        out[name] = list(zip(lon, lat))
    return out
