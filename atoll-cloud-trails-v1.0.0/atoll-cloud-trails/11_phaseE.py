import os, sys, json, glob, hashlib, argparse, importlib.util, datetime, warnings
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import goes_export as ge


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ti = _load("ti08", "08_trail_index.py")
pd10 = _load("pd10", "10_phaseD.py")
VZA_PRIMARY = 40.0
MIN_AFT = ti.MIN_AFT
MIN_AFT_YEAR = 50
ASTAR_GRID = np.linspace(np.log10(0.3), np.log10(30.0), 100)
N_BOOT_SITE, N_BOOT_ASTAR = (1000, 2000)
SEED = 20261122
EFFECT_PP = pd10.EFFECT_PP
Z = 1.959964
AFT, MOR = ((13.0, 16.0), (6.0, 8.0))
R_EARTH_KM, H_EYE_KM, H_TREES_KM = (6371.0, 0.0025, 0.025)
CLOUD_TOPS_KM = (0.5, 1.0, 1.5, 2.0)
PUBLISHED_ATOLL_CLOUD_KM = 50.0
TRAIL_LEN_KM = 50.0
ISOLATION_KM = 100.0
YEARS_LABEL = "2022-23"
SIZE_CLASSES = [("under 2 km2", 0, 2), ("2-10 km2", 2, 10), ("over 10 km2", 10, np.inf)]
BOX_X = {"U": -20.0, "N": 10.0, "M": 35.0}


def sha_file(p, h=None):
    h = h or hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h


def sha_dir(d):
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(d, "*.csv"))):
        h.update(os.path.basename(p).encode())
        sha_file(p, h)
    return h.hexdigest()


def input_hashes(a):
    out = dict(
        tables=sha_dir(a.tables),
        scenes=sha_dir(a.scenes),
        sites=sha_file(a.sites).hexdigest(),
        calibration=sha_file(a.calibration).hexdigest(),
    )
    for f in ["atolls_cloudtrail.csv", "atoll_fetch_by_direction.csv", "ghost_atolls.csv", "site_preps.json"]:
        p = os.path.join(a.data, f)
        if os.path.exists(p):
            out[f] = sha_file(p).hexdigest()
    for f in ["11_phaseE.py", "08_trail_index.py", "10_phaseD.py", "cloudtrail_index.py", "decisions.md"]:
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            out[f] = sha_file(p).hexdigest()
    return out


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def vza_deg(lon, lat, sat_lon=-137.0):
    lam, phi = (np.radians(np.asarray(lon, float) - sat_lon), np.radians(np.asarray(lat, float)))
    cg = np.clip(np.cos(phi) * np.cos(lam), -1, 1)
    return np.degrees(np.arctan2(np.sqrt(1 - cg**2), cg - 6378.137 / 42164.17))


def nearest_other_land_km(prep):
    if not prep.get("other"):
        return np.inf
    from shapely.geometry import shape
    import site_prep as sp
    import shapely

    best = np.inf
    for g in prep["other"]:
        geom = sp._to_local(shape(g), prep["lon0"], prep["lat0"])
        best = min(best, geom.distance(shapely.Point(0, 0)) / 1000.0)
    return best


def site_meta(sites, data_dir):
    ato = pd.read_csv(os.path.join(data_dir, "atolls_cloudtrail.csv")).set_index("Atoll")
    preps = json.load(open(os.path.join(data_dir, "site_preps.json")))
    m = sites[sites["kind"] != "control"].copy()
    m["geom"] = m["geometry"]
    m["vza"] = vza_deg(m["lon"], m["lat"])
    isat = m["kind"] != "ghost"
    m.loc[isat, "vza"] = m.loc[isat, "atoll"].map(ato["best_vza_deg"])
    m["land_km2"] = m["atoll"].map(ato["land_km2"])
    m["hull_km2"] = m["atoll"].map(ato["hull_km2"])
    m["country"] = m["atoll"].map(ato["Country"])
    m["blocked_all"] = [
        all((int(v) == 1 for v in preps[s]["drop"].values())) if s in preps else np.nan for s in m["site_id"]
    ]
    try:
        m["other_land_km"] = [nearest_other_land_km(preps[s]) if s in preps else np.nan for s in m["site_id"]]
    except Exception as e:
        print("nearest-land distances unavailable:", e)
        m["other_land_km"] = np.nan
    return m.set_index("site_id")


def h1_test(tis, p95):
    from scipy.stats import binomtest

    tis = np.asarray(tis, float)
    tis = tis[np.isfinite(tis)]
    n, k = (len(tis), int((tis > p95).sum()))
    p = float(binomtest(k, n, 0.05, alternative="greater").pvalue) if n else np.nan
    return dict(n=n, k=k, expected_by_chance=round(0.05 * n, 2), p_value=p)


def aic(rss, n, k):
    return n * np.log(max(rss, 1e-300) / n) + 2 * k


def fit_threshold(logA, y, grid=ASTAR_GRID):
    logA, y = (np.asarray(logA, float), np.asarray(y, float))
    n, ym = (len(y), y.mean())
    rss_flat = float(((y - ym) ** 2).sum())
    X = np.column_stack([np.ones(n), logA])
    b_lin = np.linalg.lstsq(X, y, rcond=None)[0]
    rss_lin = float(((y - X @ b_lin) ** 2).sum())
    Xg = np.maximum(0.0, logA[None, :] - grid[:, None])
    xm = Xg.mean(1)
    sxx = ((Xg - xm[:, None]) ** 2).sum(1)
    sxy = ((Xg - xm[:, None]) * (y - ym)[None, :]).sum(1)
    c1 = np.where(sxx > 1e-12, sxy / np.where(sxx > 1e-12, sxx, 1), 0.0)
    c0 = ym - c1 * xm
    rss = ((y[None, :] - c0[:, None] - c1[:, None] * Xg) ** 2).sum(1)
    j = int(np.argmin(rss))
    a = dict(flat=aic(rss_flat, n, 2), linear=aic(rss_lin, n, 3), segmented=aic(float(rss[j]), n, 4))
    best = min(a, key=a.get)
    return dict(
        n=n,
        A_star_km2=float(10 ** grid[j]),
        c0=float(c0[j]),
        c1=float(c1[j]),
        grid_index=j,
        at_grid_edge=bool(j in (0, len(grid) - 1)),
        rss=dict(flat=rss_flat, linear=rss_lin, segmented=float(rss[j])),
        aic=a,
        best_model=best,
        linear_coef=b_lin.tolist(),
        rising_threshold=bool(best == "segmented" and c1[j] > 0),
    )


def threshold_test(logA, y, n_boot, rng):
    fit = fit_threshold(logA, y)
    n = len(y)
    astar, seg_best, edge = ([], 0, 0)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        f = fit_threshold(logA[i], y[i])
        astar.append(f["A_star_km2"])
        seg_best += f["best_model"] == "segmented"
        edge += f["at_grid_edge"]
    lo, hi = np.percentile(astar, [2.5, 97.5])
    fit.update(
        A_star_ci_km2=[float(lo), float(hi)],
        boot=n_boot,
        boot_share_segmented_best=seg_best / n_boot,
        boot_share_at_grid_edge=edge / n_boot,
        delta_aic_vs_segmented={k: v - fit["aic"]["segmented"] for k, v in fit["aic"].items()},
    )
    if fit["best_model"] == "segmented" and fit["c1"] <= 0:
        fit["note"] = "no rising threshold (best segmented fit has c1 <= 0)"
    return fit


def h2_sample(df, meta, fetch, site_ids, window=None, years=None):
    k = df[df["keep"].to_numpy() & df["site_id"].isin(site_ids).to_numpy()].copy()
    if window is not None:
        k = k[((k["lst"] >= window[0]) & (k["lst"] < window[1])).to_numpy()]
    else:
        ok = np.zeros(len(k), bool)
        for w in (MOR, AFT):
            ok |= ((k["lst"] >= w[0]) & (k["lst"] < w[1])).to_numpy()
        k = k[ok]
    if years:
        k = k[pd.to_datetime(k["time_ms"], unit="ms", utc=True).dt.year.isin(years).to_numpy()]
    d10 = scene_dir10(k)
    geom = k["site_id"].map(meta["geom"])
    L = pd.Series(list(zip(geom, d10)), index=k.index).map(fetch).astype(float)
    s = pd.DataFrame(
        dict(
            site=k["site_id"].to_numpy(),
            atoll=(k["site_id"].map(meta["kind"]) != "ghost").astype(float).to_numpy(),
            L=np.clip(L.to_numpy(), 50, None),
            U=k["speed"].to_numpy(float),
            LCL=k["lcl_m"].to_numpy(float) / 1000.0,
            hour=np.floor(k["lst"].to_numpy(float)).astype(int),
            month=pd.to_datetime(k["local_date"]).dt.month.to_numpy(),
            sat18=(k["sat"].astype(str) == "goes18").astype(float).to_numpy(),
            date=k["local_date"].astype(str).to_numpy(),
            y=k["flag"].to_numpy(float),
        )
    )
    s = s[np.isfinite(s["L"]) & np.isfinite(s["U"]) & (s["U"] > 0) & np.isfinite(s["LCL"])].reset_index(drop=True)
    s["l2L"] = np.log2(s["L"]) - s.groupby("site")["L"].transform(lambda x: np.log2(x).mean())
    s["l2L_x_atoll"] = s["l2L"] * s["atoll"]
    s["lnU"] = np.log(s["U"])
    return s


def scene_dir10(k):
    if "dir10" in k.columns and k["dir10"].notna().any():
        d = pd.to_numeric(k["dir10"], errors="coerce")
    else:
        d = pd.to_numeric(k["band"].astype(str).str.slice(1), errors="coerce")
    return (np.round(d / 10) * 10 % 360).astype("Int64").to_numpy()


def h2_design(s, interaction=True):
    parts = [
        pd.get_dummies(s["month"].astype(str), prefix="m", drop_first=True, dtype=float),
        pd.get_dummies(s["hour"].astype(str), prefix="h", drop_first=True, dtype=float),
    ]
    cont = ["l2L"] + (["l2L_x_atoll"] if interaction else []) + ["lnU", "LCL", "sat18"]
    cont = [c for c in cont if s[c].std() > 1e-09]
    Xb = pd.concat(parts + [s[cont]], axis=1)
    return (Xb.to_numpy(float), list(Xb.columns))


def h2_fit(s, interaction=True):
    Xb, cols = h2_design(s, interaction)
    site = pd.factorize(s["site"])[0]
    groups = pd.factorize(s["date"])[0]
    beta, se, N, info = pd10.fe_logit(s["y"].to_numpy(), site, Xb, groups, full=True)
    return dict(
        beta=beta,
        se=se,
        N=N,
        cols=cols,
        V=info["V"],
        info={k: v for k, v in info.items() if k != "V"},
        sites=int(s["site"].nunique()),
        atoll_sites=int(s.loc[s["atoll"] == 1, "site"].nunique()),
    )


def lin_comb(fit, w):
    idx = [fit["cols"].index(c) for c in w]
    v = np.array([w[c] for c in w])
    est = float(v @ fit["beta"][idx])
    se = float(np.sqrt(v @ fit["V"][np.ix_(idx, idx)] @ v))
    return dict(est=est, se=se, lo=est - Z * se, hi=est + Z * se)


def h2_call(lo, hi, eff):
    if lo > 0:
        return "per-parcel warming" + (" (smaller than the planned effect)" if hi < eff else "")
    if hi < 0:
        return "unresolved (negative fetch effect; neither model predicts it)"
    if hi < eff:
        return "total heating"
    return "unresolved"


def h2_pooled(s, eff):
    f = h2_fit(s, True)
    if "l2L_x_atoll" not in f["cols"]:
        return dict(error="log2 L x atoll has no variation", N=f["N"])
    tg, dt = (lin_comb(f, {"l2L": 1.0}), lin_comb(f, {"l2L_x_atoll": 1.0}))
    out = dict(
        N=f["N"],
        sites=f["sites"],
        atoll_sites=f["atoll_sites"],
        fit=f["info"],
        theta_ghost_artifact=tg,
        dtheta=dt,
        theta_atoll=lin_comb(f, {"l2L": 1.0, "l2L_x_atoll": 1.0}),
        planned_effect_logit=eff,
        call=h2_call(dt["lo"], dt["hi"], eff),
        coefficients={
            c: dict(est=float(b), se=float(e))
            for c, b, e in zip(f["cols"], f["beta"], f["se"])
            if not c.startswith(("m_", "h_"))
        },
    )
    if "lnU" in f["cols"]:
        out["dtheta_plus_c_ln2_exploratory"] = lin_comb(f, {"l2L_x_atoll": 1.0, "lnU": np.log(2)})
    return out


def h2_atoll_only(s):
    a = s[s["atoll"] == 1].reset_index(drop=True)
    f = h2_fit(a, False)
    out = dict(N=f["N"], sites=f["sites"], fit=f["info"], theta=lin_comb(f, {"l2L": 1.0}))
    if "lnU" in f["cols"]:
        out["c_per_e_fold_U"] = lin_comb(f, {"lnU": 1.0})
        out["theta_plus_c_ln2"] = lin_comb(f, {"l2L": 1.0, "lnU": np.log(2)})
        out["note"] = (
            "per-parcel warming predicts theta + c ln2 = 0 (c is per e-fold of U, theta per doubling of L); theta here still contains the box-width artifact"
        )
    return out


def parallax(df, meta, window):
    k = df[df["keep"].to_numpy() & df["site_id"].isin(meta.index).to_numpy()]
    k = k[((k["lst"] >= window[0]) & (k["lst"] < window[1])).to_numpy()]
    d10 = scene_dir10(k).astype(float)
    lon = k["site_id"].map(meta["lon"]).to_numpy(float)
    lat = k["site_id"].map(meta["lat"]).to_numpy(float)
    sat_lon = np.where(k["sat"].astype(str) == "goes17", ge.SAT_LON["goes17"], ge.SAT_LON["goes18"])
    p1, dl = (np.radians(lat), np.radians(sat_lon - lon))
    to_sub = np.degrees(np.arctan2(np.sin(dl), -np.sin(p1) * np.cos(dl)))
    away = (to_sub + 180) % 360
    phi = np.radians((d10 + 180) % 360 - away)
    x = np.cos(phi) * np.tan(np.radians(k["site_id"].map(meta["vza"]).to_numpy(float)))
    d = pd.DataFrame(
        dict(
            site=k["site_id"].to_numpy(),
            kind=k["site_id"].map(meta["kind"]).to_numpy(),
            x=x,
            e=k["e"].to_numpy(float),
            date=k["local_date"].astype(str).to_numpy(),
        )
    )
    d = d[np.isfinite(d["x"]) & np.isfinite(d["e"])]
    out = {}
    for name, g in [("atolls", d[d["kind"] != "ghost"]), ("ghosts", d[d["kind"] == "ghost"])]:
        if len(g) < 50:
            continue
        xd = g["x"] - g.groupby("site")["x"].transform("mean")
        ed = g["e"] - g.groupby("site")["e"].transform("mean")
        sxx = float((xd**2).sum())
        if sxx <= 0:
            continue
        b = float((xd * ed).sum() / sxx)
        u = ed - b * xd
        sc = (xd * u).groupby(g["date"]).sum()
        G, N, K = (len(sc), len(g), g["site"].nunique() + 1)
        se = float(np.sqrt((sc**2).sum() / sxx**2 * G / (G - 1) * (N - 1) / max(N - K, 1)))
        out[name] = dict(slope=b, se=se, lo=b - Z * se, hi=b + Z * se, N=N, sites=int(g["site"].nunique()))
    return out


def downwind_profile(df, meta, site_ids_by_class, n_boot, rng):
    k = df[df["keep"].to_numpy()]
    aft = k[((k["lst"] >= AFT[0]) & (k["lst"] < AFT[1])).to_numpy()].groupby("site_id")[["cf_U", "cf_N", "cf_M"]].mean()
    mor = k[((k["lst"] >= MOR[0]) & (k["lst"] < MOR[1])).to_numpy()].groupby("site_id")[["cf_U", "cf_N", "cf_M"]].mean()
    dlt = (aft - mor).dropna()
    out = {}
    for cls, ids in site_ids_by_class.items():
        v = dlt[dlt.index.isin(ids)].to_numpy()
        if len(v) == 0:
            continue
        bs = (
            np.array([v[rng.integers(0, len(v), len(v))].mean(0) for _ in range(n_boot)])
            if len(v) > 1
            else np.repeat(v, 2, 0)
        )
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        out[cls] = {b: dict(mean=float(v[:, i].mean()), lo=float(lo[i]), hi=float(hi[i])) for i, b in enumerate("UNM")}
        out[cls]["sites"] = int(len(v))
    return out


def horizon_km(h_km):
    return float(np.sqrt(2 * R_EARTH_KM * h_km) + np.sqrt(2 * R_EARTH_KM * H_EYE_KM))


def h3_lite(res, meta, ghost_ref):
    g_med = float(np.nanmedian(ghost_ref["trail_share_aft"]))
    d_tree = horizon_km(H_TREES_KM)
    vis = {f"cloud_top_{h:g}_km": horizon_km(h) for h in CLOUD_TOPS_KM}
    rows = []
    for r in res.itertuples():
        hull = meta.loc[r.site_id, "hull_km2"]
        rad = np.sqrt(hull / np.pi) if np.isfinite(hull) else 0.0
        a_tree = np.pi * (d_tree + rad) ** 2
        ratio = {}
        for name, d in [("published_50km", PUBLISHED_ATOLL_CLOUD_KM), ("geometric_1km_top", vis["cloud_top_1_km"])]:
            ratio[name] = (np.pi * d**2 + 2 * d * TRAIL_LEN_KM) / a_tree
        rows.append(
            dict(
                site_id=r.site_id,
                atoll=meta.loc[r.site_id, "atoll"],
                country=meta.loc[r.site_id, "country"],
                lon=meta.loc[r.site_id, "lon"],
                lat=meta.loc[r.site_id, "lat"],
                land_km2=meta.loc[r.site_id, "land_km2"],
                TI=r.TI,
                trail_share_aft=r.trail_share_aft,
                extra_trail_share=r.trail_share_aft - g_med,
                area_ratio_published=ratio["published_50km"],
                area_ratio_geometric_1km=ratio["geometric_1km_top"],
            )
        )
    return dict(
        ghost_median_trail_share_aft=g_med,
        tree_range_km=d_tree,
        cloud_range_km=vis,
        published_atoll_cloud_range_km=PUBLISHED_ATOLL_CLOUD_KM,
        trail_makers=rows,
        note="exploratory; cloud tops assumed (trade-inversion base 0.5-2 km), geometric horizon without refraction is an upper bound; published accounts give about 50 km for clouds over small atolls",
    )


def years_label(years):
    ys = sorted((int(y) for y in years))
    if not ys:
        return "all years"
    runs, start = ([], ys[0])
    for a_, b_ in zip(ys, ys[1:] + [None]):
        if b_ != a_ + 1:
            runs.append(str(start) if start == a_ else f"{start}-{str(a_)[2:]}")
            start = b_
    return " + ".join(runs)


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = (len(items), {}, 0.0)
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def confirmation(prev, res, prim, gh, p95, h1, h2_primary, df, meta, fetch):
    from scipy.stats import spearmanr

    tm = list(prev["primary"]["H1"]["trail_makers"])
    prev_rows = {r["site_id"]: r for r in prev["primary_atolls"]}
    cur = res.set_index("site_id")
    tested = [x for x in tm if x in cur.index and cur.loc[x, "n_aft"] >= MIN_AFT]
    c1 = h1_test([cur.loc[x, "TI"] for x in tested], p95)
    c1.update(
        trail_makers_tested=tested,
        above_p95=[x for x in tested if cur.loc[x, "TI"] > p95],
        not_tested=[x for x in tm if x not in tested],
        TI={x: float(cur.loc[x, "TI"]) for x in tested},
    )
    rho, p3 = spearmanr(np.log10(prim["land_km2"].to_numpy(float)), prim["TI"].to_numpy(float), alternative="greater")
    c3 = dict(n=int(len(prim)), spearman_rho=float(rho), p_value=float(p3))
    adj = holm({"C1": c1["p_value"], "C2": h1["p_value"], "C3": c3["p_value"]})
    rate = float(np.mean([prev_rows[x]["trail_share_aft"] for x in tm if x in prev_rows]))
    eff_tm = EFFECT_PP / (rate * (1 - rate))
    s5 = h2_sample(df, meta, fetch, tested + list(gh["site_id"]), window=AFT)
    c5 = h2_pooled(s5, eff_tm) if len(tested) else dict(error="no trail-maker has enough scenes")
    c5.update(trail_maker_rate_2022_23=rate, window="13-16 LST", trail_makers=tested)
    common = [x for x in prim["site_id"] if x in prev_rows]
    pers = None
    if len(common) > 3:
        r_, pp = spearmanr(
            [prev_rows[x]["TI"] for x in common], prim.set_index("site_id").loc[common, "TI"], alternative="greater"
        )
        pers = dict(spearman_rho=float(r_), p_value=float(pp), atolls=len(common))
    return dict(
        C1_trail_makers_again=c1,
        C2_existence=dict(h1, note="same as primary.H1 of this run"),
        C3_size=c3,
        holm_adjusted_C1_C3=adj,
        C4_H2_pooled_call=h2_primary.get("call"),
        C5_H2_trail_makers=c5,
        persistence_exploratory=pers,
    )


INK, INK2, MUTED, GRID, AXIS, SURF = ("#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb")
S1, S2, S3, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#e34948")
CLASS_COL = {"under 2 km2": S1, "2-10 km2": S2, "over 10 km2": S3, "ghosts": MUTED}


def km2(t):
    return str(t).replace("km2", "km²")


def _direct_labels(ax, ends, x, gap_frac=0.06):
    if not ends:
        return
    lo, hi = ax.get_ylim()
    gap = gap_frac * (hi - lo)
    ends = sorted(ends, key=lambda e: e[0])
    want = [e[0] for e in ends]
    for _ in range(50):
        moved = False
        for i in range(1, len(ends)):
            d = ends[i][0] - ends[i - 1][0]
            if d < gap - 1e-09:
                push = (gap - d) / 2
                ends[i - 1][0] -= push
                ends[i][0] += push
                moved = True
        if not moved:
            break
    shift = np.mean([e[0] - w for e, w in zip(ends, want)])
    for e in ends:
        e[0] -= shift if abs(shift) > 1e-09 else 0
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, t in ends:
        ax.text(x, y, t, color=INK2, fontsize=7, va="center")


def _ax_style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURF)


def _fig(w=7.0, h=4.2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    fig.patch.set_facecolor(SURF)
    return (fig, ax, plt)


def _land(ax, ne_dir, box):
    if not ne_dir or not os.path.isdir(ne_dir):
        return
    try:
        import geopandas as gpd, shapely

        for f in ["ne_10m_land", "ne_10m_minor_islands"]:
            g = gpd.read_file(os.path.join(ne_dir, f + ".shp")).clip(shapely.box(*box))
            if len(g):
                g.plot(ax=ax, color="#e9e8e2", edgecolor="#c3c2b7", lw=0.3, zorder=1)
    except Exception as e:
        print("land outline skipped:", e)


def fig_map(res, gh, meta, p95, path, ne_dir):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    fig, ax, plt = _fig(7.2, 6.4)
    _land(ax, ne_dir, (-180, -28, -125, 30))
    ax.scatter(
        meta.loc[gh["site_id"], "lon"],
        meta.loc[gh["site_id"], "lat"],
        s=6,
        color=MUTED,
        alpha=0.5,
        lw=0,
        label=f"ghost atolls ({len(gh)})",
        zorder=2,
    )
    cmap = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a99", "#c23434"])
    tested = res[res["n_aft"] >= MIN_AFT]
    untested = res[res["n_aft"] < MIN_AFT]
    lim = max(0.05, float(np.nanmax(np.abs(tested["TI"]))))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    if len(untested):
        ax.scatter(
            untested["lon"],
            untested["lat"],
            s=14,
            facecolors="none",
            edgecolors=INK2,
            linewidths=0.7,
            label=f"atolls with < {MIN_AFT} usable afternoon scenes ({len(untested)})",
            zorder=3,
        )
    for role, mk, lab in [
        ("primary", "o", "primary atolls (VZA ≤ 40°)"),
        ("robustness", "D", "VZA 40-60° (robustness)"),
    ]:
        r = tested[tested["role"] == role]
        if len(r):
            sc = ax.scatter(
                r["lon"],
                r["lat"],
                c=r["TI"],
                cmap=cmap,
                norm=norm,
                s=34,
                marker=mk,
                edgecolors=np.where(r["TI"] > p95, INK, "#ffffff"),
                linewidths=np.where(r["TI"] > p95, 1.2, 0.6),
                label=lab,
                zorder=3,
            )
    cb = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.01)
    cb.set_label("trail index TI (afternoon minus morning excess)", color=INK2, fontsize=8)
    cb.ax.axhline(p95, color=INK, lw=1)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    ax.set_xlim(-180, -125)
    ax.set_ylim(-28, 30)
    ax.set_aspect(1.0)
    ax.set_xlabel("longitude", color=INK2, fontsize=8)
    ax.set_ylabel("latitude", color=INK2, fontsize=8)
    ax.set_title(
        f"Trail index across the GOES-West atolls, {YEARS_LABEL} (dark ring: above the ghost 95th percentile)",
        loc="left",
        fontsize=9,
        color=INK,
    )
    _ax_style(ax)
    ax.grid(color=GRID, lw=0.4)
    ax.legend(loc="lower left", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_bermuda(results_dir, path):
    p = os.path.join(results_dir, "bermuda_by_hour.csv")
    if not os.path.exists(p):
        return None
    h = pd.read_csv(p)
    hour = h.iloc[:, 0].to_numpy(float)
    fig, ax, plt = _fig(6.4, 3.6)
    ax.plot(
        hour + 0.5,
        100 * h["CT"],
        color=S1,
        lw=2,
        marker="o",
        ms=4,
        label="this pipeline (Johnston classifier)",
        zorder=3,
    )
    for a, b, ref in [(6, 9, 0.24), (13, 16, 0.36)]:
        ax.fill_between([a, b], 100 * (ref - 0.05), 100 * (ref + 0.05), color=MUTED, alpha=0.15, lw=0, zorder=1)
        ax.plot([a, b], [100 * ref] * 2, color=INK2, lw=1, ls="--", zorder=2)
    ax.text(16.1, 36, "Johnston et al. (2018)\n±5 points = pass band", fontsize=7, color=INK2, va="center")
    q = os.path.join(results_dir, "bermuda_diagnostics.csv")
    if os.path.exists(q):
        d = pd.read_csv(q)
        rev = d[d["variant"] == "wind reversed"]
        for r in rev.itertuples():
            a, b = (6, 9) if r.window.startswith("morning") else (13, 16)
            ax.plot([a, b], [100 * r.CT] * 2, color=S2, lw=2, zorder=3)
        ax.plot([], [], color=S2, lw=2, label="same, with the wind reversed (window mean)")
    ax.set_xlim(5.5, 19)
    ax.set_ylim(0, None)
    ax.set_xlabel("local solar time (h)", color=INK2, fontsize=8)
    ax.set_ylabel("cloud-trail scenes (%)", color=INK2, fontsize=8)
    ax.set_title(
        "Bermuda, May-October 2018-2024: share of scenes with a cloud trail", loc="left", fontsize=9, color=INK
    )
    _ax_style(ax)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)
    return path


def fig_profile(prof, path):
    fig, ax, plt = _fig(6.4, 3.8)
    xs = np.array([BOX_X[b] for b in "UNM"])
    ends = []
    for k, (cls, v) in enumerate(prof.items()):
        col = CLASS_COL.get(cls, MUTED)
        m = np.array([v[b]["mean"] for b in "UNM"])
        lo = np.array([v[b]["lo"] for b in "UNM"])
        hi = np.array([v[b]["hi"] for b in "UNM"])
        off = (k - (len(prof) - 1) / 2) * 1.2
        ax.errorbar(
            xs + off,
            100 * m,
            yerr=[100 * (m - lo), 100 * (hi - m)],
            color=col,
            lw=2,
            marker="o",
            ms=5,
            capsize=0,
            elinewidth=1.2,
            zorder=3,
            label=f"{km2(cls)} (n={v['sites']})",
        )
        ends.append([100 * m[-1], km2(cls)])
    _direct_labels(ax, ends, xs[-1] + 4)
    ax.axhline(0, color=AXIS, lw=1)
    ax.axvspan(-30, -10, color="#f0efec", zorder=0)
    ax.axvspan(0, 50, color="#f5f4f0", zorder=0)
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.text(-20, ax.get_ylim()[1], "upwind box", ha="center", va="top", fontsize=7, color=INK2)
    ax.text(25, ax.get_ylim()[1], "near + mid boxes", ha="center", va="top", fontsize=7, color=INK2)
    ax.set_xlim(-32, 62)
    ax.set_xlabel("distance along the wind from the land edge (km)", color=INK2, fontsize=8)
    ax.set_ylabel("cloud fraction, afternoon minus morning (points)", color=INK2, fontsize=8)
    ax.set_title("Downwind cloud profile by atoll land area, vs empty-ocean ghosts", loc="left", fontsize=9, color=INK)
    _ax_style(ax)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_ti_area(prim, gh, p95, thr, path):
    fig, ax, plt = _fig(6.4, 4.0)
    ax.axhspan(float(np.nanpercentile(gh["TI"], 5)), p95, color="#f0efec", zorder=0, lw=0)
    ax.axhline(p95, color=INK2, lw=1, ls="--")
    ax.text(0.32, p95, "ghost 95th percentile", va="bottom", fontsize=7, color=INK2)
    ax.axhline(0, color=AXIS, lw=0.8)
    above = prim["TI"] > p95
    ax.errorbar(
        prim["land_km2"],
        prim["TI"],
        yerr=[prim["TI"] - prim["lo"], prim["hi"] - prim["TI"]],
        fmt="none",
        ecolor="#b7b6b0",
        elinewidth=0.8,
        zorder=2,
    )
    ax.scatter(
        prim.loc[~above, "land_km2"],
        prim.loc[~above, "TI"],
        s=22,
        color="#ffffff",
        edgecolors=S1,
        lw=1.2,
        zorder=3,
        label="atoll, not above the ghosts",
    )
    ax.scatter(
        prim.loc[above, "land_km2"],
        prim.loc[above, "TI"],
        s=26,
        color=S1,
        edgecolors="#ffffff",
        lw=0.6,
        zorder=4,
        label="atoll above the ghost 95th percentile",
    )
    xx = np.logspace(np.log10(0.3), np.log10(max(30, prim["land_km2"].max() * 1.1)), 200)
    if thr.get("best_model") == "segmented":
        yy = thr["c0"] + thr["c1"] * np.maximum(0, np.log10(xx) - np.log10(thr["A_star_km2"]))
        ax.plot(
            xx,
            yy,
            color=S2,
            lw=2,
            zorder=5,
            label=f"segmented fit, A* = {thr['A_star_km2']:.1f} km² (shading: 95% interval)",
        )
        lo, hi = thr["A_star_ci_km2"]
        ax.axvspan(lo, hi, color=S2, alpha=0.08, lw=0, zorder=0)
    else:
        b = thr["linear_coef"] if thr.get("best_model") == "linear" else [float(np.mean(prim["TI"])), 0.0]
        ax.plot(
            xx, b[0] + b[1] * np.log10(xx), color=S2, lw=2, zorder=5, label=f"best fit by AIC: {thr.get('best_model')}"
        )
    ax.set_xscale("log")
    ax.set_xlabel("atoll land area (km², log scale)", color=INK2, fontsize=8)
    ax.set_ylabel("trail index TI", color=INK2, fontsize=8)
    ax.set_title("Trail index against land area (bars: 95% day-bootstrap intervals)", loc="left", fontsize=9, color=INK)
    _ax_style(ax)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_h2(h2, path):
    fig, ax, plt = _fig(6.4, 3.6)
    rows = [
        ("theta, ghosts (box artifact)", h2["primary"]["theta_ghost_artifact"], MUTED),
        ("theta, atolls", h2["primary"]["theta_atoll"], S1),
        ("dtheta = atolls - ghosts (H2)", h2["primary"]["dtheta"], INK),
    ]
    for lab, key in [("dtheta, afternoon only", "afternoon_only"), ("dtheta, morning only (placebo)", "morning_only")]:
        v = h2.get("exploratory", {}).get(key, {})
        if "dtheta" in v:
            rows.append((lab, v["dtheta"], S2))
    eff = h2["primary"]["planned_effect_logit"]
    for i, (lab, v, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([v["lo"], v["hi"]], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(v["est"], y, "o", color=col, ms=6, mec="#ffffff", mew=1)
    ax.axvline(0, color=INK2, lw=1, ls="--", label="total heating predicts 0")
    ax.axvline(eff, color=S2, lw=1, ls=":", label=f"planned per-parcel effect ({eff:.2f})")
    ax.legend(loc="best", fontsize=7, frameon=True, facecolor=SURF, edgecolor=GRID)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8, color=INK2)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("logit change per doubling of fetch (95% interval, clustered by date)", color=INK2, fontsize=8)
    ax.set_title(
        f"H2, fetch effect in the pooled atoll + ghost model\nCall: {h2['primary']['call']}",
        loc="left",
        fontsize=9,
        color=INK,
    )
    _ax_style(ax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_h3(h3, path, ne_dir):
    rows = [r for r in h3["trail_makers"] if r["country"] == "French Polynesia"]
    if not rows:
        return None
    fig, ax, plt = _fig(6.8, 5.0)
    lons, lats = ([r["lon"] for r in rows], [r["lat"] for r in rows])
    box = (min(lons) - 3, min(lats) - 2.5, max(lons) + 3, max(lats) + 2.5)
    _land(ax, ne_dir, box)
    t = np.linspace(0, 2 * np.pi, 180)
    geo = h3["cloud_range_km"]["cloud_top_1_km"]
    for r in rows:
        kx = 111.32 * np.cos(np.radians(r["lat"]))
        for d, col, ls, lw in [
            (geo, MUTED, ":", 0.8),
            (h3["published_atoll_cloud_range_km"], S1, "-", 1.2),
            (h3["tree_range_km"], S3, "-", 1.2),
        ]:
            ax.plot(r["lon"] + d / kx * np.cos(t), r["lat"] + d / 111.32 * np.sin(t), color=col, ls=ls, lw=lw, zorder=2)
        ax.scatter(r["lon"], r["lat"], s=4 + 1.5 * max(0.0, 100 * r["extra_trail_share"]), color=INK, lw=0, zorder=3)
    placed = []
    for r in sorted(rows, key=lambda q: -q["extra_trail_share"]):
        off = h3["tree_range_km"] / 111.32 + 0.05
        for ly, va in [(r["lat"] + off, "bottom"), (r["lat"] - off, "top")]:
            yc = ly + (0.15 if va == "bottom" else -0.15)
            if all((abs(r["lon"] - px) > 1.6 or abs(yc - py) > 0.5 for px, py in placed)):
                ax.text(
                    r["lon"],
                    ly,
                    f"{r['atoll']} +{100 * r['extra_trail_share']:.0f}",
                    ha="center",
                    va=va,
                    fontsize=6,
                    color=INK,
                    zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none", alpha=0.85),
                )
                placed.append((r["lon"], yc))
                break
    ax.plot([], [], color=S3, lw=1.2, label=f"trees (25 m) visible: {h3['tree_range_km']:.1f} km")
    ax.plot(
        [],
        [],
        color=S1,
        lw=1.2,
        label=f"atoll clouds in published accounts: {h3['published_atoll_cloud_range_km']:.0f} km",
    )
    ax.plot([], [], color=MUTED, lw=0.8, ls=":", label=f"geometric limit, 1 km cloud top: {geo:.0f} km")
    ax.scatter([], [], s=4 + 1.5 * 20, color=INK, lw=0, label="dot size: extra afternoon trail share (20 points shown)")
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_aspect(1 / np.cos(np.radians(np.mean(lats))))
    ax.set_xlabel("longitude", color=INK2, fontsize=8)
    ax.set_ylabel("latitude", color=INK2, fontsize=8)
    ax.set_title(
        "Exploratory: how far a trail-maker's cloud could be seen\n(label: extra afternoon trail share vs ghosts, percentage points)",
        loc="left",
        fontsize=8,
        color=INK,
    )
    _ax_style(ax)
    ax.grid(color=GRID, lw=0.4)
    ax.legend(loc="lower left", fontsize=7, frameon=True, facecolor=SURF, edgecolor=GRID)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ["tables", "scenes", "sites", "calibration", "data", "results", "out"]:
        ap.add_argument(x)
    ap.add_argument("--years", default="2022,2023")
    ap.add_argument("--ne-dir", default="")
    ap.add_argument("--rerun-reason", default="")
    ap.add_argument("--confirm-from", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--n-boot-site", type=int, default=N_BOOT_SITE)
    ap.add_argument("--n-boot-astar", type=int, default=N_BOOT_ASTAR)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res_path = os.path.join(a.out, "phaseE_results.json")
    runs = []
    if os.path.exists(res_path):
        old = json.load(open(res_path))
        if not a.rerun_reason:
            raise SystemExit(
                f"""{res_path} exists (run {old.get('run_at_utc')}). The primary tests run once. To run again, pass --rerun-reason "..."; it is logged."""
            )
        runs = old.get("runs", [])
    if not os.path.exists(a.calibration):
        raise SystemExit("calibration.json missing")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    runs.append(dict(run_at_utc=now, rerun_reason=a.rerun_reason or None))
    print("hashing inputs ...", flush=True)
    hashes = input_hashes(a)
    prev = None
    if a.confirm_from:
        prev = json.load(open(a.confirm_from))
        hashes["confirm_from"] = sha_file(a.confirm_from).hexdigest()
        if set(prev.get("years", [])) & set((int(y) for y in a.years.split(",") if y)):
            raise SystemExit("the replication years overlap the years of --confirm-from")
    cal = json.load(open(a.calibration))
    years = [int(y) for y in a.years.split(",")] if a.years else []
    global YEARS_LABEL
    YEARS_LABEL = years_label(years)
    rng = np.random.default_rng(SEED)
    print("loading scenes ...", flush=True)
    df, sites = ti.load_scenes(a.tables, a.scenes, a.sites, cal, a.years)
    meta = site_meta(sites.reset_index(), a.data)
    fetch = pd.read_csv(os.path.join(a.data, "atoll_fetch_by_direction.csv"))
    fetch = {(r.Atoll, int(r.wind_from_deg)): float(r.mean_fetch_m) for r in fetch.itertuples()}
    print("trail index per site ...", flush=True)
    res, gh, p95 = ti.site_results(df, sites, {"main", "pilot", "anchor", "ghost"}, MIN_AFT, a.n_boot_site)
    res = res.merge(
        meta[["lon", "lat", "vza", "land_km2", "country", "other_land_km"]],
        left_on="site_id",
        right_index=True,
        how="left",
    )
    atolls = meta[meta["kind"] != "ghost"]
    cand = atolls[atolls["vza"] <= VZA_PRIMARY]
    res["role"] = np.where(
        res["kind"] == "ghost", "ghost", np.where(res["vza"] <= VZA_PRIMARY, "primary", "robustness")
    )
    prim = res[(res["role"] == "primary") & (res["n_aft"] >= MIN_AFT)].copy()
    excluded = []
    for sid, r in cand.iterrows():
        row = res[res["site_id"] == sid]
        if row.empty:
            why = (
                "no scene can be used: other land lies in its boxes for all 36 wind directions"
                if r["blocked_all"] == True
                else "no table (no scenes were exported)"
            )
            excluded.append(dict(site_id=sid, kind=r["kind"], land_km2=r["land_km2"], n_aft=0, reason=why))
        elif int(row["n_aft"].iloc[0]) < MIN_AFT:
            rr = row.iloc[0]
            excluded.append(
                dict(
                    site_id=sid,
                    kind=r["kind"],
                    land_km2=r["land_km2"],
                    n_aft=int(rr["n_aft"]),
                    TI=rr["TI"],
                    reason=f"fewer than {MIN_AFT} kept afternoon scenes",
                )
            )
    print(
        f"ghost reference: {len(gh)} ghosts, p95 = {p95:.4f}; primary atolls tested: {len(prim)} of {len(cand)} (excluded {len(excluded)})",
        flush=True,
    )
    h1 = h1_test(prim["TI"], p95)
    h1["trail_makers"] = prim.loc[prim["TI"] > p95, "site_id"].tolist()
    fresh = prim[prim["kind"] == "main"]
    h1_fresh = h1_test(fresh["TI"], p95)
    print(
        f"H1: {h1['k']} of {h1['n']} above p95 (expected {h1['expected_by_chance']}), p = {h1['p_value']:.3g}; fresh atolls: {h1_fresh['k']} of {h1_fresh['n']}, p = {h1_fresh['p_value']:.3g}",
        flush=True,
    )
    thr = threshold_test(np.log10(prim["land_km2"].to_numpy(float)), prim["TI"].to_numpy(float), a.n_boot_astar, rng)
    print(
        f"A*: best model {thr['best_model']}; A* = {thr['A_star_km2']:.2f} km2 [{thr['A_star_ci_km2'][0]:.2f}, {thr['A_star_ci_km2'][1]:.2f}]; AIC {jsonable(thr['aic'])}",
        flush=True,
    )
    pil = df[df["keep"].to_numpy() & (df["kind"] == "pilot").to_numpy()]
    p0 = float(pil["flag"].mean()) if len(pil) else float(df.loc[df["keep"], "flag"].mean())
    eff = EFFECT_PP / (p0 * (1 - p0))
    h2_sites = list(prim["site_id"]) + list(gh["site_id"])
    s = h2_sample(df, meta, fetch, h2_sites)
    print(f"H2 sample: {len(s)} scenes, {s['site'].nunique()} sites; fitting ...", flush=True)
    h2 = dict(
        primary=h2_pooled(s, eff), pilot_trail_rate=p0, sample=dict(scenes=int(len(s)), windows="06-08 and 13-16 LST")
    )
    h2["secondary_atoll_only"] = h2_atoll_only(s)
    pr = h2["primary"]
    if "dtheta" in pr:
        print(
            f"H2: theta_g {pr['theta_ghost_artifact']['est']:.3f}; dtheta {pr['dtheta']['est']:.3f} [{pr['dtheta']['lo']:.3f}, {pr['dtheta']['hi']:.3f}] vs planned {eff:.3f} -> {pr['call']}",
            flush=True,
        )
    conf = None
    if prev is not None:
        conf = confirmation(prev, res, prim, gh, p95, h1, pr, df, meta, fetch)
        c1, c5 = (conf["C1_trail_makers_again"], conf["C5_H2_trail_makers"])
        print(
            f"C1: {c1['k']} of {c1['n']} phase E trail-makers above p95 again, p = {c1['p_value']:.3g}; C3: rho {conf['C3_size']['spearman_rho']:.2f}, p = {conf['C3_size']['p_value']:.3g}; Holm {jsonable(conf['holm_adjusted_C1_C3'])}",
            flush=True,
        )
        if "dtheta" in c5:
            print(
                f"C5: dtheta among trail-makers {c5['dtheta']['est']:.3f} [{c5['dtheta']['lo']:.3f}, {c5['dtheta']['hi']:.3f}] vs planned {c5['planned_effect_logit']:.3f} -> {c5['call']}",
                flush=True,
            )
    ex = {}
    for name, kw in [("afternoon_only", dict(window=AFT)), ("morning_only", dict(window=MOR))] + [
        (f"year_{y}", dict(years=[y])) for y in years
    ]:
        try:
            ss = h2_sample(df, meta, fetch, h2_sites, **kw)
            ex[name] = h2_pooled(ss, eff)
        except Exception as e:
            ex[name] = dict(error=str(e))
    h2["exploratory"] = ex
    rob = [
        dict(
            check="primary",
            n=h1["n"],
            k=h1["k"],
            p95=p95,
            p_value=h1["p_value"],
            A_star=thr["A_star_km2"],
            best_model=thr["best_model"],
            dtheta=pr.get("dtheta", {}).get("est"),
        )
    ]
    r1 = res[(res["role"] == "robustness") & (res["n_aft"] >= MIN_AFT)]
    t = h1_test(r1["TI"], p95)
    rob.append(
        dict(
            check="R1 atolls at VZA 40-60",
            n=t["n"],
            k=t["k"],
            p95=p95,
            p_value=t["p_value"],
            sites=r1["site_id"].tolist(),
        )
    )
    df2 = df[~((df["lst"] >= 13) & (df["lst"] < 14)).to_numpy()]
    res2, gh2, p95_2 = ti.site_results(df2, sites, {"main", "pilot", "anchor", "ghost"}, MIN_AFT, a.n_boot_site)
    res2 = res2.merge(meta[["vza", "land_km2"]], left_on="site_id", right_index=True)
    pr2 = res2[(res2["kind"] != "ghost") & (res2["vza"] <= VZA_PRIMARY) & (res2["n_aft"] >= MIN_AFT)]
    t = h1_test(pr2["TI"], p95_2)
    f2 = fit_threshold(np.log10(pr2["land_km2"].to_numpy(float)), pr2["TI"].to_numpy(float)) if len(pr2) > 4 else {}
    rob.append(
        dict(
            check="R2 afternoon window 14-16 LST",
            n=t["n"],
            k=t["k"],
            p95=p95_2,
            p_value=t["p_value"],
            A_star=f2.get("A_star_km2"),
            best_model=f2.get("best_model"),
        )
    )
    iso = prim[prim["other_land_km"] >= ISOLATION_KM]
    if prim["other_land_km"].notna().any():
        t = h1_test(iso["TI"], p95)
        f3 = fit_threshold(np.log10(iso["land_km2"].to_numpy(float)), iso["TI"].to_numpy(float)) if len(iso) > 4 else {}
        rob.append(
            dict(
                check=f"R3 atolls >= {ISOLATION_KM:.0f} km from other land",
                n=t["n"],
                k=t["k"],
                p95=p95,
                p_value=t["p_value"],
                A_star=f3.get("A_star_km2"),
                best_model=f3.get("best_model"),
            )
        )
    per_year = {}
    for y in years:
        dy = df[(pd.to_datetime(df["time_ms"], unit="ms", utc=True).dt.year == y).to_numpy()]
        ry, gy, py = ti.site_results(dy, sites, {"main", "pilot", "anchor", "ghost"}, MIN_AFT_YEAR, a.n_boot_site)
        ry = ry.merge(meta[["vza"]], left_on="site_id", right_index=True)
        pry = ry[(ry["kind"] != "ghost") & (ry["vza"] <= VZA_PRIMARY) & (ry["n_aft"] >= MIN_AFT_YEAR)]
        t = h1_test(pry["TI"], py)
        per_year[y] = pry.set_index("site_id")["TI"]
        rob.append(
            dict(
                check=f"R4 year {y} only (>= {MIN_AFT_YEAR} afternoon scenes)",
                n=t["n"],
                k=t["k"],
                p95=py,
                p_value=t["p_value"],
                dtheta=ex.get(f"year_{y}", {}).get("dtheta", {}).get("est"),
            )
        )
    year_corr = None
    if len(per_year) == 2:
        from scipy.stats import spearmanr

        y1, y2 = list(per_year.values())
        both = y1.index.intersection(y2.index)
        if len(both) > 3:
            rho, pv = spearmanr(y1[both], y2[both])
            year_corr = dict(spearman_rho=float(rho), p_value=float(pv), atolls=int(len(both)))
    par = {"afternoon": parallax(df, meta, AFT), "morning": parallax(df, meta, MOR)}
    g40 = gh[gh["site_id"].map(meta["vza"]) <= VZA_PRIMARY]
    p95_6 = float(np.nanpercentile(g40["TI"], 95)) if len(g40) else np.nan
    t = h1_test(prim["TI"], p95_6)
    rob.append(
        dict(
            check="R6 ghost reference at VZA <= 40",
            n=t["n"],
            k=t["k"],
            p95=p95_6,
            p_value=t["p_value"],
            ghosts=int(len(g40)),
        )
    )
    rob.append(
        dict(
            check="R7 fresh atolls only (secondary H1)",
            n=h1_fresh["n"],
            k=h1_fresh["k"],
            p95=p95,
            p_value=h1_fresh["p_value"],
        )
    )
    by_class = {
        c: prim.loc[(prim["land_km2"] >= lo) & (prim["land_km2"] < hi), "site_id"].tolist()
        for c, lo, hi in SIZE_CLASSES
    }
    by_class["ghosts"] = gh["site_id"].tolist()
    prof = downwind_profile(df, meta, by_class, 1000, rng)
    h3 = h3_lite(prim[prim["TI"] > p95], meta, gh)
    figs = {}
    fp = lambda n: os.path.join(a.out, n)
    fig_map(res[res["kind"] != "ghost"], gh, meta, p95, fp("fig1_sample_map.png"), a.ne_dir)
    figs["sample_map"] = fp("fig1_sample_map.png")
    if fig_bermuda(a.results, fp("fig2_bermuda_diurnal.png")):
        figs["bermuda"] = fp("fig2_bermuda_diurnal.png")
    fig_profile(prof, fp("fig3_downwind_profile.png"))
    figs["profile"] = fp("fig3_downwind_profile.png")
    fig_ti_area(prim, gh, p95, thr, fp("fig4_TI_vs_area.png"))
    figs["ti_vs_area"] = fp("fig4_TI_vs_area.png")
    if "dtheta" in pr:
        fig_h2(h2, fp("fig5_H2.png"))
        figs["h2"] = fp("fig5_H2.png")
    if fig_h3(h3, fp("fig6_H3lite_ranges.png"), a.ne_dir):
        figs["h3lite"] = fp("fig6_H3lite_ranges.png")
    res.round(5).to_csv(fp("site_TI.csv"), index=False)
    pd.DataFrame(rob).to_csv(fp("robustness.csv"), index=False)
    out = dict(
        phase="E" if prev is None else "replication",
        label=a.label or None,
        years_label=YEARS_LABEL,
        run_at_utc=now,
        runs=runs,
        years=years,
        input_sha256=hashes,
        calibration=cal,
        confirmation=conf,
        sets=dict(
            primary_candidates=int(len(cand)),
            primary_tested=int(len(prim)),
            excluded=excluded,
            fresh_tested=int(len(fresh)),
            robustness_atolls=int((res["role"] == "robustness").sum()),
            ghost_reference=int(len(gh)),
            ghost_p95=p95,
            ghost_median=float(np.nanmedian(gh["TI"])),
        ),
        primary=dict(H1=h1, H1_fresh_secondary=h1_fresh, A_star=thr, H2=h2),
        exploratory=dict(
            robustness=rob, ti_correlation_2022_vs_2023=year_corr, parallax=par, downwind_profile=prof, h3_lite=h3
        ),
        figures=figs,
        primary_atolls=prim[
            ["site_id", "kind", "land_km2", "TI", "lo", "hi", "n_aft", "n_mor", "trail_share_aft", "ghost_rank_pct"]
        ]
        .round(4)
        .to_dict("records"),
    )
    with open(res_path, "w") as f:
        json.dump(jsonable(out), f, indent=1)
    print("\nwrote", res_path, "and", len(figs), "figures", flush=True)
    return out


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()
