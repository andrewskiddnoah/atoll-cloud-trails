import os, sys, json, argparse, importlib.util, warnings
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloudtrail_index as ci
import goes_export as ge

spec = importlib.util.spec_from_file_location("ti08", os.path.join(HERE, "08_trail_index.py"))
ti = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ti)
EFFECT_PP = 0.06
FULL_START, FULL_END = ("2019-02-12", "2025-12-31")
SEED = 20261119
WINDOWS = ((6.0, 8.0), (13.0, 16.0))
GLINT_MIN = 28.0


def same_day_correlation(site, day, flag):
    d = pd.DataFrame(dict(site=site, day=day, y=np.asarray(flag, float)))
    num = den = 0.0
    for _, g in d.groupby("site"):
        p = g["y"].mean()
        if p <= 0 or p >= 1:
            continue
        agg = g.groupby("day")["y"].agg(["sum", "count"])
        agg = agg[agg["count"] >= 2]
        pairs = (agg["count"] * (agg["count"] - 1)).sum()
        if pairs == 0:
            continue
        exy = (agg["sum"] * (agg["sum"] - 1)).sum() / pairs
        num += pairs * (exy - p * p) / (p * (1 - p))
        den += pairs
    return num / den if den else 0.0


def pilot_noise(df, years):
    k = df[df["keep"] & (df["kind"] == "pilot")]
    per = k.groupby("site_id").agg(scenes=("flag", "size"), days=("date", "nunique"), rate=("flag", "mean"))
    rate = per["rate"].clip(0.01, 0.99)
    lg = np.log(rate / (1 - rate))
    return dict(
        p0=float(k["flag"].mean()),
        logit_mean=float(lg.mean()),
        logit_sd=float(lg.std(ddof=1)),
        kept_per_year=float(per["scenes"].median() / years),
        days_per_year=float(per["days"].median() / years),
        scenes_per_day=float((per["scenes"] / per["days"]).median()),
        same_day_r=float(same_day_correlation(k["site_id"], k["date"], k["flag"])),
        sites=int(len(per)),
    )


def build_sample(data_dir, sites_csv, era5_dir, noise, rng, max_atolls=None):
    ato = pd.read_csv(os.path.join(data_dir, "atolls_cloudtrail.csv"))
    fetch = pd.read_csv(os.path.join(data_dir, "atoll_fetch_by_direction.csv"))
    frames = pd.read_csv(os.path.join(data_dir, "atoll_box_frames.csv")).groupby("Atoll")[["lon0", "lat0"]].first()
    main = ato[
        (ato["best_satellite"] == "goes_west")
        & (ato["best_vza_deg"] <= 60)
        & ato["Atoll"].isin(fetch["Atoll"])
        & ato["Atoll"].isin(frames.index)
    ]["Atoll"].tolist()
    if max_atolls:
        main = main[:max_atolls]
    sites = pd.read_csv(sites_csv)
    has = np.array([os.path.exists(os.path.join(era5_dir, f"{x}.parquet")) for x in sites["site_id"]])
    sites = sites[has & (sites["kind"] != "control").to_numpy()]
    sl, sb = (np.radians(sites["lon"].to_numpy()), np.radians(sites["lat"].to_numpy()))
    years = (pd.Timestamp(FULL_END) - pd.Timestamp(FULL_START)).days / 365.25
    n_days = max(1, int(round(noise["days_per_year"] * years)))
    m = max(1, int(round(noise["scenes_per_day"])))
    era_cache, rows = ({}, [])
    for a in main:
        lon0, lat0 = (frames.loc[a, "lon0"], frames.loc[a, "lat0"])
        lo, la = (np.radians(lon0), np.radians(lat0))
        d = np.arccos(np.clip(np.sin(la) * np.sin(sb) + np.cos(la) * np.cos(sb) * np.cos(sl - lo), -1, 1))
        sid = sites["site_id"].iloc[int(np.argmin(d))]
        if sid not in era_cache:
            e = pd.read_parquet(os.path.join(era5_dir, f"{sid}.parquet"))
            e["time_utc"] = pd.to_datetime(e["time_utc"], utc=True)
            era_cache[sid] = e[
                (e["time_utc"] >= FULL_START) & (e["time_utc"] <= FULL_END + " 23:00") & e["wind_ok"].astype(bool)
            ]
        e = era_cache[sid]
        t = pd.DatetimeIndex(e["time_utc"])
        lst = ci.local_solar_hour(t, lon0)
        ok = np.zeros(len(e), bool)
        for w0, w1 in WINDOWS:
            ok |= (lst >= w0) & (lst < w1)
        sat_lon = np.where(t < pd.Timestamp(ge.WEST_SWITCH, tz="UTC"), ge.SAT_LON["goes17"], ge.SAT_LON["goes18"])
        g = np.empty(len(t))
        for sl_ in np.unique(sat_lon):
            mm = sat_lon == sl_
            g[mm] = np.ravel(ci.glint_angle(t[mm], np.array(lon0), np.array(lat0), float(sl_)))
        ok &= g >= GLINT_MIN
        e = e[ok].assign(lst=lst[ok])
        e = e.assign(
            date=(pd.DatetimeIndex(e["time_utc"]) + pd.to_timedelta(lon0 / 15.0, unit="h")).strftime("%Y-%m-%d")
        )
        days = e["date"].unique()
        pick = rng.choice(days, size=min(n_days, len(days)), replace=False)
        e = e[e["date"].isin(pick)]
        e = e.sample(frac=1.0, random_state=int(rng.integers(1000000000.0))).groupby("date").head(m)
        fa = fetch[fetch["Atoll"] == a].set_index("wind_from_deg")
        d10 = (np.round(e["dir_from"].to_numpy() / 10) * 10 % 360).astype(int)
        L = np.clip(fa["mean_fetch_m"].reindex(d10).to_numpy(), 50, None)
        W = np.clip(fa["crosswind_width_m"].reindex(d10).to_numpy(), 50, None)
        rows.append(
            pd.DataFrame(
                dict(
                    atoll=a,
                    date=e["date"].to_numpy(),
                    hour=np.floor(e["lst"]).astype(int).to_numpy(),
                    month=pd.DatetimeIndex(e["time_utc"]).month.to_numpy(),
                    L=L,
                    W=W,
                    U=e["speed"].to_numpy(),
                    LCL=e["lcl_m"].to_numpy() / 1000.0,
                )
            )
        )
    s = pd.concat(rows, ignore_index=True).dropna()
    s["l2L"] = np.log2(s["L"]) - s.groupby("atoll")["L"].transform(lambda x: np.log2(x).mean())
    s["l2W"] = np.log2(s["W"]) - s.groupby("atoll")["W"].transform(lambda x: np.log2(x).mean())
    s["lnU"] = np.log(s["U"])
    s["day_id"] = pd.factorize(s["atoll"] + "|" + s["date"])[0]
    s["date_id"] = pd.factorize(s["date"])[0]
    return (s, dict(atolls=len(main), years=round(years, 2), days_per_atoll=n_days, scenes_per_day=m))


def simulate_flags(s, alpha, sigma_day, theta, rng):
    at = pd.factorize(s["atoll"])[0]
    u = rng.normal(0, sigma_day, s["day_id"].max() + 1)[s["day_id"].to_numpy()] if sigma_day > 0 else 0.0
    eta = alpha[at] + theta * s["l2L"].to_numpy() + u
    return rng.random(len(s)) < 1 / (1 + np.exp(-eta))


def calibrate_noise(s, noise, rng):
    n_at = s["atoll"].nunique()
    best = None
    for sig in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        alpha = rng.normal(noise["logit_mean"], noise["logit_sd"], n_at)
        y = simulate_flags(s, alpha, sig, 0.0, rng)
        r = same_day_correlation(s["atoll"], s["date"], y)
        if best is None or abs(r - noise["same_day_r"]) < best[1]:
            best = (sig, abs(r - noise["same_day_r"]), r)
    sig = best[0]
    mu = noise["logit_mean"]
    for _ in range(4):
        y = simulate_flags(s, rng.normal(mu, noise["logit_sd"], n_at), sig, 0.0, rng)
        p = min(max(y.mean(), 0.001), 1 - 0.001)
        mu += np.log(noise["p0"] / (1 - noise["p0"])) - np.log(p / (1 - p))
    return (sig, mu, best[2])


def design(s):
    cont = [c for c in ["lnU", "LCL"] if s[c].std() > 1e-09]
    Xb = pd.concat(
        [
            pd.get_dummies(s["month"].astype(str), prefix="m", drop_first=True, dtype=float),
            pd.get_dummies(s["hour"].astype(str), prefix="h", drop_first=True, dtype=float),
            s[["l2L"] + cont],
        ],
        axis=1,
    )
    return dict(Xb=Xb.to_numpy(float), cols=list(Xb.columns), atoll=pd.factorize(s["atoll"])[0])


def fe_logit(y, atoll, Xb, groups, max_iter=100, tol=1e-10, full=False):
    from scipy.special import expit
    from scipy import sparse

    y = np.asarray(y, float)
    A = int(atoll.max()) + 1
    sy, na = (np.bincount(atoll, y, A), np.bincount(atoll, minlength=A))
    ok_a = (sy > 0) & (sy < na)
    rows = ok_a[atoll]
    remap = -np.ones(A, int)
    remap[ok_a] = np.arange(ok_a.sum())
    ai, X, y, g = (remap[atoll[rows]], Xb[rows], y[rows], groups[rows])
    A2, (N, k) = (int(ok_a.sum()), X.shape)
    M = sparse.csr_matrix((np.ones(N), (ai, np.arange(N))), shape=(A2, N))
    pa = np.bincount(ai, y, A2) / np.bincount(ai, minlength=A2)
    alpha, beta = (np.log(pa / (1 - pa)), np.zeros(k))

    def pieces(alpha, beta):
        p = expit(alpha[ai] + X @ beta)
        w, r = (p * (1 - p), y - p)
        D = np.bincount(ai, w, A2)
        Hab = M @ (X * w[:, None])
        S = (X * w[:, None]).T @ X - Hab.T @ (Hab / D[:, None])
        return (r, D, Hab, S)

    for it in range(max_iter):
        r, D, Hab, S = pieces(alpha, beta)
        ga, gb = (np.bincount(ai, r, A2), X.T @ r)
        db = np.linalg.solve(S, gb - Hab.T @ (ga / D))
        da = (ga - Hab @ db) / D
        alpha, beta = (alpha + da, beta + db)
        if max(np.abs(db).max(), np.abs(da).max()) < tol:
            break
    r, D, Hab, S = pieces(alpha, beta)
    Xt = X - (Hab / D[:, None])[ai]
    gi, G = (np.unique(g, return_inverse=True)[1], len(np.unique(g)))
    Ug = sparse.csr_matrix((np.ones(N), (gi, np.arange(N))), shape=(G, N)) @ (Xt * r[:, None])
    Sinv = np.linalg.inv(S)
    V = Sinv @ (Ug.T @ Ug) @ Sinv * (G / (G - 1)) * ((N - 1) / (N - A2 - k))
    if full:
        return (
            beta,
            np.sqrt(np.diag(V)),
            N,
            dict(
                V=V,
                sites_used=A2,
                sites_dropped=int(A - A2),
                clusters=G,
                iterations=it + 1,
                converged=bool(it + 1 < max_iter),
            ),
        )
    return (beta, np.sqrt(np.diag(V)), N)


def fit_once(X, y, groups):
    Xb = X["Xb"]
    beta, se, _ = fe_logit(np.asarray(y), X["atoll"], Xb, groups)
    j = X["cols"].index("l2L")
    return (float(beta[j]), float(beta[j] - 1.959964 * se[j]), float(beta[j] + 1.959964 * se[j]))


def fit_statsmodels(s, y):
    import statsmodels.api as sm

    cont = [c for c in ["lnU", "LCL"] if s[c].std() > 1e-09]
    Xd = pd.concat(
        [
            pd.get_dummies(s["atoll"].astype(str), dtype=float),
            pd.get_dummies(s["month"].astype(str), prefix="m", drop_first=True, dtype=float),
            pd.get_dummies(s["hour"].astype(str), prefix="h", drop_first=True, dtype=float),
            s[["l2L"] + cont],
        ],
        axis=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sm.GLM(np.asarray(y, float), Xd, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": s["date_id"].to_numpy()}
        )
    return (float(r.params["l2L"]), float(r.bse["l2L"]))


def power(s, noise, sigma, mu, effect_pp, sims, rng):
    eff = effect_pp / (noise["p0"] * (1 - noise["p0"]))
    n_at = s["atoll"].nunique()
    X, groups = (design(s), s["date_id"].to_numpy())
    out = {}
    for name, theta in {"PP_per_parcel": eff, "TH_total_heating": 0.0}.items():
        detect = rule_out = 0
        est, half = ([], [])
        import time

        t0 = time.time()
        for k in range(sims):
            if k and k % 20 == 0:
                el = time.time() - t0
                print(
                    f"    {name}: {k}/{sims} runs, {el / 60:.1f} min so far, about {el / k * (sims - k) / 60:.1f} min left",
                    flush=True,
                )
            y = simulate_flags(s, rng.normal(mu, noise["logit_sd"], n_at), sigma, theta, rng)
            b, lo, hi = fit_once(X, y, groups)
            detect += int(lo > 0 or hi < 0)
            rule_out += int(hi < eff)
            est.append(b)
            half.append((hi - lo) / 2)
        pw = (detect if theta else rule_out) / sims
        out[name] = dict(
            power=round(pw, 3),
            mc_se=round(float(np.sqrt(pw * (1 - pw) / sims)), 3),
            true_theta=round(theta, 4),
            pp_effect_theta=round(eff, 4),
            mean_estimate=round(float(np.mean(est)), 4),
            median_ci_halfwidth=round(float(np.median(half)), 4),
            interval_excludes_0=round(detect / sims, 3),
        )
        what = "interval excludes 0" if theta else "upper bound below the PP effect"
        print(
            f"  {name}: power {pw:.2f} (+/- {out[name]['mc_se']:.2f}) [{what}]; median CI half-width {np.median(half):.3f} vs PP effect {eff:.3f}",
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    for x in ["tables", "scenes", "sites", "calibration", "data", "era5", "out"]:
        ap.add_argument(x)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--years", default="2022,2023")
    ap.add_argument("--min-aft", type=int, default=ti.MIN_AFT)
    ap.add_argument("--effect", type=float, default=EFFECT_PP)
    ap.add_argument("--max-atolls", type=int, default=None)
    a = ap.parse_args()
    if not os.path.exists(a.calibration):
        raise SystemExit("calibration.json missing")
    cal = json.load(open(a.calibration))
    rng = np.random.default_rng(SEED)
    df, sites = ti.load_scenes(a.tables, a.scenes, a.sites, cal, a.years)
    years = len(a.years.split(",")) if a.years else 1
    res, gh, p95 = ti.site_results(df, sites, {"pilot", "anchor", "ghost"}, a.min_aft)
    pilot = res[res["kind"] == "pilot"].sort_values("TI", ascending=False)
    above = pilot[pilot["TI"] > p95]
    os.makedirs(a.out, exist_ok=True)
    res[res["kind"] != "ghost"].round(4).to_csv(os.path.join(a.out, "pilot_and_anchor_TI.csv"), index=False)
    print(
        pilot[["site_id", "TI", "lo", "hi", "n_aft", "n_mor", "obscured_share", "trail_share_aft", "ghost_rank_pct"]]
        .round(3)
        .to_string(index=False)
    )
    print(f"\nghost 95th percentile {p95:.4f} ({len(gh)} ghosts); non-anchor pilot atolls above it: {len(above)}")
    noise = pilot_noise(df, years)
    print("pilot noise:", {k: round(v, 3) if isinstance(v, float) else v for k, v in noise.items()}, flush=True)
    s, sample = build_sample(a.data, a.sites, a.era5, noise, rng, a.max_atolls)
    sigma, mu, r_sim = calibrate_noise(s, noise, rng)
    print(
        f"full sample: {sample}, {len(s)} scenes; day effect sd {sigma} (same-day r: pilot {noise['same_day_r']:.3f}, sim {r_sim:.3f})",
        flush=True,
    )
    pw = power(s, noise, sigma, mu, a.effect, a.sims, rng)
    gh_obsc = float(gh["obscured_share"].median()) if len(gh) else None
    result = dict(
        pilot=dict(
            ghost_TI_p95=p95,
            ghosts_used=int(len(gh)),
            pilot_atolls=int(len(pilot)),
            above_p95=int(len(above)),
            above=above[["site_id", "TI", "lo", "hi", "ghost_rank_pct"]].round(4).to_dict("records"),
            obscured_share_median=dict(ghosts=gh_obsc, pilot=float(pilot["obscured_share"].median())),
        ),
        noise=noise,
        sample=dict(**sample, scenes=int(len(s)), day_effect_sd=sigma, same_day_r_sim=round(r_sim, 3)),
        power=pw,
        effect_pp_per_doubling=a.effect,
        sims=a.sims,
        gate_D_passed=bool(
            len(above) >= 3 and pw["PP_per_parcel"]["power"] >= 0.8 and (pw["TH_total_heating"]["power"] >= 0.8)
        ),
    )
    with open(os.path.join(a.out, "phaseD.json"), "w") as f:
        json.dump(result, f, indent=1, default=float)
    print(
        "\nPhase D gate:",
        "PASS" if result["gate_D_passed"] else "FAIL",
        f"(pilot atolls above ghosts: {len(above)} of {len(pilot)}; power PP {pw['PP_per_parcel']['power']}, TH {pw['TH_total_heating']['power']})",
    )


if __name__ == "__main__":
    main()
