import argparse
import glob
import json
import os

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import shapefile
from pyproj import Transformer

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from cloudtrail_boxes import box_limits, land_frame, local_crs, rotate

plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 8,
        "axes.linewidth": 0.6,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.fontsize": 7,
        "savefig.dpi": 600,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)
MM = 1 / 25.4
DARK, MID, LIGHT, GHOST, INK, LANDC = "#0E5A55", "#3E9E95", "#7FC4BB", "#8E979C", "#22303A", "#B89B6A"
WARM = "#B5652B"
SIZE_CLASSES = [("under 2 km2", "< 2 km²", LIGHT), ("2-10 km2", "2–10 km²", MID), ("over 10 km2", "≥ 10 km²", DARK)]
GOES_WEST_LON = -137.0


def load_run(d):
    t = pd.read_csv(os.path.join(d, "site_TI.csv"))
    js = [p for p in glob.glob(os.path.join(d, "*.json")) if "primary" in json.load(open(p))]
    rep = json.load(open(js[0]))
    atolls = t[(t.role == "primary") & (t.kind != "ghost") & (t.n_aft >= 100)].copy()
    ghosts = t[(t.kind == "ghost") & (t.n_aft >= 100)].copy()
    return t, atolls, ghosts, rep


def vza_deg(lon, lat, sub_lon=GOES_WEST_LON):
    r_e, r_s = 6378.137, 42164.0
    lam, phi = np.radians(lon - sub_lon), np.radians(lat)
    cg = np.cos(phi) * np.cos(lam)
    d = np.sqrt(r_e**2 + r_s**2 - 2 * r_e * r_s * cg)
    return np.degrees(np.arcsin(np.clip(r_s * np.sqrt(1 - cg**2) / d, -1, 1)))


def land_rings(ne_dir, lon0, lon1, lat0, lat1):
    for name in ("ne_10m_land.shp", "ne_10m_minor_islands.shp"):
        r = shapefile.Reader(os.path.join(ne_dir, name))
        for shp in r.shapes():
            pts = np.asarray(shp.points)
            if len(pts) == 0:
                continue
            parts = list(shp.parts) + [len(pts)]
            for i in range(len(parts) - 1):
                ring = pts[parts[i] : parts[i + 1]]
                if (
                    ring[:, 0].max() < lon0
                    or ring[:, 0].min() > lon1
                    or ring[:, 1].max() < lat0
                    or ring[:, 1].min() > lat1
                ):
                    continue
                yield ring


def figure1(runs, geo_dir, ne_dir, out):
    t_e, a_e, _, _ = runs[0]
    t_r, a_r, _, _ = runs[1]
    sites = pd.read_csv(os.path.join(geo_dir, "sites.csv"))
    ghosts = pd.read_csv(os.path.join(geo_dir, "ghost_atolls.csv"))
    robust = set(t_e.loc[t_e.role == "robustness", "site_id"])
    prim = sites[sites.kind.isin(["main", "pilot", "anchor"]) & ~sites.site_id.isin(robust)].copy()
    makers = set(a_e.loc[a_e.above_ghost_p95, "site_id"]) | set(a_r.loc[a_r.above_ghost_p95, "site_id"])
    tested = set(a_e.site_id) | set(a_r.site_id)

    fig = plt.figure(figsize=(190 * MM, 88 * MM))
    ax = fig.add_axes([0.06, 0.15, 0.53, 0.8])
    lon0, lon1, lat0, lat1 = -180, -128, -27, 12
    for ring in land_rings(ne_dir, lon0 - 2, lon1 + 2, lat0 - 2, lat1 + 2):
        ax.fill(ring[:, 0], ring[:, 1], color=LANDC, lw=0.3, ec=LANDC, zorder=1)
    gl, gt = np.meshgrid(np.linspace(lon0, lon1, 300), np.linspace(lat0, lat1, 200))
    cs = ax.contour(gl, gt, vza_deg(gl, gt), levels=[40], colors=INK, linewidths=0.6, linestyles="--", zorder=2)
    ax.clabel(cs, fmt="VZA 40°", fontsize=6, inline=True, manual=[(-171, 4)])
    ax.scatter(ghosts.lon, ghosts.lat, s=5, marker="x", c=GHOST, lw=0.5, zorder=3, label="Ghost site (300)")
    p_t = prim[prim.site_id.isin(tested)]
    p_u = prim[~prim.site_id.isin(tested)]
    p_m = p_t[p_t.site_id.isin(makers)]
    p_n = p_t[~p_t.site_id.isin(makers)]
    ax.scatter(
        p_u.lon,
        p_u.lat,
        s=6,
        facecolor="white",
        edgecolor=GHOST,
        lw=0.6,
        zorder=4,
        label=f"Atoll, not tested ({len(p_u)})",
    )
    ax.scatter(
        p_n.lon, p_n.lat, s=16, facecolor="white", edgecolor=MID, lw=0.8, zorder=5, label=f"Atoll, tested ({len(p_n)})"
    )
    ax.scatter(
        p_m.lon,
        p_m.lat,
        s=18,
        facecolor=DARK,
        edgecolor=DARK,
        lw=0.6,
        zorder=6,
        label=f"Trail-maker in ≥1 sample ({len(p_m)})",
    )
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect("equal")
    ax.set_xticks(range(-180, -129, 10))
    ax.set_xticklabels(["180°"] + [f"{abs(x)}°W" for x in range(-170, -129, 10)])
    ax.set_yticks(range(-25, 11, 5))
    ax.set_yticklabels([f"{abs(y)}°{'S' if y < 0 else ('N' if y > 0 else '')}" for y in range(-25, 11, 5)])
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False, handletextpad=0.2, columnspacing=1.0
    )
    fig.text(0.01, 0.95, "a", fontsize=9, fontweight="bold")
    for name, dx, dy in (("Kiritimati", 1.2, 0.6), ("Tabuaeran", 1.2, 0.4), ("Jarvis", 1.2, -1.0)):
        r = prim[prim.atoll == name]
        if len(r):
            ax.annotate(
                name,
                (r.lon.iloc[0], r.lat.iloc[0]),
                xytext=(r.lon.iloc[0] + dx, r.lat.iloc[0] + dy),
                fontsize=6,
                color=INK,
            )
    ax.text(-146.5, -24.6, "Tuamotus", fontsize=6.5, color=INK, style="italic", ha="center")

    bx = fig.add_axes([0.665, 0.25, 0.325, 0.62])
    wind = 130
    frames = pd.read_csv(os.path.join(geo_dir, "atoll_box_frames.csv"))
    fr = frames[(frames.Atoll == "Anaa") & (frames.wind_from_deg == wind)].iloc[0]
    g = gpd.read_file(os.path.join(geo_dir, "atoll_land_simplified.gpkg"))
    poly = g[g.Atoll == "Anaa"].geometry.iloc[0]
    tr = Transformer.from_crs("EPSG:4326", local_crs(fr.lon0, fr.lat0), always_xy=True)
    rings = []
    for p in getattr(poly, "geoms", [poly]):
        x, y = tr.transform(*np.asarray(p.exterior.coords).T)
        rings.append(np.c_[x, y])
    frame = land_frame(rings, wind)
    for k in ("x_up", "x_dn", "y_lo", "y_hi", "W"):
        assert abs(frame[k] - fr[k]) < 50, (k, frame[k], fr[k])
    boxes = box_limits(frame)
    for name, col in (("U", GHOST), ("N", DARK), ("M", MID)):
        a0, a1, c0, c1 = (v / 1000 for v in boxes[name])
        bx.add_patch(Rectangle((a0, c0), a1 - a0, c1 - c0, fc=col, alpha=0.13, ec=col, lw=0.8, zorder=1))
        bx.text((a0 + a1) / 2, c1 + 1.5, name, ha="center", va="bottom", fontsize=8, fontweight="bold", color=col)
    bx.add_patch(Circle((0, 0), 25, fill=False, ec=INK, lw=0.6, ls=(0, (2, 2)), zorder=2))
    bx.text(-19.5, -19.5, "C", fontsize=8, fontweight="bold", color=INK, ha="right")
    for r in rings:
        a, c = rotate(r[:, 0], r[:, 1], wind)
        bx.fill(a / 1000, c / 1000, color=LANDC, lw=0.4, ec="#8A6F45", zorder=3)
    bx.annotate("", xy=(-30, 22), xytext=(-46, 22), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK))
    bx.text(-38, 24, "wind", ha="center", fontsize=7, color=INK)
    bx.set_xlim(-50, 64)
    bx.set_ylim(-28, 30)
    bx.set_aspect("equal")
    bx.set_xlabel("Along-wind distance (km)")
    bx.set_ylabel("Crosswind distance (km)")
    bx.set_xticks(range(-40, 61, 20))
    fig.text(0.6, 0.95, "b", fontsize=9, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"Figure1.{ext}"))
    plt.close(fig)
    return len(prim), len(p_t), len(p_m)


def swarm_offsets(ax, y, dia_pt, x0):
    to_pt = ax.transData.transform
    ys = to_pt(np.c_[np.zeros_like(y), y])[:, 1] * 72 / ax.figure.dpi
    order = np.argsort(ys)
    placed, off = [], np.zeros(len(y))
    for i in order:
        k = 0
        while True:
            dx = ((k + 1) // 2) * dia_pt * 0.55 * (1 if k % 2 else -1)
            if all(
                (dx - px) ** 2 + (ys[i] - py) ** 2 >= (dia_pt * 0.98) ** 2
                for px, py in placed
                if abs(py - ys[i]) < dia_pt
            ):
                break
            k += 1
        placed.append((dx, ys[i]))
        off[i] = dx
    x_pt = (to_pt([[x0 + 1, 0]])[0, 0] - to_pt([[x0, 0]])[0, 0]) * 72 / ax.figure.dpi
    return x0 + off / x_pt


def figure2(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 72 * MM), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.1, top=0.93, wspace=0.08)
    titles = ("2022–2023", "2019–2021 and 2024–2025")
    for ax, (t, a, g, rep), lab, title in zip(axes, runs, "ab", titles):
        p95 = rep["sets"]["ghost_p95"]
        ax.set_ylim(-0.17, 0.19)
        ax.set_xlim(-0.62, 1.62)
        fig.canvas.draw()
        xg = swarm_offsets(ax, g.TI.values, 3.0, 0.0)
        ax.scatter(xg, g.TI, s=4.5, c=GHOST, lw=0, zorder=2)
        xa = swarm_offsets(ax, a.TI.values, 4.6, 1.0)
        up = a.above_ghost_p95.values
        ax.scatter(xa[~up], a.TI[~up], s=11, facecolor="white", edgecolor=MID, lw=0.7, zorder=3)
        ax.scatter(xa[up], a.TI[up], s=12, facecolor=DARK, edgecolor=DARK, lw=0.6, zorder=4)
        ax.axhline(p95, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=1)
        ax.axhline(0, color="#D5DADD", lw=0.5, zorder=0)
        ax.text(
            -0.58,
            p95 + 0.004,
            f"Ghost 95th\npercentile ({p95:.3f})",
            ha="left",
            va="bottom",
            fontsize=6.5,
            color=INK,
            linespacing=1.1,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"Ghost sites\n(n = {len(g)})", f"Atolls\n(n = {len(a)}; {up.sum()} above)"])
        ax.set_title(f"$\\bf{{{lab}}}$   {title}", fontsize=8, loc="left", pad=4)
        k = np.where(a.atoll.values == "Kiritimati")[0][0]
        ax.annotate(
            "Kiritimati",
            (xa[k], a.TI.values[k]),
            xytext=(9, 0),
            textcoords="offset points",
            fontsize=6.5,
            color=INK,
            va="center",
        )
    axes[0].set_ylabel("Trail index (afternoon minus morning cloud excess)")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"Figure2.{ext}"))
    plt.close(fig)


def figure3(runs, out):
    fig, axes = plt.subplots(2, 2, figsize=(190 * MM, 128 * MM))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.075, top=0.955, wspace=0.18, hspace=0.42)
    titles = ("2022–2023", "2019–2021 and 2024–2025")
    for j, ((t, a, g, rep), title) in enumerate(zip(runs, titles)):
        ax = axes[0, j]
        p95 = rep["sets"]["ghost_p95"]
        up = a.above_ghost_p95.values
        for m, fc in ((~up, "white"), (up, DARK)):
            s = a[m]
            ax.errorbar(
                s.land_km2,
                s.TI,
                yerr=[s.TI - s.lo, s.hi - s.TI],
                fmt="none",
                ecolor="#B9C1C5",
                elinewidth=0.5,
                zorder=1,
            )
            ax.scatter(s.land_km2, s.TI, s=13, facecolor=fc, edgecolor=DARK if fc == DARK else MID, lw=0.7, zorder=3)
        ax.axhline(p95, color=INK, lw=0.6, ls=(0, (4, 3)))
        ax.axhline(0, color="#D5DADD", lw=0.5, zorder=0)
        ax.set_xscale("log")
        ax.set_xlim(0.1, 600)
        ax.set_ylim(-0.17, 0.25)
        ax.set_xticks([0.1, 1, 10, 100])
        ax.set_xticklabels(["0.1", "1", "10", "100"])
        ax.set_xlabel("Land area (km²)")
        if j == 0:
            ax.set_ylabel("Trail index")
        rho = a[["TI", "land_km2"]].assign(l=np.log10(a.land_km2)).corr(method="spearman").loc["TI", "l"]
        ax.text(
            0.03,
            0.95,
            f"Spearman ρ = {rho:.2f}; {up.sum()} of {len(a)} above",
            transform=ax.transAxes,
            fontsize=7,
            va="top",
        )
        k = a[a.atoll == "Kiritimati"]
        ax.annotate(
            "Kiritimati",
            (k.land_km2.iloc[0], k.TI.iloc[0]),
            xytext=(-8, 6),
            textcoords="offset points",
            ha="right",
            fontsize=6.5,
        )
        ax.set_title(f"$\\bf{{{'ab'[j]}}}$   {title}", fontsize=8, loc="left", pad=4)

        bx = axes[1, j]
        prof = rep["exploratory"]["downwind_profile"]
        series = [(k2, f"{lab} ({prof[k2]['sites']})", c) for k2, lab, c in SIZE_CLASSES] + [
            ("ghosts", f"Ghosts ({prof['ghosts']['sites']})", GHOST)
        ]
        for i, (k2, lab, c) in enumerate(series):
            xs = np.arange(3) + (i - 1.5) * 0.14
            mean = np.array([prof[k2][b]["mean"] for b in "UNM"]) * 100
            lo = np.array([prof[k2][b]["lo"] for b in "UNM"]) * 100
            hi = np.array([prof[k2][b]["hi"] for b in "UNM"]) * 100
            bx.errorbar(
                xs,
                mean,
                yerr=[mean - lo, hi - mean],
                fmt="o",
                ms=4,
                mfc=c,
                mec=INK if c == LIGHT else c,
                mew=0.5,
                ecolor=c if c != LIGHT else MID,
                elinewidth=0.8,
                capsize=0,
                label=lab,
            )
        bx.axhline(0, color=INK, lw=0.5)
        bx.set_xticks(range(3))
        bx.set_xticklabels(["U\n30–10 km upwind", "N\n0–20 km downwind", "M\n20–50 km downwind"])
        bx.set_ylim(-6.5, 6.5)
        bx.set_xlim(-0.55, 2.55)
        if j == 0:
            bx.set_ylabel("Afternoon minus morning\ncloud fraction (percentage points)")
        bx.legend(loc="lower left", frameon=False, ncol=2, columnspacing=0.8, handletextpad=0.2, fontsize=6.5)
        bx.set_title(f"$\\bf{{{'cd'[j]}}}$   {title}", fontsize=8, loc="left", pad=4)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"Figure3.{ext}"))
    plt.close(fig)


def figure_s1(results_dir, out):
    h = pd.read_csv(os.path.join(results_dir, "bermuda_by_hour.csv"))
    d = pd.read_csv(os.path.join(results_dir, "bermuda_diagnostics.csv"))
    fig, ax = plt.subplots(figsize=(95 * MM, 62 * MM))
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.17, top=0.97)
    win = {"morning": (6, 9), "afternoon": (13, 16)}
    for key, (x0, x1) in win.items():
        pub = d[d.variant.str.startswith("Johnston") & d.window.str.startswith(key)].CT.iloc[0] * 100
        ax.fill_between([x0, x1], pub - 5, pub + 5, color="#E3E7E9", lw=0, zorder=0)
        ax.plot([x0, x1], [pub, pub], color=GHOST, lw=0.8, zorder=1)
        rev = d[(d.variant == "wind reversed") & d.window.str.startswith(key)].CT.iloc[0] * 100
        ax.plot([x0, x1], [rev, rev], color=WARM, lw=1.0, ls=(0, (4, 2)), zorder=2)
        run = d[(d.variant == "gate (as run)") & d.window.str.startswith(key)].CT.iloc[0] * 100
        ax.plot([x0, x1], [run, run], color=DARK, lw=1.0, zorder=2)
    ax.plot(h.hour, h.CT * 100, "-o", color=DARK, ms=3, lw=0.9, zorder=3, label="Replicated classifier, by hour")
    ax.plot([], [], color=DARK, lw=1.0, label="Window mean")
    ax.plot([], [], color=GHOST, lw=6, alpha=0.3, label="Published window mean ± 5 points")
    ax.plot([], [], color=WARM, lw=1.0, ls=(0, (4, 2)), label="Window mean, wind reversed")
    ax.set_xlim(5.5, 17.5)
    ax.set_ylim(0, 45)
    ax.set_xticks(range(6, 18, 2))
    ax.set_xlabel("Local solar time (hr)")
    ax.set_ylabel("Cloud-trail scenes (%)")
    ax.legend(loc="lower center", frameon=False, ncol=2, fontsize=6.5, handlelength=1.8, columnspacing=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"FigureS1.{ext}"))
    plt.close(fig)


def figure_s2(phase_e_dir, replication_dir, out):
    rows = []
    for d in (phase_e_dir, replication_dir):
        r = pd.read_csv(os.path.join(d, "robustness.csv"))
        r = r[r.check.str.startswith("R4 year")]
        for _, x in r.iterrows():
            rows.append((int(x.check.split()[2]), int(x.k), int(x.n)))
    t = pd.DataFrame(rows, columns=["year", "k", "n"]).sort_values("year")
    fig, ax = plt.subplots(figsize=(95 * MM, 60 * MM))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.14, top=0.95)
    ax.axvspan(2021.5, 2023.5, color="#EEF1F2", lw=0, zorder=0)
    ax.text(2022.5, 25.5, "2022–2023", ha="center", fontsize=6.5, color=INK)
    for _, x in t.iterrows():
        col = DARK if x.year <= 2022 else WARM
        ax.bar(x.year, 100 * x.k / x.n, width=0.62, color=col, zorder=2)
        ax.text(x.year, 100 * x.k / x.n + 0.6, f"{x.k}/{x.n}", ha="center", fontsize=6.5, color=INK)
    ax.axhline(5, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=3)
    ax.add_patch(Rectangle((0, 0), 0, 0, color=DARK, label="GOES-17"))
    ax.add_patch(Rectangle((0, 0), 0, 0, color=WARM, label="GOES-18"))
    ax.set_ylim(0, 27)
    ax.set_xticks(t.year)
    ax.set_ylabel("Atolls above that year's\nghost 95th percentile (%)")
    ax.legend(loc="upper right", frameon=False, fontsize=6.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"FigureS2.{ext}"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase-e", required=True)
    ap.add_argument("--replication", required=True)
    ap.add_argument("--geometry", default="out")
    ap.add_argument("--ne", default="ext/ne")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = [load_run(args.phase_e), load_run(args.replication)]
    print("Figure 1 atolls (primary, tested, trail-makers):", figure1(runs, args.geometry, args.ne, args.out))
    figure2(runs, args.out)
    figure3(runs, args.out)
    figure_s1(args.results, args.out)
    figure_s2(args.phase_e, args.replication, args.out)


if __name__ == "__main__":
    main()
