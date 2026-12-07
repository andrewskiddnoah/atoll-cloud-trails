import os, sys, re
import pandas as pd

PILOT = {
    "under 1 km2": ["Vostok", "Oeno", "Ducie"],
    "1-5 km2": ["Akiaki", "Flint", "Vanavana", "Tauere", "Rekareka", "Haraiki", "Vahitahi", "Taiaro"],
    "5-10 km2": ["Hikueru", "Nengonengo", "Moruroa", "Pukarua", "Fangatau"],
    "10-40 km2": ["Tatakoto", "Fakahina", "Puka-Puka", "Reao", "Niau", "Hao", "Tabuaeran"],
    "anchor": ["Anaa", "Kiritimati"],
}
GOES_WEST = ("2019-02-12", "2025-12-31")
BERMUDA = dict(
    site_id="Bermuda",
    kind="control",
    lon=-64.77,
    lat=32.32,
    satellite="goes16",
    start="2018-05-01",
    end="2024-10-31",
    months="5,6,7,8,9,10",
    geometry="natural_earth",
)


def sid(name):
    return re.sub("[^A-Za-z0-9-]+", "_", name).strip("_")


def main(out_dir):
    fr = pd.read_csv(os.path.join(out_dir, "atoll_box_frames.csv"))
    cent = fr.groupby("Atoll")[["lon0", "lat0"]].first()
    rows = [BERMUDA]
    for group, names in PILOT.items():
        for n in names:
            if n not in cent.index:
                raise SystemExit(f"{n}: no polygon geometry")
            rows.append(
                dict(
                    site_id=sid(n),
                    kind="anchor" if group == "anchor" else "pilot",
                    atoll=n,
                    size_group=group,
                    lon=round(cent.loc[n, "lon0"], 5),
                    lat=round(cent.loc[n, "lat0"], 5),
                    satellite="goes_west",
                    start=GOES_WEST[0],
                    end=GOES_WEST[1],
                    months="all",
                    geometry=n,
                )
            )
    gh = pd.read_csv(os.path.join(out_dir, "ghost_atolls.csv"))
    for r in gh.itertuples():
        rows.append(
            dict(
                site_id=r.ghost_id,
                kind="ghost",
                lon=round(r.lon, 5),
                lat=round(r.lat, 5),
                satellite="goes_west",
                start=GOES_WEST[0],
                end=GOES_WEST[1],
                months="all",
                geometry=r.donor_atoll,
            )
        )
    ato = pd.read_csv(os.path.join(out_dir, "atolls_cloudtrail.csv"))
    main_ = ato[(ato["best_satellite"] == "goes_west") & (ato["best_vza_deg"] <= 60) & ato["Atoll"].isin(cent.index)]
    have = {r.get("atoll") for r in rows}
    for n in main_["Atoll"]:
        if n in have:
            continue
        rows.append(
            dict(
                site_id=sid(n),
                kind="main",
                atoll=n,
                size_group="",
                lon=round(cent.loc[n, "lon0"], 5),
                lat=round(cent.loc[n, "lat0"], 5),
                satellite="goes_west",
                start=GOES_WEST[0],
                end=GOES_WEST[1],
                months="all",
                geometry=n,
            )
        )
    s = pd.DataFrame(rows)
    if s["site_id"].duplicated().any():
        raise SystemExit(f"duplicate site ids: {s.site_id[s.site_id.duplicated()].tolist()}")
    s.to_csv(os.path.join(out_dir, "sites.csv"), index=False)
    print(s["kind"].value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
