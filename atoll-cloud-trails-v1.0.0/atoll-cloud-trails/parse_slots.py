import os, sys, re, json, glob, shutil, tempfile
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy_boxes as nb

PAT = re.compile("(\\d{12})_(n|k|c\\d\\di\\d)_([UNMFLRC])$")


def parse_frame(df):
    rows = {}
    for r in df.itertuples():
        d = json.loads(r.json) if isinstance(r.json, str) else {}
        for name, v in d.items():
            m = PAT.search(name)
            if not m:
                continue
            key, stat, reg = m.groups()
            rows.setdefault((r.site_id, key), {})[f"{stat}_{reg}"] = v
    out = pd.DataFrame([dict(site_id=s, key=k, **v) for (s, k), v in rows.items()])
    return out


def main(slot_dir, scenes_dir, out_dir, work_dir=None):
    files = sorted(glob.glob(os.path.join(slot_dir, "*.csv")))
    if not files:
        raise SystemExit(f"no CSV files in {slot_dir}")
    work = work_dir or tempfile.mkdtemp(prefix="parse_slots_")
    n_rows, n_scenes = (0, 0)
    try:
        for i, f in enumerate(files):
            df = pd.read_csv(f, dtype={"slot": str})
            n_rows += len(df)
            per = parse_frame(df)
            del df
            if len(per):
                for sid, g in per.groupby("site_id"):
                    d = os.path.join(work, str(sid))
                    os.makedirs(d, exist_ok=True)
                    g.to_pickle(os.path.join(d, f"{i:06d}.pkl"))
            if (i + 1) % 100 == 0 or i + 1 == len(files):
                print(f"  parsed {i + 1} of {len(files)} files", flush=True)
        os.makedirs(out_dir, exist_ok=True)
        stats = []
        for sid in sorted(os.listdir(work)):
            parts = [pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(work, sid, "*.pkl")))]
            g = pd.concat(parts, ignore_index=True)
            if g["key"].duplicated().any():
                g = g.groupby("key", sort=False, as_index=False).last()
            n_scenes += len(g)
            _write_site(g, sid, scenes_dir, out_dir)
            stats.append((sid, len(g)))
    finally:
        if work_dir is None:
            shutil.rmtree(work, ignore_errors=True)
    print(f"{len(files)} files, {n_rows} slot rows -> {n_scenes} scenes at {len(stats)} sites")
    return pd.DataFrame(stats, columns=["site_id", "scenes"])


def _write_site(g, sid, scenes_dir, out_dir):
    sc = pd.read_csv(os.path.join(scenes_dir, f"{sid}.csv"), dtype={"key": str})[["key", "time_ms", "band"]]
    g = g.merge(sc, on="key", how="left")
    combos = sorted({c.rsplit("_", 1)[0] for c in g.columns if re.match("c\\d\\di\\d_", c)})
    cols = ["site_id", "key", "time_ms", "band"]
    for r in nb.REGIONS:
        cols += [f"n_{r}", f"k_{r}"] + [f"{c}_{r}" for c in combos]
    g.reindex(columns=cols).to_csv(os.path.join(out_dir, f"{sid}.csv"), index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
