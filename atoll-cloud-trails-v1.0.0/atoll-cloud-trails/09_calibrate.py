import os, sys, glob, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy_boxes as nb

SEED = 20261119


def peirce(H, F, M, C):
    pod = H / (H + M) if H + M else np.nan
    pofd = F / (F + C) if F + C else np.nan
    return (pod - pofd, pod, pofd)


def evaluate(df, combos=nb.COMBOS):
    rows = []
    for d, o in combos:
        c = nb.dcode(d, o)
        H, F, M, C = (df[f"{x}_{c}"].sum() for x in "HFMC")
        pss, pod, pofd = peirce(H, F, M, C)
        rows.append(
            dict(
                delta=d,
                ir_offset=o,
                peirce=pss,
                hit_rate=pod,
                false_alarm_rate=pofd,
                cloudy_cells=int(H + M),
                clear_cells=int(F + C),
            )
        )
    return pd.DataFrame(rows)


def main(csv_dir, out_dir):
    files = sorted(glob.glob(os.path.join(csv_dir, "*.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n0 = len(df)
    df = df.drop_duplicates(["site_id", "date"])
    if len(df) < n0:
        print(f"dropped {n0 - len(df)} duplicate matchup rows ({len(files)} files)")
    df = df[df["n_cells"] > 0]
    ids = (df["site_id"] + "|" + df["date"].astype(str)).values
    uniq = np.unique(ids)
    rng = np.random.default_rng(SEED)
    cal_ids = set(rng.permutation(uniq)[: len(uniq) // 2])
    cal = df[[i in cal_ids for i in ids]]
    test = df[[i not in cal_ids for i in ids]]
    ev_cal, ev_test = (evaluate(cal), evaluate(test))
    ev_cal["_tie"] = np.abs(ev_cal["ir_offset"] - 4)
    best = ev_cal.sort_values(["peirce", "delta", "_tie"], ascending=[False, True, True]).iloc[0]
    t = ev_test[(ev_test["delta"] == best["delta"]) & (ev_test["ir_offset"] == best["ir_offset"])].iloc[0]
    out = dict(
        delta=float(best["delta"]),
        ir_offset=int(best["ir_offset"]),
        peirce_calibration_half=round(float(best["peirce"]), 3),
        peirce_test_half=round(float(t["peirce"]), 3),
        hit_rate_test=round(float(t["hit_rate"]), 3),
        false_alarm_rate_test=round(float(t["false_alarm_rate"]), 3),
        matchups_total=int(len(uniq)),
        matchups_calibration=len(cal_ids),
        sites=int(df["site_id"].nunique()),
        cells_test=int(t["cloudy_cells"] + t["clear_cells"]),
        cloudy_share_test=round(float(t["cloudy_cells"] / max(1, t["cloudy_cells"] + t["clear_cells"])), 3),
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "calibration.json"), "w") as f:
        json.dump(out, f, indent=1)
    ev = ev_cal.drop(columns="_tie").merge(ev_test, on=["delta", "ir_offset"], suffixes=("_cal", "_test"))
    ev.round(3).to_csv(os.path.join(out_dir, "calibration_table.csv"), index=False)
    pd.set_option("display.width", 160)
    print(
        ev[["delta", "ir_offset", "peirce_cal", "peirce_test", "hit_rate_test", "false_alarm_rate_test"]]
        .round(3)
        .to_string(index=False)
    )
    print("\nchosen:", json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(*sys.argv[1:3])
