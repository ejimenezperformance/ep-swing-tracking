"""Swing tracking: how fast each swing trait becomes reliable, and whether swing traits predict
next season's offense beyond results.

Usage: python src/analyze.py data results
Q1 (reliability): within-batter variance decomposition per trait. Reliability after n swings =
    vb / (vb + vw / n); n70 = swings needed for 0.70. Compared with wOBA per plate appearance.
    Checked empirically: first N swings of 2026 vs the rest of the season.
Q2 (prediction, pre-specified): ridge regression for next-season wOBA. Train 2024 -> 2025, test 2025 -> 2026.
    CONFIRMED if results + swing lowers test RMSE by >= 2% vs results only, paired bootstrap 95% CI above zero.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAITS = {"bat_speed": "Bat speed (mph)", "swing_length": "Swing length (ft)", "attack_angle": "Attack angle (deg)",
          "attack_direction": "Attack direction (deg, mirrored)", "swing_path_tilt": "Swing path tilt (deg)",
          "ideal_aa": "Ideal attack angle rate (5-20 deg)", "fast_swing": "Fast-swing rate (75+ mph)"}
RESULTS = ["woba", "xwoba", "k_rate", "bb_rate"]
SWING = ["bat_speed", "swing_length", "attack_angle", "attack_direction", "swing_path_tilt", "ideal_aa", "fast_swing"]
MIN_PA, MIN_SW = 250, 200


def competitive_swings(df):
    s = df[df.bat_speed.notna() & ~df.description.fillna("").str.contains("bunt")].copy()
    p10 = s.groupby(["batter", "game_year"]).bat_speed.transform(lambda x: x.quantile(0.10))
    s = s[(s.bat_speed >= p10) | (s.bat_speed >= 60)]  # Savant-style: drop each hitter's slowest 10% unless 60+ mph
    s["attack_direction"] = np.where(s.stand.eq("L"), -s.attack_direction, s.attack_direction)
    s["ideal_aa"] = s.attack_angle.between(5, 20).astype(float)
    s["fast_swing"] = (s.bat_speed >= 75).astype(float)
    return s.sort_values(["batter", "game_date", "game_pk", "at_bat_number", "pitch_number"])


def plate_appearances(df):
    pa = df[df.woba_denom.fillna(0) > 0].copy()
    bip = pa.estimated_woba_using_speedangle.notna()
    pa["xw"] = np.where(bip, pa.estimated_woba_using_speedangle, pa.woba_value)
    pa["k"] = pa.events.isin(["strikeout", "strikeout_double_play"]).astype(float)
    pa["bb"] = pa.events.isin(["walk"]).astype(float)
    return pa


def batter_seasons(sw, pa):
    a = sw.groupby(["batter", "game_year"]).agg(swings=("bat_speed", "size"),
                                                **{t: (t, "mean") for t in SWING})
    b = pa.groupby(["batter", "game_year"]).agg(pa=("woba_denom", "sum"), woba=("woba_value", "sum"),
                                                xwoba=("xw", "sum"), k_rate=("k", "mean"), bb_rate=("bb", "mean"))
    b["woba"] /= b.pa
    b["xwoba"] /= b.pa
    return a.join(b, how="inner").reset_index()


def reliability(df, col, unit_col="batter", min_n=50):
    """Within/between variance decomposition (one season). Returns vb, vw, n70."""
    g = df.groupby(unit_col)[col]
    n, mean, var = g.size(), g.mean(), g.var(ddof=1)
    keep = n >= min_n
    n, mean, var = n[keep], mean[keep], var[keep]
    vw = float(np.average(var, weights=n - 1))
    vb = float(max(mean.var(ddof=1) - np.mean(vw / n), 1e-12))
    return vb, vw, 0.7 / 0.3 * vw / vb


def first_n(sw26, col, ns=(10, 25, 50, 100), rest_from=150, min_total=300):
    sw26 = sw26.assign(order=sw26.groupby("batter").cumcount())
    tot = sw26.groupby("batter").size()
    sw26 = sw26[sw26.batter.isin(tot[tot >= min_total].index)]
    rest = sw26[sw26.order >= rest_from].groupby("batter")[col].mean()
    out = []
    for n in ns:
        f = sw26[sw26.order < n].groupby("batter")[col].mean()
        j = pd.concat([f, rest], axis=1, keys=["f", "r"]).dropna()
        out.append({"n": n, "r": round(float(np.corrcoef(j.f, j.r)[0, 1]), 3), "batters": len(j)})
    return out


def model(cols):
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e) ** 2)))


def boot_gain(e_base, e_new, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    e_base, e_new = np.asarray(e_base), np.asarray(e_new)
    g0 = 1 - rmse(e_new) / rmse(e_base)
    gs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(e_base), len(e_base))
        gs.append(1 - rmse(e_new[i]) / rmse(e_base[i]))
    lo, hi = np.percentile(gs, [2.5, 97.5])
    return g0, lo, hi


def predict(bs, target="woba"):
    q = bs[(bs.pa >= MIN_PA) & (bs.swings >= MIN_SW)]
    nxt = q[["batter", "game_year", "woba", "xwoba"]].assign(game_year=lambda d: d.game_year - 1)
    pairs = q.merge(nxt, on=["batter", "game_year"], suffixes=("", "_next"))
    tr, te = pairs[pairs.game_year == 2024], pairs[pairs.game_year == 2025]
    y_tr, y_te = tr[f"{target}_next"], te[f"{target}_next"]
    errs, coefs = {}, {}
    for name, cols in [("results", RESULTS), ("swing", SWING), ("both", RESULTS + SWING)]:
        m = model(cols).fit(tr[cols], y_tr)
        errs[name] = (m.predict(te[cols]) - y_te).to_numpy()
        coefs[name] = dict(zip(cols, [round(float(c), 4) for c in m[-1].coef_]))
    errs["mean"] = (np.full(len(te), y_tr.mean()) - y_te).to_numpy()
    g = boot_gain(errs["results"], errs["both"])
    return {
        "target": target, "train_pairs": int(len(tr)), "test_pairs": int(len(te)),
        "rmse": {k: round(rmse(v), 4) for k, v in errs.items()},
        "both_vs_results": {"gain": round(g[0], 4), "ci": [round(g[1], 4), round(g[2], 4)],
                            "label": "CONFIRMED" if g[0] >= 0.02 and g[1] > 0 else "NOT CONFIRMED"},
        "coef_both": coefs["both"],
        "univariate_r_next": {c: round(float(np.corrcoef(pairs[c], pairs[f"{target}_next"])[0, 1]), 3)
                              for c in RESULTS + SWING},
    }


def main():
    DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA / "all_pitches.parquet")
    sw = competitive_swings(df)
    pa = plate_appearances(df)
    bs = batter_seasons(sw, pa)
    bs.round(4).to_csv(OUT / "batter_seasons.csv", index=False)

    rel = []
    for y in [2024, 2025, 2026]:
        s = sw[sw.game_year == y]
        for t in SWING:
            vb, vw, n70 = reliability(s, t)
            rel.append({"season": y, "metric": t, "n70": round(n70, 1), "unit": "swings"})
        p = pa[pa.game_year == y]
        for col, name in [("woba_value", "woba"), ("xw", "xwoba")]:
            vb, vw, n70 = reliability(p, col)
            rel.append({"season": y, "metric": name, "n70": round(n70, 1), "unit": "PA"})
    rel = pd.DataFrame(rel)
    rel.to_csv(OUT / "reliability_by_season.csv", index=False)
    rel_sum = rel.groupby(["metric", "unit"]).n70.median().reset_index().sort_values("n70")

    sw26 = sw[sw.game_year == 2026]
    fn = {t: first_n(sw26, t) for t in ["bat_speed", "swing_length", "attack_angle", "swing_path_tilt"]}
    pa26 = pa[pa.game_year == 2026].sort_values(["batter", "game_date", "game_pk", "at_bat_number"])
    fn["woba (PA)"] = first_n(pa26.rename(columns={"woba_value": "w"}), "w", ns=(10, 25, 50, 100), rest_from=150,
                              min_total=300)

    q2 = {t: predict(bs, t) for t in ["woba", "xwoba"]}
    res = {"swings": int(len(sw)), "batter_seasons": int(len(bs)),
           "reliability_n70_median": rel_sum.to_dict("records"), "first_n_2026": fn, "prediction": q2}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
