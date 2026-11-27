"""EP-style charts. Usage: python src/charts.py results figures [en|es]"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT, FIG = Path(sys.argv[1]), Path(sys.argv[2])
LANG = sys.argv[3] if len(sys.argv) > 3 else "en"
FIG.mkdir(parents=True, exist_ok=True)
NAVY, GOLD, BLUE, MUTED, GRID = "#0B1B33", "#B8862A", "#2A62A8", "#6B7280", "#E5E1D6"
plt.rcParams.update({"font.family": ["DejaVu Sans"], "axes.edgecolor": MUTED, "text.color": NAVY,
                     "xtick.color": NAVY, "ytick.color": NAVY, "axes.labelcolor": NAVY, "font.size": 13})
S = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
suf = "" if LANG == "en" else "_es"
T = {"en": {"m": {"swing_path_tilt": "Swing path tilt", "bat_speed": "Bat speed", "swing_length": "Swing length",
                  "fast_swing": "Fast-swing rate", "attack_angle": "Attack angle", "attack_direction": "Attack direction",
                  "ideal_aa": "Ideal attack angle rate", "xwoba": "xwOBA", "woba": "wOBA", "woba (PA)": "wOBA"},
            "u": {"swings": "swings", "PA": "PA"},
            "t1": "Swing traits are reliable after a handful of swings; results need hundreds of PA",
            "x1": "Swings (or plate appearances) needed for 0.70 reliability, log scale",
            "t2": "Ten swings already tell you a hitter's bat speed",
            "x2": "First N swings (wOBA: first N plate appearances) of 2026",
            "y2": "Correlation with the rest of the season"},
     "es": {"m": {"swing_path_tilt": "Tilt del swing", "bat_speed": "Velocidad del bate", "swing_length": "Longitud del swing",
                  "fast_swing": "% de swings rápidos", "attack_angle": "Ángulo de ataque", "attack_direction": "Dirección de ataque",
                  "ideal_aa": "% de ángulo de ataque ideal", "xwoba": "xwOBA", "woba": "wOBA", "woba (PA)": "wOBA"},
            "u": {"swings": "swings", "PA": "turnos"},
            "t1": "Los rasgos del swing son confiables en pocos swings; los resultados necesitan cientos de turnos",
            "x1": "Swings (o turnos) necesarios para 0.70 de confiabilidad, escala logarítmica",
            "t2": "Con diez swings ya se conoce la velocidad del bate de un bateador",
            "x2": "Primeros N swings de 2026 (wOBA: primeros N turnos)",
            "y2": "Correlación con el resto de la temporada"}}[LANG]

rel = S["reliability_n70_median"]
fig, ax = plt.subplots(figsize=(11, 5.6))
for i, r in enumerate(rel):
    c = NAVY if r["unit"] == "PA" else GOLD
    ax.barh(i, r["n70"], color=c, height=0.62)
    ax.text(r["n70"] * 1.08, i, f"{r['n70']:.0f} {T['u'][r['unit']]}", va="center", fontsize=11.5)
ax.set_yticks(range(len(rel)), [T["m"][r["metric"]] for r in rel])
ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlim(2, 4000)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel(T["x1"], fontsize=11.5)
ax.set_title(T["t1"], loc="left", fontweight="bold", fontsize=12.5)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG / f"reliability{suf}.png", dpi=200); plt.close(fig)

fn = S["first_n_2026"]
fig, ax = plt.subplots(figsize=(10, 5.4))
cols = {"bat_speed": GOLD, "swing_length": BLUE, "swing_path_tilt": "#7A8FB0", "attack_angle": "#C9A55A", "woba (PA)": NAVY}
for k, c in cols.items():
    ns = [r["n"] for r in fn[k]]; rs = [r["r"] for r in fn[k]]
    ax.plot(ns, rs, marker="o", lw=2.5 if k in ("bat_speed", "woba (PA)") else 1.6, color=c, label=T["m"][k])
ax.axhline(0, color=MUTED, lw=1)
ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlim(8, 130); ax.set_ylim(-0.2, 1.0)
ax.legend(frameon=False, loc="center right", fontsize=11)
ax.set_xlabel(T["x2"]); ax.set_ylabel(T["y2"])
ax.set_title(T["t2"], loc="left", fontweight="bold")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG / f"first_n{suf}.png", dpi=200); plt.close(fig)
print("ok", LANG)
