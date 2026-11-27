"""Known-answer checks, both directions. Run: python tests/test_known_answer.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze import reliability, model, boot_gain  # noqa: E402

rng = np.random.default_rng(3)
results = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    results.append(ok)


# 1) Reliability recovers a known n70 = 0.7/0.3 * vw/vb
#    (the truth is the between-hitter variance actually drawn, not the nominal one)
for vb, vw in [(4.0, 25.0), (1.0, 100.0)]:
    rows, mus = [], []
    for b in range(400):
        mu = rng.normal(70, np.sqrt(vb))
        mus.append(mu)
        n = rng.integers(200, 600)
        rows.append(pd.DataFrame({"batter": b, "x": rng.normal(mu, np.sqrt(vw), n)}))
    true_n70 = 0.7 / 0.3 * vw / np.var(mus, ddof=1)
    _, _, n70 = reliability(pd.concat(rows), "x")
    check(f"Recovers n70 = {true_n70:.1f}", abs(n70 / true_n70 - 1) < 0.15, f"estimated {n70:.1f}")

# 2) No true differences between hitters -> n70 explodes
rows = [pd.DataFrame({"batter": b, "x": rng.normal(70, 5, 300)}) for b in range(400)]
_, _, n70 = reliability(pd.concat(rows), "x")
check("No real differences -> very large n70", n70 > 5000, f"estimated {n70:.3g}")


def gain(informative):
    n = 450
    res = rng.normal(0, 1, (n, 4))
    sw = rng.normal(0, 1, (n, 3))
    y = 0.5 * res[:, 0] + (0.5 * sw[:, 0] if informative else 0) + rng.normal(0, 1, n)
    tr, te = slice(0, 225), slice(225, n)
    m1 = model(None).fit(res[tr], y[tr])
    m2 = model(None).fit(np.hstack([res, sw])[tr], y[tr])
    e1 = m1.predict(res[te]) - y[te]
    e2 = m2.predict(np.hstack([res, sw])[te]) - y[te]
    return boot_gain(e1, e2, n_boot=500)


# 3) Swing features carry signal -> confirmed gain
g = gain(True)
check("Informative swing features -> gain with CI above zero", g[0] > 0.02 and g[1] > 0, f"gain {g[0]:.1%} [{g[1]:.1%}, {g[2]:.1%}]")

# 4) Swing features are noise -> no confirmed gain
g = gain(False)
check("Noise swing features -> no confirmed gain", not (g[0] >= 0.02 and g[1] > 0), f"gain {g[0]:.1%} [{g[1]:.1%}, {g[2]:.1%}]")

print(f"\n{sum(results)}/{len(results)} known-answer checks passed")
sys.exit(0 if all(results) else 1)
