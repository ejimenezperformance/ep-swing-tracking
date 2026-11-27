# EP Swing Tracking: What a Few Swings Can Tell You

**Headline (CONFIRMED):** swing traits become reliable almost immediately. A hitter's bat speed reaches 0.70 reliability after about **7 swings**; his wOBA needs about **830 plate appearances**. In 2026, a hitter's first 10 swings correlated **0.82** with his bat speed over the rest of the season, while his first 100 PA of wOBA correlated **0.07** with his rest-of-season wOBA. For MLB regulars with full seasons, though, adding swing traits to results improved next-season wOBA predictions by only 1.4% (**NOT CONFIRMED**).

**Decision question:** when a club gets only a short look at a hitter (a showcase, a few videos, a week of games), which parts of his swing can it trust, and do swing traits add to what results already say?

| Metric | Sample for 0.70 reliability |
|---|---|
| Swing path tilt | 5 swings |
| Bat speed | 7 swings |
| Swing length | 9 swings |
| Fast-swing rate (75+ mph) | 12 swings |
| Attack angle | 18 swings |
| Attack direction | 35 swings |
| Ideal attack angle rate (5–20°) | 95 swings |
| xwOBA | 338 PA |
| wOBA | 828 PA |

Medians of the 2024, 2025 and 2026 seasons; 914,357 competitive swings from 1,982 batter-seasons.

![Sample needed for 0.70 reliability](figures/reliability.png)

## Key findings

1. **Swing traits stabilize in a handful of swings (CONFIRMED).** Bat speed, swing length and tilt are reliable within 5–9 swings; attack angle within about 18. These are traits of the hitter, not of the pitch he happened to see.
2. **Results do not (CONFIRMED).** wOBA needs about 830 PA and xwOBA about 340 PA for the same reliability. Over a hitter's first 10–100 PA of 2026, wOBA told almost nothing about the rest of his season (correlations −0.05 to 0.07).
3. **For full-season MLB regulars, swing traits add little beyond results (NOT CONFIRMED).** Predicting 2026 wOBA from 2025 (228 hitters, model trained on 2024 → 2025), results plus swing traits cut the error by 1.4% versus results alone (95% CI −0.1% to +2.8%), short of the pre-set 2% rule. For 2026 xwOBA the gain was 1.0% (CI −1.4% to +3.4%).
4. **Swing traits alone still carry signal (INTERPRETATION).** A model with only swing traits beat the league-average guess by 4% (RMSE .0298 vs .0311). Fast-swing rate (r = 0.30) and bat speed (0.25) were the swing traits most tied to next-season wOBA.

![First N swings vs the rest of the season](figures/first_n.png)

### Why it matters for scouting

Results need hundreds of plate appearances; a showcase gives a scout maybe 10 to 30 swings. On this evidence, those swings are enough to measure bat speed, swing length and swing plane with confidence. They are not enough to say anything about production. That is the case for measuring the swing (with Blast, Hawk-Eye or validated video) in short looks, and for treating early results with caution.

## Method

| Item | Choice |
|---|---|
| Source | Baseball Savant pitch-level data, regular season 2024–2026 (bat tracking from Hawk-Eye) |
| Swings | Competitive swings, Savant-style: no bunts, and each hitter's slowest 10% dropped unless 60+ mph. Attack direction mirrored for left-handed hitters |
| Reliability | Within-hitter variance decomposition per season: reliability after n swings = vb / (vb + vw / n); n70 = swings (or PA) needed for 0.70. Checked against the data: first N swings of 2026 vs the rest of the season (hitters with 300+ swings) |
| Results | wOBA and xwOBA per plate appearance (xwOBA from Statcast expected wOBA on balls in play, actual value otherwise), K% and BB% |
| Prediction | Ridge regression, standardized inputs. Results only (wOBA, xwOBA, K%, BB%) vs results + swing (bat speed, swing length, attack angle, attack direction, tilt, ideal-attack-angle rate, fast-swing rate). Train on 2024 → 2025, test once on 2025 → 2026. Hitters with 250+ PA and 200+ swings in both seasons |
| Rule fixed before running | CONFIRMED if results + swing lowers test RMSE by ≥ 2% vs results only and the paired bootstrap 95% CI (2,000 resamples) is above zero |

## Known-answer checks

`python tests/test_known_answer.py` → 5/5 pass.

| Simulated world | Expected | Result |
|---|---|---|
| Hitters differ by a known amount (two settings) | n70 recovered within 15% | 11.3 vs 11.3; 267.1 vs 250.5 ✓ |
| No real differences between hitters | n70 explodes | ✓ |
| Swing features carry signal | Gain with CI above zero | 6.9% [1.3%, 12.0%] ✓ |
| Swing features are noise | No confirmed gain | 0.4% [−0.6%, 1.4%] ✓ |

## Reproduce

```bash
pip install -r requirements.txt
python src/pull_statcast.py data 2024 2025 2026     # ~15 min, resumable
python - <<'PY'
import glob, pandas as pd
pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/pitches/*.parquet"))]).to_parquet("data/all_pitches.parquet")
PY
python tests/test_known_answer.py
python src/analyze.py data results
python src/charts.py results figures en
python src/charts.py results figures/es es
```

## Limits

- MLB hitters only. Amateurs and DSL players differ more from each other, which would make swing traits stabilize even faster, but this study does not measure them.
- Hawk-Eye bat tracking is not Blast or phone video; the reliability of other tools has to be checked on their own.
- Reliability says a trait is measured consistently, not that it causes production.
- One test pair (2025 → 2026) for the prediction question.

## Corrections log

- **v1.0, before publishing:** the first known-answer check for reliability compared the estimate with the nominal between-hitter variance instead of the variance actually drawn in the simulation, and failed on one random draw. It now compares with the realized variance; the estimator itself was unchanged.

---

## Resumen en español

**Hallazgo (CONFIRMED):** los rasgos del swing se vuelven confiables casi de inmediato. La velocidad del bate llega a 0.70 de confiabilidad con unos **7 swings**; el wOBA necesita unos **830 turnos**. En 2026, los primeros 10 swings de un bateador correlacionaron **0.82** con su velocidad del bate en el resto de la temporada, mientras que sus primeros 100 turnos de wOBA correlacionaron **0.07** con su wOBA del resto del año. En bateadores regulares de MLB con temporadas completas, agregar los rasgos del swing a los resultados mejoró la predicción del wOBA del año siguiente solo 1.4% (**NOT CONFIRMED**).

1. **El swing se estabiliza en pocos swings (CONFIRMED):** tilt en 5, velocidad del bate en 7, longitud en 9, ángulo de ataque en 18.
2. **Los resultados no (CONFIRMED):** el wOBA necesita unos 830 turnos y el xwOBA unos 340.
3. **En regulares de MLB, el swing suma poco a los resultados (NOT CONFIRMED):** +1.4% para wOBA y +1.0% para xwOBA, con intervalos que tocan el cero.
4. **El swing solo sí tiene señal (INTERPRETATION):** el porcentaje de swings rápidos y la velocidad del bate fueron los rasgos más ligados al wOBA del año siguiente.

**Por qué importa para el scouting:** en un showcase un scout ve quizás entre 10 y 30 swings. Con esa muestra se puede medir con confianza la velocidad del bate, la longitud y el plano del swing, pero no la producción. Es el argumento para medir el swing en evaluaciones cortas y para tomar con cautela los resultados tempranos.

![Muestra necesaria](figures/es/reliability_es.png)
![Primeros N swings](figures/es/first_n_es.png)

**Límites:** solo bateadores de MLB; Hawk-Eye no es lo mismo que Blast o video de celular; confiabilidad no es causalidad; un solo par de prueba para la predicción.

---

Emerson Jimenez · Emerson Performance · [ejimenezperformance.github.io](https://ejimenezperformance.github.io)
