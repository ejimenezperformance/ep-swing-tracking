"""Download regular-season Statcast pitches with bat tracking from Baseball Savant, one day at a time.

Usage: python src/pull_statcast.py data 2024 2025 2026
Resumable: days already saved are skipped. Keeps only the columns the model needs.
"""
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

OUT = Path(sys.argv[1])
YEARS = [int(y) for y in sys.argv[2:]] or [2024, 2025, 2026]
COLS = ["game_date", "game_year", "game_pk", "at_bat_number", "pitch_number", "batter", "pitcher", "stand",
        "p_throws", "pitch_type", "release_speed", "balls", "strikes", "plate_x", "plate_z", "description", "events",
        "bat_speed", "swing_length", "attack_angle", "attack_direction", "swing_path_tilt", "launch_speed",
        "launch_angle", "estimated_woba_using_speedangle", "woba_value", "woba_denom", "delta_run_exp"]
URL = "https://baseballsavant.mlb.com/statcast_search/csv"


def fetch_day(d):
    f = OUT / "pitches" / f"{d.isoformat()}.parquet"
    if f.exists():
        return 0
    params = {"all": "true", "hfGT": "R|", "player_type": "batter", "game_date_gt": d.isoformat(),
              "game_date_lt": d.isoformat(), "type": "details"}
    for i in range(5):
        try:
            r = requests.get(URL, params=params, timeout=120)
            if r.status_code == 200:
                df = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")), low_memory=False)
                df = df[[c for c in COLS if c in df.columns]]
                df.to_parquet(f, index=False)
                return len(df)
        except Exception:
            pass
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed {d}")


if __name__ == "__main__":
    (OUT / "pitches").mkdir(parents=True, exist_ok=True)
    days = []
    for y in YEARS:
        d = date(y, 3, 15)
        while d <= date(y, 10, 2):
            days.append(d)
            d += timedelta(days=1)
    t0, total = time.time(), 0
    with ThreadPoolExecutor(4) as ex:
        for n in ex.map(fetch_day, days):
            total += n
    print(f"{total:,} new pitches in {(time.time() - t0) / 60:.1f} min")
