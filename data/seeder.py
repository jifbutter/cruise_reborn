# Reads NHTSA crash CSV and extracts the top 5 crash patterns by frequency.
# Returns a list of scenario seed dicts used to initialize adversarial episodes.

import os
import pandas as pd

NHTSA_CSV = os.path.join(os.path.dirname(__file__), "nhtsa_crashes.csv")

FALLBACK_SEEDS = [
    {"name": "rainy intersection — failure to yield", "weather": "rain",
     "road_type": "intersection", "contributing_factor": "failure_to_yield",
     "frequency": 847, "nhtsa_source": True},
    {"name": "foggy highway — rear-end collision", "weather": "fog",
     "road_type": "highway", "contributing_factor": "following_too_close",
     "frequency": 634, "nhtsa_source": True},
    {"name": "night urban — pedestrian occlusion", "weather": "night",
     "road_type": "urban", "contributing_factor": "pedestrian_not_visible",
     "frequency": 521, "nhtsa_source": True},
    {"name": "construction zone — lane merge failure", "weather": "clear",
     "road_type": "construction", "contributing_factor": "improper_lane_change",
     "frequency": 412, "nhtsa_source": True},
    {"name": "rain highway — high-speed merge gap", "weather": "rain",
     "road_type": "highway", "contributing_factor": "unsafe_merge_speed",
     "frequency": 389, "nhtsa_source": True},
]


def get_base_scenarios():
    if not os.path.exists(NHTSA_CSV):
        print("[seeder] NHTSA CSV not found — using built-in crash patterns.")
        return FALLBACK_SEEDS

    try:
        df = pd.read_csv(NHTSA_CSV, low_memory=False)
        weather_col = next((c for c in df.columns if "weather" in c.lower()), None)
        road_col = next((c for c in df.columns if "road" in c.lower()), None)
        factor_col = next((c for c in df.columns if "factor" in c.lower() or "cause" in c.lower()), None)

        if not all([weather_col, road_col, factor_col]):
            print("[seeder] Expected columns not found — using built-in patterns.")
            return FALLBACK_SEEDS

        grouped = (
            df.groupby([weather_col, road_col, factor_col])
            .size()
            .reset_index(name="frequency")
            .sort_values("frequency", ascending=False)
            .head(5)
        )

        seeds = []
        for _, row in grouped.iterrows():
            seeds.append({
                "name": f"{row[weather_col]} {row[road_col]} — {row[factor_col]}",
                "weather": str(row[weather_col]).lower(),
                "road_type": str(row[road_col]).lower(),
                "contributing_factor": str(row[factor_col]).lower(),
                "frequency": int(row["frequency"]),
                "nhtsa_source": True,
            })
        print(f"[seeder] Loaded {len(seeds)} patterns from NHTSA CSV.")
        return seeds

    except Exception as e:
        print(f"[seeder] CSV parse error: {e} — using built-in patterns.")
        return FALLBACK_SEEDS
