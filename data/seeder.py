# Provides the 5 hardcoded BASE_SCENARIOS seeded from real NHTSA crash patterns.
# Optionally supplements them from data/nhtsa_crashes.csv if present and well-formed.

import os
import copy
import pandas as pd

NHTSA_CSV_PATH = os.path.join(os.path.dirname(__file__), "nhtsa_crashes.csv")

BASE_SCENARIOS = [
    {
        "agent_id": 1,
        "name": "rainy intersection - failure to yield",
        "weather": "rain",
        "road_type": "intersection",
        "num_vehicles": 8,
        "num_pedestrians": 3,
        "aggression_level": 5.0,
        "difficulty_rating": 4.0,
        "spawn_point_index": 0,
        "nhtsa_source": True,
    },
    {
        "agent_id": 2,
        "name": "highway merge - speeding rear-end",
        "weather": "clear",
        "road_type": "highway",
        "num_vehicles": 12,
        "num_pedestrians": 0,
        "aggression_level": 7.0,
        "difficulty_rating": 4.5,
        "spawn_point_index": 50,
        "nhtsa_source": True,
    },
    {
        "agent_id": 3,
        "name": "urban pedestrian - mid-block crossing",
        "weather": "clear",
        "road_type": "urban",
        "num_vehicles": 6,
        "num_pedestrians": 8,
        "aggression_level": 3.0,
        "difficulty_rating": 4.2,
        "spawn_point_index": 100,
        "nhtsa_source": True,
    },
    {
        "agent_id": 4,
        "name": "construction zone - lane blocked",
        "weather": "fog",
        "road_type": "construction",
        "num_vehicles": 5,
        "num_pedestrians": 2,
        "aggression_level": 4.0,
        "difficulty_rating": 5.0,
        "spawn_point_index": 150,
        "nhtsa_source": True,
    },
    {
        "agent_id": 5,
        "name": "night urban - red light running",
        "weather": "night",
        "road_type": "urban",
        "num_vehicles": 7,
        "num_pedestrians": 4,
        "aggression_level": 6.0,
        "difficulty_rating": 4.8,
        "spawn_point_index": 200,
        "nhtsa_source": True,
    },
]

REQUIRED_FIELDS = (
    "agent_id",
    "name",
    "weather",
    "road_type",
    "num_vehicles",
    "num_pedestrians",
    "aggression_level",
    "difficulty_rating",
    "spawn_point_index",
    "nhtsa_source",
)


def _load_nhtsa_supplements():
    if not os.path.exists(NHTSA_CSV_PATH):
        return []
    try:
        df = pd.read_csv(NHTSA_CSV_PATH)
    except Exception as e:
        print(f"[seeder] could not parse {NHTSA_CSV_PATH}: {e}")
        return []
    if df.empty:
        return []

    supplements = []
    for _, row in df.iterrows():
        try:
            supplements.append({
                "name": str(row["scenario_name"]),
                "weather": str(row["weather"]),
                "road_type": str(row["road_type"]),
                "num_vehicles": int(row["num_vehicles"]),
                "num_pedestrians": int(row["num_pedestrians"]),
                "aggression_level": float(row["aggression_level"]),
                "difficulty_rating": float(row["difficulty_rating"]),
                "nhtsa_source": True,
            })
        except (KeyError, ValueError, TypeError) as e:
            print(f"[seeder] skipping malformed NHTSA row: {e}")
            continue
    return supplements


def get_base_scenarios():
    scenarios = [copy.deepcopy(s) for s in BASE_SCENARIOS]
    supplements = _load_nhtsa_supplements()
    for i, sup in enumerate(supplements):
        if i >= len(scenarios):
            break
        scenarios[i]["nhtsa_supplement"] = sup

    for s in scenarios:
        for field in REQUIRED_FIELDS:
            if field not in s:
                raise ValueError(f"scenario missing required field {field}: {s}")
    return scenarios


if __name__ == "__main__":
    scenarios = get_base_scenarios()
    print(f"loaded {len(scenarios)} base scenarios")
    for s in scenarios:
        print(f"  agent {s['agent_id']}: {s['name']} (weather={s['weather']}, "
              f"vehicles={s['num_vehicles']}, peds={s['num_pedestrians']})")
