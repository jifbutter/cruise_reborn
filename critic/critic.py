# Pure-Python timestep critic — computes confidence_score and near_miss flag
# from CARLA sensor data. No API calls.

NEAR_MISS_TTC = 2.0
NEAR_MISS_DISTANCE = 4.0
CONFIDENCE_THRESHOLD = 0.4


def score(sensor_state, scenario, policy_inputs=None, policy_outputs=None):
    speed = sensor_state.get("speed", 0.0)
    nearest_dist = sensor_state.get("nearest_obstacle_distance", 50.0)
    ttc = nearest_dist / max(speed, 0.1)
    traffic_light = sensor_state.get("traffic_light")
    lane_invasion = bool(sensor_state.get("lane_invasion"))
    collision = bool(sensor_state.get("collision"))

    confidence = 1.0
    if ttc < NEAR_MISS_TTC:
        confidence -= 0.35
    if nearest_dist < 5.0:
        confidence -= 0.25
    if lane_invasion:
        confidence -= 0.10
    if traffic_light == "Red" and speed > 0.5:
        confidence -= 0.20
    if collision:
        confidence = 0.0

    confidence = max(0.0, min(1.0, confidence))
    near_miss = (ttc < NEAR_MISS_TTC or nearest_dist < NEAR_MISS_DISTANCE) and not collision

    failure_context = {
        "scenario_type": scenario.get("road_type"),
        "scenario_name": scenario.get("name"),
        "weather": scenario.get("weather"),
        "ego_speed": speed,
        "nearest_obstacle_distance": nearest_dist,
        "time_to_collision": ttc,
        "traffic_light_state": traffic_light,
        "lane_invasion": lane_invasion,
        "policy_inputs": policy_inputs,
        "policy_outputs": policy_outputs,
        "near_miss": near_miss,
        "crashed": collision,
        "confidence_score": confidence,
    }

    return {
        "confidence_score": confidence,
        "near_miss": near_miss,
        "crashed": collision,
        "low_confidence": confidence < CONFIDENCE_THRESHOLD,
        "failure_context": failure_context,
    }


if __name__ == "__main__":
    scenario = {"road_type": "intersection", "weather": "rain", "name": "test"}

    safe = {"speed": 5.0, "nearest_obstacle_distance": 20.0, "traffic_light": "Green",
            "lane_invasion": False, "collision": False}
    near = {"speed": 15.0, "nearest_obstacle_distance": 3.0, "traffic_light": "Red",
            "lane_invasion": False, "collision": False}
    crash = {"speed": 12.0, "nearest_obstacle_distance": 0.5, "traffic_light": "Red",
             "lane_invasion": True, "collision": True}

    for label, s in [("safe", safe), ("near", near), ("crash", crash)]:
        out = score(s, scenario, [0.5]*8, [0.5]*3)
        print(f"{label}: conf={out['confidence_score']:.2f} "
              f"near_miss={out['near_miss']} crashed={out['crashed']}")
