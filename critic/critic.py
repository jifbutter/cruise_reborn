# Evaluates every simulation timestep and returns a confidence score plus near-miss flag.
# Pure Python — no Claude API calls; must run fast enough to keep the sim loop smooth.


class Critic:
    def __init__(self):
        self._prev_speed = None

    def evaluate(self, obs: dict, action: dict, scenario: dict) -> dict:
        dist = obs.get("distance_to_obstacle", 50.0)
        speed = obs.get("speed", 0.0)
        ttc = obs.get("time_to_collision", 99.0)
        weather = obs.get("weather", "clear")
        road_type = obs.get("road_type", "highway")
        num_peds = obs.get("num_pedestrians", 0)

        confidence = 1.0

        # Distance penalty — proportional below 15 m
        if dist < 15.0:
            confidence -= (15.0 - dist) / 15.0 * 0.5

        # Sudden deceleration > 0.4g (approximate from speed delta)
        sudden_decel = False
        if self._prev_speed is not None:
            delta = self._prev_speed - speed
            if delta > 0.4 * 9.8 * 0.2:  # 0.4g over one 0.2s step
                sudden_decel = True
                confidence -= 0.25
        self._prev_speed = speed

        # TTC penalty
        if ttc < 2.0:
            confidence -= (2.0 - ttc) / 2.0 * 0.4

        # Collision
        if dist <= 0.5:
            confidence = 0.0

        # Clamp
        confidence = max(0.0, min(1.0, confidence))

        near_miss = (ttc < 2.0) or sudden_decel or (dist < 4.0)

        obstacle_type = "vehicle"
        if num_peds > 0 and dist < 20.0:
            obstacle_type = "pedestrian"

        action_taken = "brake" if action.get("brake", 0) > 0.5 else \
                       "accelerate" if action.get("accel", 0) > 0.5 else "idle"

        return {
            "confidence_score": round(confidence, 4),
            "near_miss": near_miss,
            "failure_context": {
                "scenario_type": road_type,
                "weather": weather,
                "car_speed": round(speed, 2),
                "obstacle_type": obstacle_type,
                "distance_to_obstacle": round(dist, 2),
                "time_to_collision": round(ttc, 2),
                "action_taken": action_taken,
                "policy_inputs": action.get("policy_inputs", []),
                "policy_outputs": action.get("policy_outputs", []),
            },
        }

    def reset(self):
        self._prev_speed = None
