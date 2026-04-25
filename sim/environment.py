# Wraps highway-env to expose a simple step/reset interface for CruiseLab.
# Translates raw gym observations into the dict format the critic and agent expect.

import gymnasium as gym
import numpy as np
import highway_env  # noqa: F401 — registers envs as side effect


ROAD_TYPE_ENV = {
    "intersection": "intersection-v0",
    "highway": "highway-v0",
    "urban": "highway-v0",
    "construction": "highway-v0",
}

WEATHER_SPEED_PENALTY = {"clear": 1.0, "rain": 0.8, "fog": 0.6, "night": 0.9}


class SimEnvironment:
    def __init__(self, scenario: dict):
        self.scenario = scenario
        road_type = scenario.get("road_type", "highway")
        env_id = ROAD_TYPE_ENV.get(road_type, "highway-v0")

        self.env = gym.make(
            env_id,
            render_mode=None,
            config={
                "observation": {
                    "type": "Kinematics",
                    "features": ["x", "y", "vx", "vy", "heading", "presence"],
                    "vehicles_count": 5,
                    "normalize": False,
                },
                "action": {"type": "DiscreteMetaAction"},
                "vehicles_count": max(2, scenario.get("num_pedestrians", 0) + 2),
                "duration": 30,
                "policy_frequency": 5,
                "simulation_frequency": 15,
            },
        )
        self.done = False
        self.step_count = 0
        self._raw_obs = None
        self._info = {}

    def reset(self):
        obs, info = self.env.reset()
        self._raw_obs = obs
        self._info = info
        self.done = False
        self.step_count = 0
        return self._parse_obs(obs)

    def step(self, action_dict: dict):
        # Map continuous policy outputs to discrete highway-env actions.
        brake = action_dict.get("brake", 0.0)
        accel = action_dict.get("accel", 0.0)
        steer = action_dict.get("steer", 0.0)

        if brake > 0.55:
            discrete_action = 4  # SLOWER
        elif accel > 0.55:
            discrete_action = 3  # FASTER
        elif steer > 0.6:
            discrete_action = 2  # LANE_RIGHT
        elif steer < 0.3:
            discrete_action = 0  # LANE_LEFT
        else:
            discrete_action = 1  # IDLE

        obs, reward, terminated, truncated, info = self.env.step(discrete_action)
        self._raw_obs = obs
        self._info = info
        self.done = terminated or truncated
        self.step_count += 1
        return self._parse_obs(obs), reward, self.done, info

    def _parse_obs(self, obs):
        ego = obs[0] if len(obs) > 0 else np.zeros(6)
        others = obs[1:] if len(obs) > 1 else []

        ego_vx, ego_vy = float(ego[2]), float(ego[3])
        speed = float(np.sqrt(ego_vx ** 2 + ego_vy ** 2))

        # highway-env Kinematics with absolute=False: other-vehicle rows are
        # relative to ego, so use v[0]/v[1] directly as dx/dy.
        min_dist = 999.0
        min_ttc = 99.0
        for v in others:
            if len(v) >= 6 and float(v[5]) > 0.5:  # presence flag
                dx = float(v[0])   # relative x (positive = ahead of ego)
                dy = float(v[1])   # relative y (lane offset)
                dist = float(np.sqrt(dx ** 2 + dy ** 2))
                if dist < min_dist:
                    min_dist = dist
                    rel_vx = float(v[2])  # relative vx (negative = closing)
                    closing = max(0.0, -rel_vx)
                    min_ttc = min(99.0, dist / closing) if closing > 0.1 else 99.0

        if min_dist == 999.0:
            min_dist = 50.0  # no visible vehicle nearby
        weather_pen = WEATHER_SPEED_PENALTY.get(self.scenario.get("weather", "clear"), 1.0)
        return {
            "distance_to_obstacle": round(min_dist, 2),
            "speed": round(speed * weather_pen, 2),
            "num_pedestrians": self.scenario.get("num_pedestrians", 0),
            "time_to_collision": round(min_ttc, 2),
            "weather": self.scenario.get("weather", "clear"),
            "road_type": self.scenario.get("road_type", "highway"),
            "raw": obs,
        }

    def close(self):
        self.env.close()
