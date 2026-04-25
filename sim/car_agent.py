# Defines the CarPolicy neural network and the CarAgent that wraps it.
# Intentional baked-in weaknesses make early episodes fail so the learner can fix them.

import os
import torch
import torch.nn as nn
import numpy as np


class CarPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, state):
        return torch.sigmoid(self.net(state))


def _init_weak_weights(policy):
    # Bias the network toward hesitation and slow braking to create demo failure modes.
    with torch.no_grad():
        for layer in policy.net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=0.05)
                nn.init.constant_(layer.bias, -0.3)
        # Output layer: suppress brake, boost accel slightly, dampen steer
        last = policy.net[-1]
        last.bias.data = torch.tensor([-0.6, 0.2, -0.2])


POLICY_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "policy.pth")

SCENARIO_TYPE_MAP = {
    "intersection": 0.2,
    "highway": 0.5,
    "urban": 0.7,
    "construction": 0.9,
}

WEATHER_MAP = {
    "clear": 0.0,
    "rain": 0.4,
    "fog": 0.7,
    "night": 0.9,
}


class CarAgent:
    def __init__(self):
        self.policy = CarPolicy()
        if os.path.exists(POLICY_PATH):
            self.policy.load_state_dict(torch.load(POLICY_PATH, weights_only=True))
            print("[car_agent] Loaded existing policy weights.")
        else:
            _init_weak_weights(self.policy)
            print("[car_agent] Initialized weak baseline weights.")
        self.policy.eval()

    def build_state(self, obs, scenario):
        dist = float(obs.get("distance_to_obstacle", 30.0))
        speed = float(obs.get("speed", 0.0))
        weather_enc = WEATHER_MAP.get(scenario.get("weather", "clear"), 0.0)
        road_enc = SCENARIO_TYPE_MAP.get(scenario.get("road_type", "highway"), 0.5)
        num_peds = float(obs.get("num_pedestrians", 0))
        ttc = float(obs.get("time_to_collision", 99.0))
        return [dist / 50.0, speed / 30.0, weather_enc, road_enc,
                min(num_peds, 5) / 5.0, min(ttc, 10.0) / 10.0]

    def act(self, obs, scenario):
        state = self.build_state(obs, scenario)
        state_t = torch.tensor(state, dtype=torch.float32)
        with torch.no_grad():
            outputs = self.policy(state_t).tolist()
        brake, accel, steer = outputs
        return {"brake": brake, "accel": accel, "steer": steer,
                "policy_inputs": state, "policy_outputs": outputs}
