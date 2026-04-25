# Defines CarPolicy (8 -> 64 -> 32 -> 3 PyTorch network) and the ego vehicle
# spawn + control helpers. Shared weights via policy.pth.

import os
import math
import random
import torch
import torch.nn as nn
import carla

POLICY_PATH = "policy.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CarPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, state):
        return torch.sigmoid(self.net(state))


def init_weak_policy(seed=42):
    torch.manual_seed(seed)
    policy = CarPolicy().to(device)
    with torch.no_grad():
        final = policy.net[-1]
        final.bias[0] = 0.7   # bias throttle high (over-eager)
        final.bias[1] = -0.8  # bias brake low (slow to brake)
        final.bias[2] = 0.0   # neutral steer
    return policy


def load_or_init_policy(path=POLICY_PATH):
    policy = CarPolicy().to(device)
    if os.path.exists(path):
        try:
            policy.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            return policy
        except Exception as e:
            print(f"[ego_agent] could not load {path}: {e}; reinitializing weak policy")
    policy = init_weak_policy()
    try:
        torch.save(policy.state_dict(), path)
    except Exception as e:
        print(f"[ego_agent] could not save initial {path}: {e}")
    return policy


def save_policy(policy, path=POLICY_PATH):
    try:
        torch.save(policy.state_dict(), path)
    except Exception as e:
        print(f"[ego_agent] could not save {path}: {e}")


WEATHER_ENCODE = {"clear": 0.0, "rain": 0.25, "fog": 0.5, "night": 0.75, "heavy_rain": 1.0}
SCENARIO_ENCODE = {"intersection": 0.0, "highway": 0.33, "urban": 0.66, "construction": 1.0}
TRAFFIC_LIGHT_ENCODE = {"Green": 0.0, "Yellow": 0.5, "Red": 1.0, "None": -1.0, None: -1.0}


def encode_state(sensor_dict, scenario):
    return [
        min(1.0, sensor_dict.get("nearest_obstacle_distance", 50.0) / 50.0),
        min(1.0, sensor_dict.get("speed", 0.0) / 30.0),
        WEATHER_ENCODE.get(scenario.get("weather", "clear"), 0.0),
        SCENARIO_ENCODE.get(scenario.get("road_type", "urban"), 0.66),
        min(1.0, sensor_dict.get("num_pedestrians_visible", 0) / 10.0),
        min(1.0, sensor_dict.get("time_to_collision", 10.0) / 10.0),
        1.0 if sensor_dict.get("lane_invasion") else 0.0,
        TRAFFIC_LIGHT_ENCODE.get(sensor_dict.get("traffic_light"), -1.0),
    ]


def policy_forward(policy, state_list):
    inputs = torch.tensor(state_list, dtype=torch.float32, device=device)
    with torch.no_grad():
        outputs = policy(inputs)
    return outputs.cpu().tolist()


def outputs_to_control(outputs):
    return carla.VehicleControl(
        throttle=float(max(0.0, min(1.0, outputs[0]))),
        brake=float(max(0.0, min(1.0, outputs[1]))),
        steer=float(max(-1.0, min(1.0, outputs[2] * 2.0 - 1.0))),
    )


def spawn_ego_vehicle(world, spawn_point, blueprint_filter="vehicle.tesla.model3"):
    blueprint_library = world.get_blueprint_library()
    candidates = blueprint_library.filter(blueprint_filter)
    if not candidates:
        candidates = blueprint_library.filter("vehicle.*")
    bp = random.choice(candidates)
    if bp.has_attribute("color"):
        bp.set_attribute("color", "0, 100, 255")
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "ego")

    actor = world.try_spawn_actor(bp, spawn_point)
    if actor is None:
        for sp in world.get_map().get_spawn_points():
            actor = world.try_spawn_actor(bp, sp)
            if actor is not None:
                break
    if actor is None:
        raise RuntimeError("could not spawn ego vehicle at any spawn point")
    return actor


def get_speed(vehicle):
    v = vehicle.get_velocity()
    return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


if __name__ == "__main__":
    print(f"device = {device}")
    policy = load_or_init_policy()
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"CarPolicy initialized; params={n_params}")

    dummy_state = [0.5] * 8
    out = policy_forward(policy, dummy_state)
    print(f"forward pass output (throttle, brake, steer_norm): {out}")

    control = outputs_to_control(out)
    print(f"as carla.VehicleControl: throttle={control.throttle:.3f} "
          f"brake={control.brake:.3f} steer={control.steer:.3f}")
