# One Process per ego agent — runs the full episode loop: spawn, drive,
# critique, escalate via Claude, push gradient.

import os
import time
import math
import traceback
import torch
import carla

import sim.carla_env as ce
from agents.ego_agent import (
    CarPolicy, load_or_init_policy, encode_state, policy_forward,
    outputs_to_control, spawn_ego_vehicle, get_speed, device, POLICY_PATH,
)
from camera.camera_manager import attach_all_sensors, destroy_sensors
from critic.critic import score
from generator.scenario_gen import (
    get_harder_scenarios, apply_scenario_to_world, pick_best,
)
from learner.learner import compute_gradient

EPISODE_MAX_STEPS = 600
TICK_SLEEP = 0.05


def _read_traffic_light(ego):
    try:
        if ego.is_at_traffic_light():
            tl = ego.get_traffic_light()
            if tl is not None:
                return str(tl.get_state()).split(".")[-1]
        return "None"
    except Exception:
        return "None"


def _count_pedestrians_visible(world, ego, radius=30.0):
    try:
        ego_loc = ego.get_location()
        walkers = world.get_actors().filter("walker.pedestrian.*")
        return sum(1 for w in walkers if w.get_location().distance(ego_loc) <= radius)
    except Exception:
        return 0


def _build_sensor_state(world, ego, sensor_state):
    speed = get_speed(ego)
    return {
        "speed": speed,
        "nearest_obstacle_distance": sensor_state.get("nearest_obstacle_distance", 50.0),
        "num_pedestrians_visible": _count_pedestrians_visible(world, ego),
        "lane_invasion": sensor_state.get("lane_invasion", False),
        "collision": sensor_state.get("collision", False),
        "traffic_light": _read_traffic_light(ego),
        "time_to_collision": (sensor_state.get("nearest_obstacle_distance", 50.0)
                              / max(speed, 0.1)),
    }


def _maybe_reload_policy(policy, mtime):
    try:
        if not os.path.exists(POLICY_PATH):
            return mtime
        new_mtime = os.path.getmtime(POLICY_PATH)
        if new_mtime > mtime:
            policy.load_state_dict(torch.load(POLICY_PATH, map_location=device, weights_only=True))
            return new_mtime
    except Exception as e:
        print(f"[worker] policy reload failed: {e}")
    return mtime


def run_episode(world, ego, policy, sensor_state, scenario, frame_queue, agent_id):
    last_failure = None
    for step in range(EPISODE_MAX_STEPS):
        sensors = _build_sensor_state(world, ego, sensor_state)
        state_vec = encode_state(sensors, scenario)
        outputs = policy_forward(policy, state_vec)
        try:
            ego.apply_control(outputs_to_control(outputs))
        except Exception as e:
            print(f"[worker {agent_id}] apply_control failed: {e}")
            break

        result = score(sensors, scenario, policy_inputs=state_vec, policy_outputs=outputs)

        if result["near_miss"] or result["crashed"] or result["low_confidence"]:
            last_failure = result["failure_context"]
            if result["crashed"]:
                break

        if step % 20 == 0:
            print(f"[worker {agent_id}] step {step} conf={result['confidence_score']:.2f} "
                  f"speed={sensors['speed']:.1f} dist={sensors['nearest_obstacle_distance']:.1f}")

        time.sleep(TICK_SLEEP)

    if last_failure is None:
        last_failure = {
            "scenario_name": scenario.get("name"),
            "near_miss": False, "crashed": False,
            "policy_inputs": encode_state(_build_sensor_state(world, ego, sensor_state),
                                          scenario),
            "policy_outputs": outputs,
        }
    return last_failure


def run_worker(agent_id, base_scenario, gradient_queue, frame_queue,
               activity_queue=None, status_dict=None, inject_dict=None):
    print(f"[worker {agent_id}] starting; scenario={base_scenario['name']}")
    policy = load_or_init_policy()
    policy_mtime = os.path.getmtime(POLICY_PATH) if os.path.exists(POLICY_PATH) else 0
    current_scenario = dict(base_scenario)
    episode = 0
    client = None

    while True:
        episode += 1
        actor_list = []
        npc_bundle = {"vehicles": [], "walkers": [], "walker_controllers": []}
        sensors = {}
        try:
            if inject_dict is not None and agent_id in inject_dict:
                pending = inject_dict.pop(agent_id, None)
                if pending and pending.get("prompt"):
                    fake_failure = {"user_inject_prompt": pending["prompt"],
                                     "near_miss": True}
                    variants = get_harder_scenarios(fake_failure, current_scenario,
                                                     agent_id, nhtsa_seed=pending["prompt"])
                    inject_best = pick_best(variants)
                    if inject_best is not None:
                        inject_best["agent_id"] = agent_id
                        inject_best.setdefault("road_type", current_scenario.get("road_type"))
                        inject_best.setdefault("spawn_point_index",
                                                current_scenario.get("spawn_point_index"))
                        inject_best["name"] = f"INJECT: {pending['prompt']}"
                        current_scenario = inject_best
                        if activity_queue is not None:
                            activity_queue.put({"agent_id": agent_id, "type": "user_inject",
                                                "scenario": pending["prompt"]})
            if client is None:
                client = ce.connect(retries=2)
            world = ce.load_town(client)
            spawn_point = ce.get_spawn_point(world, current_scenario["spawn_point_index"])
            ego = spawn_ego_vehicle(world, spawn_point)
            actor_list.append(ego)

            ce.set_weather(world, current_scenario.get("weather", "clear"))
            try:
                npc_bundle = ce.apply_scenario(client, world, current_scenario,
                                                spawn_exclude=[spawn_point.location])
            except Exception as e:
                print(f"[worker {agent_id}] apply_scenario partial failure: {e}")

            sensors, sensor_state = attach_all_sensors(world, ego, agent_id, frame_queue)

            if status_dict is not None:
                status_dict[agent_id] = {
                    "scenario": current_scenario.get("name"),
                    "episode": episode, "agent_id": agent_id,
                }
            if activity_queue is not None:
                activity_queue.put({"agent_id": agent_id, "type": "episode_start",
                                    "scenario": current_scenario.get("name"),
                                    "episode": episode})

            failure_context = run_episode(world, ego, policy, sensor_state,
                                           current_scenario, frame_queue, agent_id)

            if failure_context.get("near_miss") or failure_context.get("crashed"):
                if activity_queue is not None:
                    activity_queue.put({
                        "agent_id": agent_id,
                        "type": "near_miss" if not failure_context["crashed"] else "crash",
                        "scenario": current_scenario.get("name"),
                        "confidence": failure_context.get("confidence_score"),
                    })

                grads, info = compute_gradient(policy, failure_context, agent_id)
                if grads is not None:
                    gradient_queue.put({
                        "agent_id": agent_id,
                        "gradient": grads,
                        "loss": info["loss"],
                        "reason": info["signal"]["reason"],
                        "failure_context": failure_context,
                        "episode": episode,
                    })

                variants = get_harder_scenarios(failure_context, current_scenario,
                                                 agent_id)
                best = pick_best(variants)
                if best is not None:
                    best.setdefault("road_type", current_scenario.get("road_type"))
                    best.setdefault("spawn_point_index",
                                    current_scenario.get("spawn_point_index"))
                    best["agent_id"] = agent_id
                    best["name"] = best.get("scenario_name", best.get("name", "ai-generated"))
                    current_scenario = best
                    apply_scenario_to_world(world, current_scenario)
                    if activity_queue is not None:
                        activity_queue.put({
                            "agent_id": agent_id, "type": "ai_generated",
                            "scenario": best.get("scenario_name"),
                        })
            else:
                if activity_queue is not None:
                    activity_queue.put({"agent_id": agent_id, "type": "pass",
                                        "scenario": current_scenario.get("name")})

            policy_mtime = _maybe_reload_policy(policy, policy_mtime)

        except Exception as e:
            print(f"[worker {agent_id}] episode {episode} error: {e}")
            traceback.print_exc()
            time.sleep(2.0)
        finally:
            try:
                destroy_sensors(sensors)
            except Exception:
                pass
            ce.destroy_actors(client, actor_list)
            ce.destroy_actors(client, npc_bundle.get("walker_controllers", []))
            ce.destroy_actors(client, npc_bundle.get("walkers", []))
            ce.destroy_actors(client, npc_bundle.get("vehicles", []))
