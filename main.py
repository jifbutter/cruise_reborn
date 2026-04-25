# Entry point for cruise_reborn — launches 5 worker processes, the gradient
# aggregator loop, and the Flask dashboard.

import os
import sys
import time
import json
import threading
from multiprocessing import Process, Queue, Manager

import torch

from data.seeder import get_base_scenarios
from agents.worker import run_worker
from agents.ego_agent import load_or_init_policy, POLICY_PATH
from learner.learner import aggregate_and_update, drain_queue, DEFAULT_LEARNING_RATE
from dashboard.app import create_app

AGGREGATE_INTERVAL = 10.0
HISTORY_PATH = "scenario_history.json"


def aggregator_loop(policy, optimizer, gradient_queue, learning_log, history_log):
    while True:
        time.sleep(AGGREGATE_INTERVAL)
        batch = drain_queue(gradient_queue)
        if not batch:
            continue
        try:
            summary = aggregate_and_update(policy, optimizer, batch)
            if summary is None:
                continue
            entry = {
                "timestamp": time.time(),
                "avg_loss": summary["avg_loss"],
                "contributing_agents": summary["contributing_agents"],
                "n_gradients": summary["n_gradients"],
                "reasons": summary["reasons"],
            }
            learning_log.append(entry)
            for item in batch:
                history_log.append({
                    "timestamp": time.time(),
                    "agent_id": item["agent_id"],
                    "episode": item.get("episode"),
                    "loss": item.get("loss"),
                    "reason": item.get("reason"),
                    "failure_context": _shrink(item.get("failure_context")),
                })
            try:
                with open(HISTORY_PATH, "w") as f:
                    json.dump(list(history_log)[-500:], f, default=str)
            except Exception as e:
                print(f"[main] could not persist history: {e}")
            print(f"[main] policy updated; agents={summary['contributing_agents']} "
                  f"avg_loss={summary['avg_loss']:.4f}")
        except Exception as e:
            print(f"[main] aggregation failed: {e}")


def _shrink(failure_context):
    if not failure_context:
        return None
    return {
        k: failure_context.get(k)
        for k in ("scenario_name", "scenario_type", "weather", "ego_speed",
                  "nearest_obstacle_distance", "time_to_collision",
                  "near_miss", "crashed", "confidence_score")
    }


def _cleanup_world():
    try:
        import carla
        from sim.carla_env import connect, load_town
        client = connect(retries=1, timeout=20.0)
        world = load_town(client)
        victims = []
        for f in ("vehicle.*", "walker.*", "sensor.*", "controller.*"):
            victims.extend(world.get_actors().filter(f))
        if victims:
            client.apply_batch([carla.command.DestroyActor(a) for a in victims])
            print(f"[main] cleaned {len(victims)} leaked actors from prior runs")
    except Exception as e:
        print(f"[main] startup cleanup skipped: {e}")


def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    _cleanup_world()
    scenarios = get_base_scenarios()
    print(f"[main] loaded {len(scenarios)} base scenarios")

    manager = Manager()
    gradient_queue = Queue()
    frame_queue = Queue(maxsize=200)
    activity_queue = manager.Queue()
    status_dict = manager.dict()
    learning_log = manager.list()
    history_log = manager.list()
    activity_log = manager.list()
    inject_dict = manager.dict()

    def _spawn_worker(scenario):
        p = Process(
            target=run_worker,
            args=(scenario["agent_id"], scenario, gradient_queue, frame_queue,
                  activity_queue, status_dict, inject_dict),
            daemon=True,
        )
        p.start()
        return p

    workers = {}
    for scenario in scenarios:
        workers[scenario["agent_id"]] = (_spawn_worker(scenario), scenario)
        print(f"[main] started worker {scenario['agent_id']} "
              f"(pid={workers[scenario['agent_id']][0].pid})")

    def _watchdog():
        while True:
            time.sleep(15.0)
            for aid, (proc, sc) in list(workers.items()):
                if not proc.is_alive():
                    print(f"[main] worker {aid} died (exit={proc.exitcode}); respawning")
                    workers[aid] = (_spawn_worker(sc), sc)

    threading.Thread(target=_watchdog, daemon=True).start()

    policy = load_or_init_policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=DEFAULT_LEARNING_RATE)

    app = create_app(
        frame_queue=frame_queue,
        gradient_queue=gradient_queue,
        activity_queue=activity_queue,
        status_dict=status_dict,
        learning_log=learning_log,
        history_log=history_log,
        activity_log=activity_log,
        inject_dict=inject_dict,
    )
    threading.Thread(
        target=app.run,
        kwargs={"host": "0.0.0.0", "port": 5000, "debug": False,
                "use_reloader": False, "threaded": True},
        daemon=True,
    ).start()
    print("[main] dashboard at http://localhost:5000")

    try:
        aggregator_loop(policy, optimizer, gradient_queue, learning_log, history_log)
    except KeyboardInterrupt:
        print("[main] shutting down...")
    finally:
        for aid, (p, _) in workers.items():
            try:
                p.terminate()
                p.join(timeout=2.0)
            except Exception:
                pass


if __name__ == "__main__":
    main()
