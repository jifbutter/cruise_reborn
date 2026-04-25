# Entry point — runs the full CruiseLab adversarial simulation loop.
# Wires together seeder, environment, agent, critic, generator, learner, and dashboard state.

import sys
import os
import json
import time
import threading

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if not os.environ.get("ANTHROPIC_API_KEY"):
    raise ValueError("ANTHROPIC_API_KEY not set.")

from data.seeder import get_base_scenarios
from sim.car_agent import CarAgent
from sim.environment import SimEnvironment
from sim.renderer import Renderer
from critic.critic import Critic
from generator.scenario_gen import ScenarioGenerator
from learner.learner import Learner
from dashboard.app import create_app, sim_state

HISTORY_PATH = os.path.join(os.path.dirname(__file__), "scenario_history.json")
MAX_STEPS = 150
MIN_CONFIDENCE_TRIGGER = 0.4


def load_history():
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH) as f:
            return json.load(f)
    return []


def save_history(history):
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)


def scenario_from_variant(variant: dict, source="ai-generated") -> dict:
    return {
        "name": variant.get("scenario_name", "AI scenario"),
        "weather": variant.get("weather", "clear"),
        "road_type": variant.get("road_type", "highway"),
        "num_pedestrians": variant.get("num_pedestrians", 0),
        "difficulty_rating": variant.get("difficulty_rating", 5.0),
        "aggression_level": variant.get("aggression_level", 5.0),
        "source": source,
        "what_makes_this_hard": variant.get("what_makes_this_hard", ""),
    }


def run_episode(scenario, agent, critic, generator, learner, renderer,
                episode_num, history, scenario_queue, seed):
    critic.reset()
    env = SimEnvironment(scenario)
    obs = env.reset()

    min_conf = 1.0
    near_miss_fired = False
    outcome = "passed"
    last_failure_context = None

    sim_state["episode"] = episode_num
    sim_state["scenario"] = scenario

    source = scenario.get("source", "base")
    if source == "base":
        src_tag = f"NHTSA seed: {scenario.get('contributing_factor', scenario.get('road_type', 'base'))}"
    elif source == "user":
        src_tag = "user injected"
    else:
        src_tag = "AI generated"
    feed_msg = f"episode {episode_num} — {scenario['name']} ({src_tag})"
    sim_state["feed"].append({"text": feed_msg, "color": "green"})
    # Cap feed at 200 items
    if len(sim_state["feed"]) > 200:
        sim_state["feed"] = sim_state["feed"][-200:]
    print(f"\n[main] {feed_msg}")

    for step in range(MAX_STEPS):
        action = agent.act(obs, scenario)
        result = critic.evaluate(obs, action, scenario)

        conf = result["confidence_score"]
        nm = result["near_miss"]
        fc = result["failure_context"]

        sim_state["confidence"] = conf
        sim_state["near_miss"] = nm
        min_conf = min(min_conf, conf)

        if conf == 0.0:
            outcome = "crash"
            sim_state["feed"].append({"text": f"CRASH at step {step} — conf 0.0", "color": "red"})
            print(f"[main] CRASH at step {step}")
            break

        if (nm or conf < MIN_CONFIDENCE_TRIGGER) and not near_miss_fired:
            near_miss_fired = True
            outcome = "near-miss"
            last_failure_context = fc
            sim_state["near_misses"] = sim_state.get("near_misses", 0) + 1
            sim_state["feed"].append({"text": f"near-miss — conf {conf:.2f}", "color": "red"})
            print(f"[main] near-miss — conf {conf:.2f}")

            # Generate harder variants
            sim_state["feed"].append({"text": "calling Claude API → generating 3 harder variants...", "color": "purple"})
            print("[main] calling Claude API for scenario variants...")
            variants = generator.generate(fc, seed)
            for v in variants:
                s = scenario_from_variant(v)
                scenario_queue.append(s)
                sim_state["queue"].append(s)
                sim_state["feed"].append({
                    "text": f"queued: {s['name']} (diff {s.get('difficulty_rating','?')})",
                    "color": "purple"
                })

            # Update policy
            entry = learner.update(agent.policy, fc, episode_num)
            if entry:
                sim_state["policy_updates"] = sim_state.get("policy_updates", 0) + 1
                sim_state["learning_log"].append(entry)
                sim_state["feed"].append({
                    "text": f"policy update → {entry['reason']} — loss {entry['loss']}",
                    "color": "purple"
                })

        obs, reward, done, info = env.step(action)

        # Renderer
        running = renderer.render(obs, scenario, episode_num, conf, nm)
        if not running:
            env.close()
            return False

        if done:
            break

        time.sleep(0.05)

    env.close()
    hist_entry = {
        "episode": episode_num,
        "name": scenario["name"],
        "road_type": scenario.get("road_type", "highway"),
        "weather": scenario.get("weather", "clear"),
        "source": scenario.get("source", "base"),
        "min_confidence": round(min_conf, 4),
        "outcome": outcome,
    }
    history.append(hist_entry)
    save_history(history)
    sim_state["history"] = history
    sim_state["feed"].append({"text": f"episode {episode_num} complete — {outcome}", "color": "green"})
    print(f"[main] episode {episode_num} complete — {outcome}")
    return True


def main():
    history = load_history()
    seeds = get_base_scenarios()
    agent = CarAgent()
    critic = Critic()
    generator = ScenarioGenerator()
    learner = Learner()
    renderer = Renderer()

    # Base scenario queue from seeds
    scenario_queue = [
        {**s, "source": "base"} for s in seeds
    ]

    sim_state["feed"] = []
    sim_state["queue"] = list(scenario_queue)
    sim_state["history"] = history
    sim_state["learning_log"] = []
    sim_state["confidence"] = 1.0
    sim_state["near_miss"] = False
    sim_state["near_misses"] = 0
    sim_state["policy_updates"] = 0
    sim_state["episode"] = 0

    # Start Flask dashboard in background thread
    app = create_app()
    flask_thread = threading.Thread(target=lambda: app.run(port=5000, debug=False, use_reloader=False), daemon=True)
    flask_thread.start()
    print("[main] Dashboard running at http://localhost:5000")

    episode = 1
    current_seed_idx = 0

    while scenario_queue:
        scenario = scenario_queue.pop(0)
        sim_state["queue"] = list(scenario_queue)
        seed = seeds[current_seed_idx % len(seeds)]
        current_seed_idx += 1

        running = run_episode(scenario, agent, critic, generator, learner,
                              renderer, episode, history, scenario_queue, seed)
        if not running:
            break
        episode += 1
        time.sleep(0.5)

    renderer.close()
    print("[main] Simulation complete.")


if __name__ == "__main__":
    main()
