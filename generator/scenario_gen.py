# Calls Claude API on near-miss to produce 3 progressively harder scenario
# variants and applies the best one to the CARLA world.

import os
import json
import re
from anthropic import Anthropic
import carla

CLAUDE_MODEL = "claude-opus-4-7"
MAX_TOKENS = 1024

WEATHER_MAP = {
    "clear":      carla.WeatherParameters.ClearNoon,
    "rain":       carla.WeatherParameters.HardRainNoon,
    "fog":        carla.WeatherParameters.SoftRainNight,
    "night":      carla.WeatherParameters.ClearNight,
    "heavy_rain": carla.WeatherParameters.HardRainSunset,
}

_client = None


def _get_client():
    global _client
    if _client is not None:
        return _client
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    _client = Anthropic(api_key=api_key)
    return _client


def _strip_markdown(text):
    fenced = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


def _validate(variant):
    required = (
        "scenario_name", "weather", "num_vehicles", "num_pedestrians",
        "aggression_level", "speed_limit_kmh", "difficulty_rating",
        "what_makes_this_hard",
    )
    for field in required:
        if field not in variant:
            return False
    if variant["weather"] not in WEATHER_MAP:
        return False
    return True


def get_harder_scenarios(failure_context, current_scenario, agent_id, nhtsa_seed=None):
    prompt = f"""A self-driving car just nearly failed in CARLA Town05.
Real-world NHTSA seed: {nhtsa_seed or current_scenario.get('name', 'unknown')}
Current scenario: {json.dumps(current_scenario, default=str)}
Failure context: {json.dumps(failure_context, default=str)}
Agent ID: {agent_id}

Generate 3 progressively harder variants as a JSON array.
Return ONLY the JSON array, no markdown.
Each object must have:
- scenario_name: string
- weather: one of [clear, rain, fog, night, heavy_rain]
- num_vehicles: integer 5-30
- num_pedestrians: integer 0-20
- aggression_level: float 1-10
- speed_limit_kmh: integer
- difficulty_rating: float 1-10
- what_makes_this_hard: one sentence
"""
    raw = ""
    try:
        client = _get_client()
        msg = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = msg.content[0].text if msg.content else ""
        print(f"[scenario_gen] raw response (agent {agent_id}): {raw[:500]}")
        cleaned = _strip_markdown(raw)
        variants = json.loads(cleaned)
        if not isinstance(variants, list):
            print(f"[scenario_gen] response not a list, skipping")
            return []
        valid = [v for v in variants if _validate(v)]
        for v in valid:
            v.setdefault("road_type", current_scenario.get("road_type", "urban"))
            v.setdefault("spawn_point_index", current_scenario.get("spawn_point_index", 0))
            v.setdefault("agent_id", agent_id)
            v["nhtsa_source"] = False
        return valid
    except Exception as e:
        print(f"[scenario_gen] Claude API error (agent {agent_id}): {e}")
        return []


def apply_scenario_to_world(world, scenario):
    try:
        weather = WEATHER_MAP.get(scenario.get("weather", "clear"),
                                  carla.WeatherParameters.ClearNoon)
        world.set_weather(weather)
        return True
    except Exception as e:
        print(f"[scenario_gen] could not apply weather: {e}")
        return False


def pick_best(variants):
    if not variants:
        return None
    return max(variants, key=lambda v: v.get("difficulty_rating", 0))


if __name__ == "__main__":
    fake_failure = {
        "scenario_type": "intersection",
        "weather": "rain",
        "ego_speed": 8.0,
        "nearest_obstacle_distance": 2.5,
        "time_to_collision": 1.2,
        "near_miss": True,
        "crashed": False,
    }
    fake_current = {
        "agent_id": 1,
        "name": "rainy intersection",
        "weather": "rain",
        "road_type": "intersection",
        "num_vehicles": 8,
        "num_pedestrians": 3,
        "aggression_level": 5.0,
        "difficulty_rating": 4.0,
        "spawn_point_index": 0,
    }

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set; smoke test only validates module imports.")
    else:
        variants = get_harder_scenarios(fake_failure, fake_current, agent_id=1)
        print(f"got {len(variants)} valid variants")
        best = pick_best(variants)
        if best:
            print(f"best: {best['scenario_name']} "
                  f"(difficulty={best['difficulty_rating']})")
