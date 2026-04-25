# Calls Claude API to generate 3 progressively harder scenario variants on near-miss.
# Always logs raw Claude response before parsing; returns [] on any failure.

import json
import anthropic
import os

if not os.environ.get("ANTHROPIC_API_KEY"):
    raise ValueError("ANTHROPIC_API_KEY not set.")

client = anthropic.Anthropic()

PROMPT_TEMPLATE = """A self-driving car just nearly failed in this real-world-seeded scenario:
Scenario type: {scenario_type}
Weather: {weather}
What happened: speed {car_speed} km/h, obstacle {obstacle_type} at {distance_to_obstacle}m, TTC {time_to_collision}s, action taken: {action_taken}
Original NHTSA seed: {seed_description}

Generate 3 progressively harder variants of this scenario as a JSON array.
Return ONLY the JSON array, no other text, no markdown backticks.
Each object must have exactly these fields:
- scenario_name: string
- weather: one of [clear, rain, fog, night]
- road_type: one of [intersection, highway, urban, construction]
- obstacles: list of strings describing each obstacle and behavior
- num_pedestrians: integer
- speed_limit_kmh: integer
- aggression_level: float 1-10
- difficulty_rating: float 1-10
- what_makes_this_hard: one sentence"""


class ScenarioGenerator:
    def generate(self, failure_context: dict, seed: dict) -> list:
        prompt = PROMPT_TEMPLATE.format(
            scenario_type=failure_context.get("scenario_type", "unknown"),
            weather=failure_context.get("weather", "clear"),
            car_speed=failure_context.get("car_speed", 0),
            obstacle_type=failure_context.get("obstacle_type", "vehicle"),
            distance_to_obstacle=failure_context.get("distance_to_obstacle", 0),
            time_to_collision=failure_context.get("time_to_collision", 0),
            action_taken=failure_context.get("action_taken", "unknown"),
            seed_description=seed.get("name", "unknown crash pattern"),
        )

        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text
            print("[scenario_gen] Claude raw response:", raw)
            cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            variants = json.loads(cleaned)
            if not isinstance(variants, list):
                print("[scenario_gen] Unexpected format — expected list.")
                return []
            return variants[:3]
        except Exception as e:
            print(f"[scenario_gen] Error: {e}")
            return []
