# Calls Claude API to compute a target output signal, then applies a PyTorch gradient step.
# Logs every update to learning_log in memory and saves policy.pth after each step.

import json
import os
import torch
import torch.nn as nn
import anthropic

if not os.environ.get("ANTHROPIC_API_KEY"):
    raise ValueError("ANTHROPIC_API_KEY not set.")

client = anthropic.Anthropic()

POLICY_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "policy.pth")

PROMPT_TEMPLATE = """A self-driving car's neural network just failed.
Inputs: [distance_to_obstacle, current_speed, weather_encoded,
         scenario_type_encoded, num_pedestrians, time_to_collision]
Outputs: [brake_intensity, acceleration, steer_magnitude]

At failure moment:
- Network inputs: {policy_inputs}
- Network outputs: {policy_outputs}
- What happened: speed {car_speed} km/h, {obstacle_type} at {distance_to_obstacle}m, TTC {time_to_collision}s
- Context: {scenario_type}, weather: {weather}

Return ONLY a JSON object, no other text:
{{
  "target_outputs": [float, float, float],
  "learning_rate": float,
  "reason": "one sentence — what the car should have done"
}}
target_outputs = what the correct outputs should have been (each 0.0-1.0).
learning_rate = between 0.001 and 0.05."""


class Learner:
    def __init__(self):
        self.learning_log = []

    def update(self, policy, failure_context: dict, episode: int) -> dict | None:
        prompt = PROMPT_TEMPLATE.format(
            policy_inputs=failure_context.get("policy_inputs", []),
            policy_outputs=failure_context.get("policy_outputs", []),
            car_speed=failure_context.get("car_speed", 0),
            obstacle_type=failure_context.get("obstacle_type", "vehicle"),
            distance_to_obstacle=failure_context.get("distance_to_obstacle", 0),
            time_to_collision=failure_context.get("time_to_collision", 0),
            scenario_type=failure_context.get("scenario_type", "unknown"),
            weather=failure_context.get("weather", "clear"),
        )

        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text
            print("[learner] Claude raw response:", raw)
            cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            data = json.loads(cleaned)
        except Exception as e:
            print(f"[learner] Error: {e}")
            return None

        try:
            target = torch.tensor(data["target_outputs"], dtype=torch.float32)
            inputs = failure_context.get("policy_inputs", [0.0] * 6)
            state_t = torch.tensor(inputs, dtype=torch.float32)

            policy.train()
            predicted = policy(state_t)
            loss_fn = nn.MSELoss()
            loss = loss_fn(predicted, target)

            lr = float(data.get("learning_rate", 0.01))
            optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            policy.eval()

            torch.save(policy.state_dict(), POLICY_PATH)
            loss_val = round(loss.item(), 4)
            print(f"[learner] Policy updated — loss {loss_val}  lr {lr}")
            print(f"[learner] Reason: {data.get('reason', '')}")

            entry = {
                "episode": episode,
                "scenario": failure_context.get("scenario_type", "unknown"),
                "outcome": "near-miss",
                "target_outputs": data["target_outputs"],
                "learning_rate": lr,
                "reason": data.get("reason", ""),
                "loss": loss_val,
            }
            self.learning_log.append(entry)
            return entry

        except Exception as e:
            print(f"[learner] Gradient step failed: {e}")
            return None
