# Calls Claude API for the per-failure learning signal, computes per-agent
# gradients, and aggregates them into the shared policy.

import os
import json
import re
import torch
import torch.nn as nn
from anthropic import Anthropic
from agents.ego_agent import device, save_policy, POLICY_PATH

CLAUDE_MODEL = "claude-opus-4-7"
MAX_TOKENS = 512
DEFAULT_LEARNING_RATE = 0.01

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


def get_claude_learning_signal(failure_context, agent_id, scenario_name):
    prompt = f"""A self-driving car neural network failed in CARLA simulation.
8 inputs: [distance, speed, weather, scenario_type, pedestrians, ttc, lane_invasion, traffic_light]
3 outputs: [throttle, brake, steer_normalized]

At failure:
- Inputs: {failure_context.get('policy_inputs')}
- Outputs: {failure_context.get('policy_outputs')}
- What happened: {failure_context}
- Agent: {agent_id}, Scenario: {scenario_name}

Return ONLY JSON:
{{
  "target_outputs": [float, float, float],
  "learning_rate": float,
  "reason": "one sentence"
}}
learning_rate between 0.001 and 0.05.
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
        print(f"[learner] raw response (agent {agent_id}): {raw[:300]}")
        cleaned = _strip_markdown(raw)
        parsed = json.loads(cleaned)
        if not isinstance(parsed.get("target_outputs"), list) or len(parsed["target_outputs"]) != 3:
            raise ValueError("target_outputs must be 3-element list")
        lr = float(parsed.get("learning_rate", DEFAULT_LEARNING_RATE))
        lr = max(0.001, min(0.05, lr))
        return {
            "target_outputs": [float(x) for x in parsed["target_outputs"]],
            "learning_rate": lr,
            "reason": str(parsed.get("reason", "")),
        }
    except Exception as e:
        print(f"[learner] Claude API error (agent {agent_id}): {e}")
        return _fallback_learning_signal(failure_context)


def _fallback_learning_signal(failure_context):
    if failure_context.get("crashed") or failure_context.get("near_miss"):
        target = [0.0, 1.0, 0.5]
        reason = "fallback: brake hard, neutral steer (no Claude available)"
    else:
        target = [0.3, 0.0, 0.5]
        reason = "fallback: gentle throttle, no brake (no Claude available)"
    return {"target_outputs": target, "learning_rate": DEFAULT_LEARNING_RATE,
            "reason": reason}


def compute_gradient(policy, failure_context, agent_id):
    if not failure_context.get("policy_inputs"):
        return None, None
    signal = get_claude_learning_signal(
        failure_context, agent_id,
        failure_context.get("scenario_name", "unknown"),
    )

    inputs = torch.tensor(failure_context["policy_inputs"],
                          dtype=torch.float32, device=device)
    target = torch.tensor(signal["target_outputs"],
                          dtype=torch.float32, device=device)

    policy.zero_grad()
    predicted = policy(inputs)
    loss = nn.MSELoss()(predicted, target)
    loss.backward()

    grads = {name: param.grad.detach().clone().cpu()
             for name, param in policy.named_parameters()
             if param.grad is not None}
    policy.zero_grad()

    return grads, {"loss": float(loss.item()), "signal": signal}


def aggregate_and_update(policy, optimizer, grad_batch, path=POLICY_PATH):
    if not grad_batch:
        return None

    averaged = {}
    for name in grad_batch[0]["gradient"]:
        stacked = torch.stack([g["gradient"][name].to(device) for g in grad_batch])
        averaged[name] = stacked.mean(dim=0)

    optimizer.zero_grad()
    for name, param in policy.named_parameters():
        if name in averaged:
            param.grad = averaged[name]
    optimizer.step()
    save_policy(policy, path)

    avg_loss = sum(g.get("loss", 0.0) for g in grad_batch) / len(grad_batch)
    contributing_agents = sorted({g["agent_id"] for g in grad_batch})
    reasons = [g.get("reason") for g in grad_batch if g.get("reason")]
    return {
        "avg_loss": avg_loss,
        "contributing_agents": contributing_agents,
        "n_gradients": len(grad_batch),
        "reasons": reasons,
    }


def drain_queue(gradient_queue):
    batch = []
    while True:
        try:
            batch.append(gradient_queue.get_nowait())
        except Exception:
            break
    return batch


if __name__ == "__main__":
    from agents.ego_agent import load_or_init_policy

    policy = load_or_init_policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=DEFAULT_LEARNING_RATE)

    fake_failure = {
        "policy_inputs": [0.1, 0.5, 0.25, 0.0, 0.3, 0.12, 0.0, 1.0],
        "policy_outputs": [0.7, 0.2, 0.5],
        "scenario_name": "rainy intersection",
        "near_miss": True,
        "crashed": False,
    }

    grads, info = compute_gradient(policy, fake_failure, agent_id=1)
    if grads is None:
        print("no gradient computed (failure_context missing inputs)")
    else:
        print(f"computed gradient over {len(grads)} params; loss={info['loss']:.4f}")
        print(f"reason: {info['signal']['reason']}")

        batch = [{"agent_id": 1, "gradient": grads,
                  "loss": info["loss"], "reason": info["signal"]["reason"]}]
        summary = aggregate_and_update(policy, optimizer, batch)
        print(f"aggregated: {summary}")
        print(f"policy.pth exists: {os.path.exists(POLICY_PATH)}")
