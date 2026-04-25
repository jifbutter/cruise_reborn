# CruiseLab — AI-Native AV Adversarial Simulation

Autonomously red-teams a self-driving car AI. The system watches the car drive, detects near-failures, generates harder scenarios via Claude API, and updates the car's neural network policy — no human in the loop.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here   # Windows: set ANTHROPIC_API_KEY=your_key_here
python main.py
```

Open **http://localhost:5000** while the simulation runs.

## The Loop

1. Car drives a real NHTSA crash-seeded scenario
2. Critic scores confidence every timestep
3. On near-miss (conf < 0.4 or TTC < 2s): Claude generates 3 harder variants + updates policy weights
4. Harder scenario loads automatically — car improves or fails harder

## Inject a Scenario

Type in the dashboard text box, e.g.:
> foggy highway, truck cuts across 3 lanes at night

## Stack

`highway-env` · `pygame` · `torch` · `anthropic` · `flask` · `matplotlib`
