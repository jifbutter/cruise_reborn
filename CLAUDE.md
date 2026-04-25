# CruiseLab — AI-Native AV Adversarial Simulation

## What This Is
A Python simulation platform that autonomously red-teams self-driving car AI.
Instead of engineers manually writing test scenarios, the system watches a car
AI drive, detects near-failures and uncertainty, and automatically generates
harder scenarios targeting exactly those weak spots. When the car fails, it
updates its neural network policy weights to do better next time.

This is an AI-native reimagining of Cruise (YC W2014) — built for a 36-hour
hackathon. The core insight: Cruise did simulation manually. We make it
autonomous, adversarial, and self-improving.

---

## The Pitch (one paragraph)
Waymo spent a decade and billions building a text-promptable simulation engine
internally. Cruise had WorldGen and Matrix — powerful tools, but every scenario
was hand-written by engineers. We built the open, accessible version: a system
that starts from real NHTSA crash data, automatically finds where an AV policy
fails, generates harder variants of those exact failures, and updates the car's
neural network policy in real time — no human in the loop.

---

## The Core Loop (build this first, nothing else)
1. Seed base scenarios from real NHTSA crash data (top 5 crash patterns)
2. Car AI drives through a scenario in simulation
3. Critic watches every timestep — outputs confidence score + near-miss flag
4. When confidence < 0.4 OR near-miss detected, TWO things happen:
   a. Scenario Generator calls Claude API → 3 harder variants as JSON
   b. Learner calls Claude API → targeted neural network weight update
5. Car's policy.pth is updated and saved
6. Next harder scenario loads automatically
7. Loop repeats — car faces harder scenarios while its policy improves
8. Dashboard at localhost:5000 shows everything live

---

## Tech Stack — do not deviate from this
- Python 3.10+
- highway-env (simulation — pip installable, built exactly for AV research)
- pygame (rendering — 2D top-down view)
- torch (PyTorch — tiny neural network policy)
- anthropic (Claude API — scenario generation + learning signal)
- numpy (math)
- matplotlib (graphs rendered to base64 for dashboard)
- flask (web dashboard)
- pandas (reading NHTSA CSV)

Do NOT use: TypeScript, React, Docker, databases, scikit-learn, TensorFlow,
or any ML framework other than PyTorch.

---

## File Structure — create this exactly before writing any code
```
cruiselab/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── policy.pth                   # saved neural network weights (auto-created)
├── scenario_history.json        # saved run history (auto-created)
├── main.py                      # entry point — runs the full loop
├── data/
│   ├── __init__.py
│   ├── seeder.py                # reads NHTSA CSV, extracts top crash patterns
│   └── nhtsa_crashes.csv        # downloaded NHTSA crash data
├── sim/
│   ├── __init__.py
│   ├── environment.py           # highway-env wrapper
│   ├── car_agent.py             # rule-based driver + PyTorch policy network
│   └── renderer.py              # pygame rendering — detailed cars, stick figure
│                                # pedestrian, danger zone ring, labels
├── critic/
│   ├── __init__.py
│   └── critic.py                # confidence scoring, near-miss detection
├── generator/
│   ├── __init__.py
│   └── scenario_gen.py          # Claude API — generates harder scenario variants
├── learner/
│   ├── __init__.py
│   └── learner.py               # Claude API — returns weight update signal,
│                                # applies PyTorch gradient step
└── dashboard/
    ├── __init__.py
    ├── app.py                   # Flask app
    └── templates/
        └── index.html           # full dashboard — all panels
```

---

## The Neural Network Policy (car_agent.py)

The car's decision-making is a small 2-layer PyTorch network:

```python
import torch
import torch.nn as nn

class CarPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3)
        )

    def forward(self, state):
        return torch.sigmoid(self.net(state))

# 6 inputs:
# [distance_to_obstacle, current_speed, weather_encoded,
#  scenario_type_encoded, num_pedestrians_visible, time_to_collision]

# 3 outputs:
# [brake_intensity (0-1), acceleration (0-1), steer_magnitude (0-1)]
```

Save weights after every policy update:
```python
torch.save(policy.state_dict(), 'policy.pth')
```

Load at startup if file exists:
```python
if os.path.exists('policy.pth'):
    policy.load_state_dict(torch.load('policy.pth'))
```

The network automatically handles situational context through its inputs —
no separate parameter dicts needed for intersection vs highway vs construction.
The scenario_type_encoded input tells it what context it is in.

### Baked-in weaknesses (intentional — do NOT fix these in code)
The initial weights should produce a car that:
- Hesitates too long at intersections → gets rear-ended
- Doesn't react fast enough to blind spot obstacles during merges
- Brakes late when pedestrian appears from occlusion behind parked car
- Merges onto highway with too small a gap at speed

These weaknesses make the demo work — the critic finds them, the learner
fixes them over episodes. Initialize weights to make these failure modes exist.

---

## NHTSA Data Seeding (data/seeder.py)
Download NHTSA crash data CSV from:
https://www.nhtsa.gov/research-data/fatality-analysis-reporting-system-fars

Parse with pandas. Extract the top 5 crash patterns ranked by frequency,
filtering by weather + road type + contributing factor combinations.

Return a list of 5 scenario seed dicts:
```python
{
    "name": "rainy intersection — failure to yield",
    "weather": "rain",
    "road_type": "intersection",
    "contributing_factor": "failure_to_yield",
    "frequency": 847,
    "nhtsa_source": True
}
```

These seeds become the base scenarios. Scenario generator uses them:
"Here is a real crash pattern from NHTSA data: {seed}. Generate 3
progressively harder variants of this specific real-world scenario."

---

## The Critic (critic/critic.py)
Pure Python — no Claude API calls here. Fast, runs every timestep.

Outputs:
```python
{
    "confidence_score": float,      # 0.0 to 1.0
    "near_miss": bool,              # True if TTC < 2s or sudden decel
    "failure_context": {
        "scenario_type": str,
        "weather": str,
        "car_speed": float,
        "obstacle_type": str,
        "distance_to_obstacle": float,
        "time_to_collision": float,
        "action_taken": str,
        "policy_inputs": list,      # the 6 network inputs at this moment
        "policy_outputs": list      # the 3 network outputs at this moment
    }
}
```

Confidence score logic:
- Start at 1.0 each timestep
- Subtract proportionally as distance_to_obstacle drops below 15m
- Subtract on sudden deceleration > 0.4g
- Subtract sharply when TTC < 2 seconds
- Return 0.0 on collision

---

## The Scenario Generator (generator/scenario_gen.py)
Calls Claude API. Takes failure_context + NHTSA seed. Returns 3 harder variants.

Prompt template:
```
A self-driving car just nearly failed in this real-world-seeded scenario:
Scenario type: {scenario_type}
Weather: {weather}
What happened: {failure_context summary}
Original NHTSA seed: {seed description}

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
- what_makes_this_hard: one sentence
```

Always parse with json.loads(). Wrap in try/except. Return [] on failure.
Always log raw Claude response before parsing.

---

## The Learner (learner/learner.py)
Calls Claude API. Takes failure_context + current policy state.
Returns a weight update signal. Applies a PyTorch gradient step.

Prompt template:
```
A self-driving car's neural network just failed.
Inputs: [distance_to_obstacle, current_speed, weather_encoded,
         scenario_type_encoded, num_pedestrians, time_to_collision]
Outputs: [brake_intensity, acceleration, steer_magnitude]

At failure moment:
- Network inputs: {policy_inputs}
- Network outputs: {policy_outputs}
- What happened: {failure_context summary}
- Context: {scenario_type}, weather: {weather}

Return ONLY a JSON object, no other text:
{
  "target_outputs": [float, float, float],
  "learning_rate": float,
  "reason": "one sentence — what the car should have done"
}
target_outputs = what the correct outputs should have been.
learning_rate = between 0.001 and 0.05.
```

Apply the update:
```python
target = torch.tensor(response["target_outputs"])
predicted = policy(torch.tensor(failure_context["policy_inputs"]))
loss = nn.MSELoss()(predicted, target)
optimizer = torch.optim.Adam(policy.parameters(),
                             lr=response["learning_rate"])
optimizer.zero_grad()
loss.backward()
optimizer.step()
torch.save(policy.state_dict(), 'policy.pth')
```

Append to learning_log in memory:
```python
{
    "episode": int,
    "scenario": str,
    "outcome": str,
    "target_outputs": list,
    "learning_rate": float,
    "reason": str,
    "loss": float
}
```

---

## The Renderer (sim/renderer.py)
pygame — 2D top-down view. This is what judges see.

### Car drawing
Each car must have:
- Rounded rectangle body
- Windshield highlight (semi-transparent lighter rect at front)
- Rear window (darker rect)
- Front headlights (two small white ellipses)
- Rear brake lights (two small red ellipses)
- Side window strip
- Label underneath ("your AI car", "obstacle", "merging", "stopped")
- Ego car has "AI" text on roof

Colors:
- Ego car: #1a5fa8 blue, rgba(180,220,255,0.9) headlights
- Obstacle: #c0392b red, rgba(255,200,100,0.8) headlights
- Neutral: #4a5568 gray
- Aggressive/merging: #6a3d8a purple

### Pedestrian drawing
Animated stick figure — circle head, body line, arm lines, leg lines that
swing with sin wave when walking. Color: #f5c842. Label "pedestrian" below.

### Road designs
Intersection: box junction, lane markings, 3-circle traffic light, sidewalks
Highway: 3 lanes, dashed center lines, solid edges, guardrail suggestion
Urban: parked cars on sides, crosswalk stripes, narrow lanes, truck blocking
Construction: orange/white barriers, warning zone shading, reduced lane width

### Danger zone (appears on near-miss)
- Dashed red ring (radius 46px) around obstacle
- Red semi-transparent fill inside
- "DANGER ZONE" text above ring, fades in with alpha
- Ring pulses slightly

### HUD overlay
Top: dark gradient bar — episode + scenario name (left), confidence pill +
near-miss pill (right)
Bottom: dark gradient bar — color legend (left), confidence bar fill (right)

---

## The Dashboard (dashboard/app.py + index.html)
Flask, single HTML page, dark background. Polls every 2 seconds.

### Panels (all visible, no tabs, no scrolling between sections)

1. Live simulation — pygame window or embedded canvas
   Below it: inject scenario text box + button

2. Live activity feed — plain English, color coded
   red=near-miss, purple=AI/Claude, green=pass/system, teal=user

3. Current scenario box — name, weather, road, difficulty, progress bar
   Queued scenarios below — up to 3, with difficulty and badge

4. Stats row — 4 cards: confidence / near-misses / episode / policy updates

5. Scenario history table — name / type badge / min conf / outcome badge
   Types: base (green) / ai-generated (purple) / user (teal)
   Outcomes: passed (green) / near-miss (amber) / crash (red)

6. Weakness profile — bar chart, failure rate by scenario type

7. Policy update log — full-width bottom strip, every weight update in plain
   English with episode, scenario, reason, loss value

### Flask endpoints
- GET /        → index.html
- GET /status  → JSON sim state
- GET /feed    → JSON last 20 feed items
- GET /queue   → JSON queued scenarios
- GET /history → JSON scenario history
- GET /learning → JSON policy log
- GET /graph   → base64 PNG confidence graph
- POST /inject → {prompt: string} → queues user scenario

---

## Build Order — follow exactly, verify each step before moving on

1. File structure + requirements.txt
   Verify: pip install -r requirements.txt completes

2. data/seeder.py + download NHTSA CSV
   Verify: get_base_scenarios() returns 5 dicts

3. sim/car_agent.py + sim/environment.py
   Verify: car moves in highway-env, policy network initializes

4. sim/renderer.py
   Verify: all 4 road types render, cars look detailed, pedestrian animates

5. critic/critic.py
   Verify: confidence score prints to terminal, near_miss fires correctly

6. generator/scenario_gen.py
   Verify: Claude API returns valid JSON array of 3 scenarios

7. learner/learner.py
   Verify: policy.pth created/updated, learning_log has entry, loss printed

8. main.py — wire everything together
   Verify: 3 full episodes complete in terminal with near-misses triggering both
   generation and learning

9. dashboard/app.py + index.html
   Verify: localhost:5000 loads, all panels show data, inject works live

10. Polish + end-to-end demo run
    Verify: full demo flow works exactly as described in demo section below

---

## Hard Rules — never break these
- No features beyond what is listed here
- No ML other than the PyTorch policy network
- No database — in-memory + JSON files only
- No user authentication
- No file over 300 lines
- 2-sentence comment at top of every file
- Claude API only in scenario_gen.py and learner.py
- Always try/except around Claude API calls
- Always log raw Claude response before json.loads()
- Always save policy.pth after every weight update
- Always update scenario_history.json after every episode

---

## Claude API Usage
```python
import anthropic, json, os

client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1000,
    messages=[{"role": "user", "content": your_prompt}]
)
raw = response.content[0].text
print("Claude raw response:", raw)
result = json.loads(raw)
```

---

## requirements.txt
```
highway-env
pygame
torch
anthropic
numpy
matplotlib
flask
pandas
```

---

## Environment Variables
```
ANTHROPIC_API_KEY=your_key_here
```
Raise at startup if missing:
```python
if not os.environ.get("ANTHROPIC_API_KEY"):
    raise ValueError("ANTHROPIC_API_KEY not set.")
```

---

## The Demo (exact flow for judges)

1. Judge opens localhost:5000
2. Pygame sim running — blue AI car in rainy intersection
3. Feed: "episode 1 — rainy intersection (NHTSA seed: failure to yield)"
4. Car approaches red obstacle — danger zone ring appears on screen
5. Feed: "near-miss — conf 0.31"
6. Feed: "calling Claude API → generating 3 harder variants..."
7. Queue panel: 3 new scenarios appear with difficulty ratings
8. Feed: "policy update → car should have braked 2s earlier — loss 0.28"
9. Policy log: episode + reason + loss
10. New scenario loads: "rainy intersection + aggressive driver (diff 6.4)"
11. Weakness profile: intersections bar turns red
12. Judge types: "foggy highway, truck cuts across 3 lanes at night"
13. It queues as "user" type, loads next episode
14. After 5 episodes: intersections clearly #1 weakness
15. Learning log shows 4-5 updates with plain English explanations

That is the complete demo. Nothing else needed.

---

## Current Progress
[ Claude Code updates this section after every session ]

Status: Steps 1–9 complete
Completed:
- [x] Step 1 — full file structure + requirements.txt (all 8 packages installed)
- [x] Step 2 — seeder returns 5 NHTSA-seeded dicts (falls back gracefully without CSV)
- [x] Step 3 — car agent + highway-env environment step/reset verified
- [x] Step 4 — all 4 road types render via pygame (dummy SDL headless)
- [x] Step 5 — critic confidence scoring + near_miss flag verified correct
- [x] Step 6 — Claude API scenario generator returns 3 valid JSON variants
- [x] Step 7 — learner updates policy weights, saves policy.pth, logs entry
- [x] Step 8 — main.py loop: 3 episodes, near-misses triggered generation (3 variants) + learning
- [x] Step 9 — dashboard: all 8 endpoints (/, /status, /feed, /queue, /history, /learning, /graph, /inject) return 200

Note: Fixed obs parsing (highway-env returns other-vehicle positions relative to ego).
      Fixed code-fence stripping in learner + generator before json.loads().

- [x] Step 10 — end-to-end demo: 5 episodes, near-misses fire, Claude generates variants, policy updates, dashboard live, inject works

Status: COMPLETE — run `python main.py`, open http://localhost:5000
