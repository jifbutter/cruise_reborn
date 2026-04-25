# cruise_reborn — AI-Native AV Adversarial Simulation

5 ego agents drive different real NHTSA crash patterns inside one CARLA Town05
world simultaneously. Each agent autonomously detects its own near-misses,
asks Claude API for harder scenario variants, and pushes gradients into one
shared neural network policy. No human writes scenarios, reviews results,
or decides what to fix.

## Setup

```bash
# 1. Launch CARLA server (separate terminal — wait ~30s for the city to load)
C:\CARLA\CarlaUE4.exe -quality-level=Low

# 2. Install Python deps
pip install -r requirements.txt

# 3. Set Claude API key
set ANTHROPIC_API_KEY=your_key_here

# 4. Run
python main.py
```

Open **http://localhost:5000** while the simulation runs.

## The Loop

1. 5 ego cars spawn in different parts of Town05, each in its NHTSA seed scenario
2. Each agent's critic scores confidence every CARLA timestep
3. On near-miss (conf < 0.4 or TTC < 2s): Claude generates 3 harder variants,
   the agent applies the best one, and a gradient is pushed to the shared queue
4. Main aggregator averages all gradients every 10s and updates `policy.pth`
5. All agents pull the latest weights at the start of every episode

## Inject a Scenario

In the dashboard, pick an agent (1-5) and type, e.g.:
> heavy fog, 3 trucks blocking intersection

## Stack

`carla==0.9.16` · `torch` (CUDA) · `anthropic` · `flask` · `opencv-python` · `numpy` · `pandas` · `matplotlib`
