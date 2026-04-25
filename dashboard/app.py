# Flask dashboard for CruiseLab — serves live simulation state via JSON endpoints.
# Polls every 2 seconds from the frontend; accepts POST /inject for user scenarios.

import io
import base64
import json
from flask import Flask, jsonify, request, render_template
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sim_state = {
    "episode": 0,
    "scenario": {},
    "confidence": 1.0,
    "near_miss": False,
    "near_misses": 0,
    "policy_updates": 0,
    "feed": [],
    "queue": [],
    "history": [],
    "learning_log": [],
    "injected": [],
}

_confidence_history = []
_inject_callback = None


def create_app():
    app = Flask(__name__, template_folder="templates")

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/status")
    def status():
        conf = sim_state.get("confidence", 1.0)
        _confidence_history.append(conf)
        return jsonify({
            "episode": sim_state.get("episode", 0),
            "scenario": sim_state.get("scenario", {}),
            "confidence": conf,
            "near_miss": sim_state.get("near_miss", False),
            "near_misses": sim_state.get("near_misses", 0),
            "policy_updates": sim_state.get("policy_updates", 0),
        })

    @app.route("/feed")
    def feed():
        return jsonify(sim_state.get("feed", [])[-20:])

    @app.route("/queue")
    def queue():
        return jsonify(sim_state.get("queue", [])[:3])

    @app.route("/history")
    def history():
        return jsonify(sim_state.get("history", []))

    @app.route("/learning")
    def learning():
        return jsonify(sim_state.get("learning_log", []))

    @app.route("/graph")
    def graph():
        fig, ax = plt.subplots(figsize=(6, 2), facecolor="#12121c")
        ax.set_facecolor("#1e1e2e")
        data = _confidence_history[-120:]
        ax.plot(data, color="#4a9eff", linewidth=1.5)
        ax.axhline(0.4, color="#ff5555", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("timestep", color="#aaa", fontsize=8)
        ax.set_ylabel("confidence", color="#aaa", fontsize=8)
        ax.tick_params(colors="#888", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        plt.tight_layout(pad=0.5)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=90, facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        return "data:image/png;base64," + base64.b64encode(buf.read()).decode()

    @app.route("/inject", methods=["POST"])
    def inject():
        data = request.get_json(force=True)
        prompt = data.get("prompt", "").strip()
        if not prompt:
            return jsonify({"ok": False, "error": "empty prompt"}), 400
        scenario = _parse_user_scenario(prompt)
        sim_state["queue"].append(scenario)
        sim_state["feed"].append({"text": f"user injected: {prompt[:60]}", "color": "teal"})
        sim_state["injected"].append(scenario)
        return jsonify({"ok": True, "scenario": scenario})

    return app


def _parse_user_scenario(prompt: str) -> dict:
    p = prompt.lower()
    weather = "clear"
    for w in ["rain", "fog", "night"]:
        if w in p:
            weather = w
            break
    road_type = "highway"
    for r in ["intersection", "urban", "construction", "highway"]:
        if r in p:
            road_type = r
            break
    num_peds = 1 if any(x in p for x in ["pedestrian", "person", "people", "walker"]) else 0
    return {
        "name": prompt[:60],
        "weather": weather,
        "road_type": road_type,
        "num_pedestrians": num_peds,
        "difficulty_rating": 7.0,
        "aggression_level": 6.0,
        "source": "user",
        "what_makes_this_hard": "user-defined scenario",
    }
