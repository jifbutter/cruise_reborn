# Flask dashboard — 5 MJPEG camera feeds, activity feed, weakness profile,
# inject panel, and policy update log.

import io
import time
import base64
import threading
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, jsonify, render_template, request, Response

NUM_AGENTS = 5
ACTIVITY_LIMIT = 50

_latest_frames = {}  # agent_id -> jpg bytes
_frames_lock = threading.Lock()


def _frame_pump(frame_queue):
    while True:
        try:
            item = frame_queue.get(timeout=1.0)
            agent_id = item["agent_id"]
            frame = item["frame"]
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                with _frames_lock:
                    _latest_frames[agent_id] = buf.tobytes()
        except Exception:
            continue


def _activity_pump(activity_queue, activity_log):
    while True:
        try:
            item = activity_queue.get(timeout=1.0)
            item["timestamp"] = time.time()
            activity_log.append(item)
            while len(activity_log) > ACTIVITY_LIMIT * 4:
                activity_log.pop(0)
        except Exception:
            continue


def _placeholder_jpg(text):
    img = np.zeros((270, 480, 3), dtype=np.uint8)
    img[:] = (28, 18, 14)
    cv2.putText(img, text, (20, 140), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (180, 180, 180), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes() if ok else b""


def create_app(frame_queue, gradient_queue, activity_queue,
               status_dict, learning_log, history_log, activity_log,
               inject_dict=None):
    app = Flask(__name__, template_folder="templates")

    threading.Thread(target=_frame_pump, args=(frame_queue,), daemon=True).start()
    threading.Thread(target=_activity_pump,
                     args=(activity_queue, activity_log), daemon=True).start()

    @app.route("/")
    def index():
        return render_template("index.html", num_agents=NUM_AGENTS)

    @app.route("/status")
    def status():
        return jsonify({"agents": dict(status_dict),
                        "num_agents": NUM_AGENTS,
                        "policy_updates": len(learning_log),
                        "episodes": len(history_log)})

    @app.route("/camera_feed/<int:agent_id>")
    def camera_feed(agent_id):
        def gen():
            placeholder = _placeholder_jpg(f"agent {agent_id} - waiting for camera")
            while True:
                with _frames_lock:
                    frame = _latest_frames.get(agent_id, placeholder)
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + frame + b"\r\n")
                time.sleep(0.066)
        return Response(gen(),
                        mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/feed")
    def feed():
        items = list(activity_log)[-ACTIVITY_LIMIT:]
        return jsonify(list(reversed(items)))

    @app.route("/queue")
    def queue():
        return jsonify({str(aid): status_dict.get(aid, {}) for aid in range(1, NUM_AGENTS + 1)})

    @app.route("/history")
    def history():
        return jsonify(list(history_log)[-200:])

    @app.route("/learning")
    def learning():
        return jsonify(list(learning_log)[-50:])

    @app.route("/graph")
    def graph():
        try:
            fig, ax = plt.subplots(figsize=(8, 3.2), dpi=90)
            for aid in range(1, NUM_AGENTS + 1):
                xs, ys = [], []
                for h in history_log:
                    if h.get("agent_id") != aid:
                        continue
                    fc = h.get("failure_context") or {}
                    if fc.get("confidence_score") is None:
                        continue
                    xs.append(h.get("timestamp", 0))
                    ys.append(fc["confidence_score"])
                if xs:
                    ax.plot(xs, ys, marker="o", linewidth=1, label=f"agent {aid}")
            ax.set_facecolor("#0f1520")
            fig.patch.set_facecolor("#0f1520")
            ax.set_title("confidence over time", color="#e8e8e8")
            ax.tick_params(colors="#a0a8b8")
            ax.legend(loc="lower left", facecolor="#0f1520", labelcolor="#e8e8e8")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
            plt.close(fig)
            return jsonify({"png_b64": base64.b64encode(buf.getvalue()).decode()})
        except Exception as e:
            return jsonify({"error": str(e)})

    @app.route("/weakness")
    def weakness():
        by_scenario, by_weather = {}, {}
        for h in history_log:
            fc = h.get("failure_context") or {}
            if not fc:
                continue
            st, w = fc.get("scenario_type"), fc.get("weather")
            failed = fc.get("near_miss") or fc.get("crashed")
            if st:
                d = by_scenario.setdefault(st, {"total": 0, "failures": 0})
                d["total"] += 1
                if failed:
                    d["failures"] += 1
            if w:
                d = by_weather.setdefault(w, {"total": 0, "failures": 0})
                d["total"] += 1
                if failed:
                    d["failures"] += 1
        return jsonify({"by_scenario": by_scenario, "by_weather": by_weather})

    @app.route("/inject", methods=["POST"])
    def inject():
        payload = request.get_json(silent=True) or {}
        agent_id = int(payload.get("agent_id", 0))
        prompt = str(payload.get("prompt", "")).strip()
        if agent_id < 1 or agent_id > NUM_AGENTS or not prompt:
            return jsonify({"ok": False, "error": "agent_id 1-5 and prompt required"}), 400
        item = {"agent_id": agent_id, "prompt": prompt, "timestamp": time.time()}
        if inject_dict is not None:
            inject_dict[agent_id] = item
        activity_log.append({"agent_id": agent_id, "type": "user_inject",
                             "scenario": prompt, "timestamp": time.time()})
        return jsonify({"ok": True, "queued": item})

    return app
