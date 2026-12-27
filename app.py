import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

import audio
import auth
import config
import drowsiness
import signs

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024    # ek frame 2 MB se bada nahi hona chahiye

# ---------------- Login system ----------------
app.secret_key = auth.get_secret_key()
app.config["PERMANENT_SESSION_LIFETIME"] = 7 * 24 * 3600     # 7 din login rahega
app.config["SESSION_COOKIE_HTTPONLY"] = True

app.config["SESSION_COOKIE_SECURE"] = os.environ.get("COOKIE_SECURE") == "1"   # HTTPS par 1 set karein

app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
auth.init_db()
app.register_blueprint(auth.bp)


# ---------------- Models ko background mein load karna ----------------
# Models load hone mein kuch second lagte hain. Server turant chalu ho jaye,
# isliye ye kaam alag thread mein hota hai.
model_state = {
    "started": False,
    "ready": False, "error": None,                  # traffic sign model
    "driver_ready": False, "driver_error": None,    # chehre (aankh/munh) ka model
}
_model_lock = threading.Lock()


def _load_models_background():
    # Sirf sign model background thread mein. Face model __main__ mein main thread par load hota hai.
    try:
        print("[models] Sign model load ho raha hai…", flush=True)
        signs.load_model()
        model_state["ready"] = True
        print("[models] Sign model ready", flush=True)
    except BaseException as e:
        model_state["error"] = repr(e)
        print("[models] Sign model ERROR:", repr(e), flush=True)

# ---------------- Face model (import par, main thread mein) ----------------
# Pehle ye sirf __main__ mein hota tha. Gunicorn __main__ nahi chalata, isliye yahan rakha hai.
def load_face_model():
    print("[models] Face model load ho raha hai…", flush=True)
    t0 = time.time()
    try:
        drowsiness._get_landmarker()
        model_state["driver_ready"] = True
        print(f"[models] Face model ready ({time.time() - t0:.1f} s)", flush=True)
    except BaseException as e:
        model_state["driver_error"] = repr(e)
        print("[models] Face model ERROR:", repr(e), flush=True)


load_face_model()        


def ensure_model_loading():
    with _model_lock:
        if not model_state["started"]:
            model_state["started"] = True
            threading.Thread(target=_load_models_background, daemon=True).start()


# ---------------- Har user ki apni state ----------------
# Stabilizer aur DriverMonitor har browser ka alag hona chahiye,
# warna do log ek saath use karein to unke frames mix ho jayenge.
clients = {}
clients_lock = threading.Lock()
CLIENT_TTL = 300    # 5 minute kuch na bheje to state hata do


def get_client(client_id):
    now = time.time()
    with clients_lock:
        for cid in [c for c, v in clients.items() if now - v["seen"] > CLIENT_TTL]:
            del clients[cid]
        c = clients.get(client_id)
        if c is None:
            c = {
                "stabilizer": signs.Stabilizer(),
                "driver": drowsiness.DriverMonitor(),
                "last_label": None,
                "event_id": 0,
            }
            clients[client_id] = c
        c["seen"] = now
        return c


# ---------------- Pages ----------------

@app.route("/")
@auth.login_required
def index():
    return render_template("index.html", alert_lang=config.ALERT_LANG, user=auth.current_user())


@app.route("/api/debug")
def debug():
    return jsonify({"model_state": model_state, "clients": len(clients)})


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})


# ---------------- Detection ----------------

@app.route("/api/detect", methods=["POST"])
@auth.login_required
def api_detect():
    ensure_model_loading()
    if model_state["error"]:
        return jsonify({"status": "model_error", "message": model_state["error"]})
    if not model_state["ready"]:
        return jsonify({"status": "loading_model"})

    # Browser ne JPEG bytes bheje hain -> OpenCV image
    data = np.frombuffer(request.get_data(), np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"status": "bad_frame"}), 400

    if frame.shape[1] > config.FRAME_WIDTH:
        scale = config.FRAME_WIDTH / frame.shape[1]
        frame = cv2.resize(frame, (config.FRAME_WIDTH, int(frame.shape[0] * scale)))
    h, w = frame.shape[:2]

    client_id = request.headers.get("X-Client-Id", "anon")[:64]
    client = get_client(client_id)

    # ---------- 1. Traffic sign ----------
    detections = signs.detect(frame)
    best = max(detections, key=lambda d: d[1]) if detections else None
    confirmed = client["stabilizer"].update((best[0], best[1]) if best else None)

    result = {
        "status": "ok",
        "frame": {"w": w, "h": h},
        "sign": "SAFE", "label": None, "confidence": 0.0,
        "severity": "safe", "boxes": [], "event_id": client["event_id"],
    }

    if confirmed:
        label, conf = confirmed
        if label != client["last_label"]:
            client["event_id"] += 1          # naya sign aaya = naya alert event
        client["last_label"] = label

        result.update(
            sign=signs.display_name(label), label=label, confidence=round(conf, 3),
            severity=signs.severity_of(label), event_id=client["event_id"],
            boxes=[
                {"x": b[0], "y": b[1], "w": b[2], "h": b[3],
                 "text": f"{signs.display_name(l)} {c * 100:.0f}%"}
                for l, c, b in detections if l == label
            ],
        )
    else:
        client["last_label"] = None

    # ---------- 2. Driver (aankhein / jamhai) ----------
    if model_state["driver_error"]:
        driver = {"status": "error", "message": model_state["driver_error"]}
    elif not model_state["driver_ready"]:
        driver = {"status": "loading", "message": "Face model load ho raha hai…"}
    else:
        try:
            driver = client["driver"].update(frame)
            driver["status"] = "ok"
        except Exception as e:
            driver = {"status": "error", "message": str(e)}
    result["driver"] = driver

    return jsonify(result)

if __name__ == "__main__":
    threading.Thread(target=audio.ensure_audio, daemon=True).start()
    app.run(host=config.HOST, port=config.PORT, debug=True, use_reloader=False, threaded=True)