import os
import threading
import time
from collections import deque

import numpy as np

import config

# MediaPipe Face Mesh ke 468 points mein se hamein ye chahiye:
#   aankh ke 6 points: [kona, upar, upar, kona, neeche, neeche]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
#   munh: andar ke hothon ke 3 jode (upar, neeche) aur dono kone
MOUTH_PAIRS = [(13, 14), (81, 178), (311, 402)]
MOUTH_CORNERS = (78, 308)

_landmarker = None
_init_lock = threading.Lock()
_detect_lock = threading.Lock()


# ---------------- MediaPipe se chehre ke points ----------------

def _get_landmarker():
    global _landmarker
    with _init_lock:
        if _landmarker is None:
            if not os.path.exists(config.FACE_MODEL_PATH):
                raise FileNotFoundError(f"Face model nahi mila: {config.FACE_MODEL_PATH}")
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=config.FACE_MODEL_PATH),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
            )
            _landmarker = vision.FaceLandmarker.create_from_options(options)
    return _landmarker


def get_landmarks(frame_bgr):
    """Frame mein chehra dhoondo. Mile to (468, 2) array (pixel coordinates), warna None."""
    import cv2
    import mediapipe as mp

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    landmarker = _get_landmarker()
    with _detect_lock:
        result = landmarker.detect(image)
    if not result.face_landmarks:
        return None

    h, w = frame_bgr.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], dtype=np.float32)


# ---------------- Ginti (math) ----------------

def _dist(a, b):
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(pts, idx):
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|).  Khuli aankh ~0.3, band aankh ~0.05"""
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * _dist(p1, p4) + 1e-6)


def mouth_aspect_ratio(pts):
    """MAR = munh kitna khula / munh kitna chauda.  Band munh ~0.1, jamhai ~0.6+"""
    vertical = np.mean([_dist(pts[a], pts[b]) for a, b in MOUTH_PAIRS])
    return float(vertical / (_dist(pts[MOUTH_CORNERS[0]], pts[MOUTH_CORNERS[1]]) + 1e-6))


STATE_INFO = {
    "alert": ("Driver alert hai", "safe"),
    "calibrating": ("Aankhein khuli rakhein, camera aapko samajh raha hai…", "safe"),
    "yawn": ("Jamhai detect hui", "caution"),
    "fatigue": ("Thakaan ke lakshan, break lein", "caution"),
    "no_face": ("Driver ka chehra nahi dikh raha", "caution"),
    "drowsy": ("Neend aa rahi hai! Aankhein khuli rakhein", "danger"),
}


# ---------------- Driver ki state (har user ka apna) ----------------

class DriverMonitor:
    def __init__(self, landmark_fn=None):
        self._landmarks = landmark_fn or get_landmarks
        self.open_samples = deque(maxlen=100)    # khuli aankh ke EAR (baseline seekhne ke liye)
        self.history = deque()                   # (time, band?) pichhle PERCLOS_WINDOW second
        self.closed_since = None
        self.mouth_open_since = None
        self.yawn_counted = False
        self.yawn_times = deque()
        self.last_face = None

    def _result(self, state, **extra):
        message, severity = STATE_INFO[state]
        out = {"face": False, "state": state, "message": message, "severity": severity,
               "ear": 0.0, "mar": 0.0, "closed": False, "closed_for": 0.0,
               "perclos": 0.0, "yawns": len(self.yawn_times), "points": []}
        out.update(extra)
        return out

    def update(self, frame, now=None):
        now = time.time() if now is None else now
        if self.last_face is None:
            self.last_face = now

        pts = self._landmarks(frame)

        # ---- chehra nahi dikha ----
        if pts is None:
            self.closed_since = None
            self.mouth_open_since = None
            self.yawn_counted = False
            missing = now - self.last_face
            return self._result("no_face" if missing >= config.NO_FACE_SECONDS else "alert")
        self.last_face = now

        ear = (eye_aspect_ratio(pts, RIGHT_EYE) + eye_aspect_ratio(pts, LEFT_EYE)) / 2.0
        mar = mouth_aspect_ratio(pts)

        # ---- aankh band hai ya nahi (har insaan ke hisaab se khud seekhta hai) ----
        calibrating = len(self.open_samples) < config.CALIBRATION_FRAMES
        if calibrating:
            if ear > 0.12:
                self.open_samples.append(ear)       # shuru ke kuch frames: maan lo aankhein khuli hain
            closed = False
            threshold = 0.0
        else:
            open_ref = float(np.median(self.open_samples))
            threshold = min(0.25, max(0.12, open_ref * config.EAR_RATIO))
            closed = ear < threshold
            if not closed:
                self.open_samples.append(ear)

        # ---- kitni der se band ----
        if closed:
            if self.closed_since is None:
                self.closed_since = now
            closed_for = now - self.closed_since
        else:
            self.closed_since = None
            closed_for = 0.0

        # ---- PERCLOS: pichhle 30 second mein kitna waqt aankhein band rahi ----
        self.history.append((now, closed))
        while self.history and now - self.history[0][0] > config.PERCLOS_WINDOW:
            self.history.popleft()
        perclos = sum(1 for _, c in self.history if c) / len(self.history)
        span = now - self.history[0][0]
        perclos_high = span >= 10 and perclos > config.PERCLOS_LIMIT

        # ---- jamhai ----
        if mar > config.YAWN_MAR:
            if self.mouth_open_since is None:
                self.mouth_open_since = now
            if now - self.mouth_open_since >= config.YAWN_SECONDS and not self.yawn_counted:
                self.yawn_counted = True
                self.yawn_times.append(now)
        else:
            self.mouth_open_since = None
            self.yawn_counted = False
        while self.yawn_times and now - self.yawn_times[0] > 300:
            self.yawn_times.popleft()
        yawning = self.mouth_open_since is not None and now - self.mouth_open_since >= config.YAWN_SECONDS

        # ---- final state (upar wali zyada zaroori) ----
        if closed_for >= config.DROWSY_SECONDS:
            state = "drowsy"
        elif perclos_high or len(self.yawn_times) >= config.YAWNS_LIMIT:
            state = "fatigue"
        elif yawning:
            state = "yawn"
        elif calibrating:
            state = "calibrating"
        else:
            state = "alert"

        eye_points = [[float(pts[i][0]), float(pts[i][1])] for i in RIGHT_EYE + LEFT_EYE]
        return self._result(state, face=True, ear=round(ear, 3), mar=round(mar, 3), closed=closed,
                            closed_for=round(closed_for, 2), perclos=round(perclos, 2),
                            threshold=round(threshold, 3), points=eye_points)


# ---------------- Akele test karne ke liye ----------------
#   python drowsiness.py photo.jpg     -> ek photo ka EAR / MAR
#   python drowsiness.py --cam         -> live webcam (aankhein band karke dekhein, q = band)

if __name__ == "__main__":
    import sys

    import cv2

    if len(sys.argv) < 2:
        sys.exit("Use: python drowsiness.py <photo>   ya   python drowsiness.py --cam")

    if sys.argv[1] == "--cam":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        monitor = DriverMonitor()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = monitor.update(frame)
            color = {"safe": (0, 200, 0), "caution": (0, 180, 255), "danger": (0, 0, 255)}[r["severity"]]
            for x, y in r["points"]:
                cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 255), -1)
            cv2.putText(frame, f"{r['state'].upper()}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
            cv2.putText(frame, f"EAR {r['ear']:.2f}  MAR {r['mar']:.2f}  band {r['closed_for']:.1f}s",
                        (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Drowsiness test (q = band)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        img = cv2.imread(sys.argv[1])
        if img is None:
            sys.exit("Photo khuli nahi, path check karein")
        r = DriverMonitor().update(img)
        print({k: v for k, v in r.items() if k != "points"})