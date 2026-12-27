import os
import threading
import time
from collections import deque

import cv2
import numpy as np

import config

INPUT_SIZE = 224
_model = None
_model_lock = threading.Lock()
_run_lock = threading.Lock()        # TFLite interpreter ek time par ek hi request chala sakta hai
_use_tflite = False


# ---------------- Model ----------------

def _tflite_path():
    return config.MODEL_PATH.rsplit(".", 1)[0] + ".tflite"


def load_model():
    """Model sirf pehli baar load hota hai. .tflite ho to wahi (halka, TensorFlow nahi chahiye),
    warna purana Keras .h5 (local testing ke liye)."""
    global _model, _use_tflite
    with _model_lock:
        if _model is None:
            if os.path.exists(_tflite_path()):
                try:
                    from ai_edge_litert.interpreter import Interpreter
                except ImportError:
                    from tensorflow.lite.python.interpreter import Interpreter
                interp = Interpreter(model_path=_tflite_path(), num_threads=2)
                interp.allocate_tensors()
                _model, _use_tflite = interp, True
            else:
                from tensorflow.keras.models import load_model as keras_load
                _model = keras_load(config.MODEL_PATH, compile=False)
                _model(np.zeros((1, INPUT_SIZE, INPUT_SIZE, 3), np.float32), training=False)  # warm-up
    return _model


def predict(batch):
    model = load_model()
    if not _use_tflite:
        return np.asarray(model(batch, training=False))

    inp = model.get_input_details()[0]["index"]
    out = model.get_output_details()[0]["index"]
    results = []
    with _run_lock:
        for x in batch:                                  # model ek baar mein ek image leta hai
            model.set_tensor(inp, x[None].astype(np.float32))
            model.invoke()
            results.append(model.get_tensor(out)[0].copy())
    return np.array(results)


# ---------------- Helpers ----------------

def display_name(label):
    return config.DISPLAY_NAMES.get(label.lower(), label)


def severity_of(label):
    return config.SEVERITY.get(label.lower(), "caution")


def white_balance(frame):
    """Gray-world: webcam ka peela/neela rang cast hatao, taaki lal sign lal hi dikhe."""
    f = frame.astype(np.float32)
    means = f.reshape(-1, 3).mean(0) + 1e-6          # B, G, R ka average
    gain = means.mean() / means
    gain = np.clip(gain, 0.6, 1.8)                   # zyada bigadne se bachao
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def find_candidates(frame):
    """Frame mein sign jaise lal hisse dhoondo. Har hissa (x, y, w, h) hota hai."""
    frame = white_balance(frame)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Lal rang HSV mein do jagah aata hai (0-RED_HUE_MAX aur 180-RED_HUE_MAX .. 180)
    hm, sm = config.RED_HUE_MAX, config.RED_SAT_MIN
    mask = cv2.inRange(hsv, (0, sm, 50), (hm, 255, 255)) | cv2.inRange(hsv, (180 - hm - 4, sm, 50), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))    # chhote dhabbe saaf
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # chhote ched bhar do

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    frame_h, frame_w = frame.shape[:2]
    max_area = config.MAX_AREA_RATIO * frame_w * frame_h
    white = cv2.inRange(hsv, (0, 0, 140), (180, 70, 255))   # safed / halka hissa

    found = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < config.MIN_AREA or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h)
        if not (config.ASPECT_RANGE[0] <= aspect <= config.ASPECT_RANGE[1]):
            continue

        # Asli sign ke andar safed hissa hota hai (STOP ke akshar, no-entry ki patti).
        # Plain lal cheez (shirt, taillight) mein nahi hota.
        filled = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(filled, [cnt], -1, 255, -1)
        white_ratio = cv2.countNonZero(cv2.bitwise_and(white, filled)) / max(area, 1.0)
        if white_ratio < config.MIN_WHITE_RATIO:
            continue

        found.append((area, (x, y, w, h)))

    found.sort(key=lambda t: t[0], reverse=True)
    return [box for _, box in found[:config.MAX_CANDIDATES]]


def prepare_roi(frame, box, pad=0.08):
    """Box ko thoda bada karke crop karo aur model ke format mein badlo."""
    h_img, w_img = frame.shape[:2]
    x, y, w, h = box
    px, py = int(w * pad), int(h * pad)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(w_img, x + w + px), min(h_img, y + h + py)

    roi = frame[y0:y1, x0:x1]
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)      # OpenCV BGR deta hai, model RGB par train hua tha
    roi = cv2.resize(roi, (INPUT_SIZE, INPUT_SIZE))
    return roi.astype(np.float32) / 255.0           # 0-255 se 0-1


def interpret(probs):
    """Model ke probabilities se (label, confidence) do, ya None agar model pakka nahi hai."""
    order = np.argsort(probs)[::-1]
    top = float(probs[order[0]])
    second = float(probs[order[1]]) if len(order) > 1 else 0.0

    if top < config.CONFIDENCE_THRESHOLD or (top - second) < config.MIN_MARGIN:
        return None
    idx = int(order[0])
    if idx >= len(config.LABELS):
        return None
    return config.LABELS[idx], top


def detect(frame):
    """Ek frame mein jitne signs mile unki list: [(label, confidence, (x, y, w, h)), ...]"""
    boxes = find_candidates(frame)
    if not boxes:
        return []

    batch = np.stack([prepare_roi(frame, b) for b in boxes])
    probs = predict(batch)

    results = []
    for box, p in zip(boxes, probs):
        r = interpret(p)
        if r:
            results.append((r[0], r[1], box))
    return results


# ---------------- Flicker rokna ----------------

class Stabilizer:
    """Pichhle kuch frames dekhkar tay karta hai ki sign sach mein hai ya nahi."""

    def __init__(self):
        self.window = deque(maxlen=config.STABLE_WINDOW)
        self.active = None          # (label, confidence, last_seen_time)

    def update(self, detection, now=None):
        """detection = (label, confidence) ya None. Pakka hone par (label, confidence), warna None."""
        now = time.time() if now is None else now
        self.window.append(detection)

        labels = [d[0] for d in self.window if d]
        if labels:
            best = max(set(labels), key=labels.count)
            if labels.count(best) >= config.STABLE_REQUIRED:
                conf = max(d[1] for d in self.window if d and d[0] == best)
                self.active = (best, conf, now)

        if self.active and now - self.active[2] <= config.HOLD_SECONDS:
            return self.active[0], self.active[1]
        self.active = None
        return None


# ---------------- Akele test karne ke liye ----------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        sys.exit("Use: python signs.py <image-ka-path>")
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit("Image khuli nahi, path check karein")

    scale = config.FRAME_WIDTH / img.shape[1]
    img = cv2.resize(img, (config.FRAME_WIDTH, int(img.shape[0] * scale)))

    print("Lal hisse mile:", find_candidates(img))
    results = detect(img)
    print("Pehchane gaye sign:", [(display_name(l), round(c, 2)) for l, c, _ in results])

    for label, conf, (x, y, w, h) in results:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(img, f"{display_name(label)} {conf * 100:.0f}%", (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite("result.jpg", img)
    print("Result image 'result.jpg' mein save hui")