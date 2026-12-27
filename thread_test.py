import sys
import threading
import time

import numpy as np

import drowsiness

img = np.zeros((480, 640, 3), np.uint8)    # khali image (chehra nahi hoga, result None aana chahiye)


def run_in_thread(name, fn, timeout):
    out = {}

    def target():
        try:
            out["result"] = fn()
        except BaseException as e:
            out["error"] = repr(e)

    t0 = time.time()
    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        print(f"{name}: ATAK GAYA ({timeout} second mein khatam nahi hua)")
    elif "error" in out:
        print(f"{name}: ERROR {out['error']}")
    else:
        print(f"{name}: OK ({time.time() - t0:.1f} s) result={out['result']}")


mode = sys.argv[1] if len(sys.argv) > 1 else "main"

if mode == "main":
    # Model main thread mein load, detect doosre thread mein
    t0 = time.time()
    drowsiness._get_landmarker()
    print(f"main thread mein load OK ({time.time() - t0:.1f} s)")
    print("main thread detect:", drowsiness.get_landmarks(img))
    run_in_thread("doosre thread mein detect", lambda: drowsiness.get_landmarks(img), 30)
else:
    # Model aur detect dono doosre thread mein
    run_in_thread("thread mein load + detect", lambda: drowsiness.get_landmarks(img), 90)