import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- Web server ----------
# Apne laptop par: 127.0.0.1 aur 5000
# Cloud par: hosting platform HOST aur PORT khud environment se deta hai
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "5000"))

# ---------- Model ----------
MODEL_PATH = os.path.join(BASE_DIR, "model", "traffic_sign_model.h5")

# IMPORTANT: ye order training ke folder names (alphabetical) se match hona chahiye
LABELS = ["NoEntry", "Pedestrian", "SpeedLimit", "Yield", "stop"]

# Dashboard par dikhne wale naam (key hamesha chhote akshar mein)
DISPLAY_NAMES = {
    "noentry": "No Entry",
    "pedestrian": "Pedestrian",
    "speedlimit": "Speed Limit",
    "yield": "Yield",
    "stop": "Stop",
}

# Kitna khatarnak hai: "danger" ya "caution"
SEVERITY = {
    "stop": "danger",
    "noentry": "danger",
    "pedestrian": "caution",
    "speedlimit": "caution",
    "yield": "caution",
}

# ---------- Detection ----------
FRAME_WIDTH = 640               # browser ye chaudai ka frame bhejega
CONFIDENCE_THRESHOLD = 0.80     # kam = zyada alerts, par galat alerts bhi zyada
MIN_MARGIN = 0.25               # top1 aur top2 ke beech ka fark (confused model ko rokta hai)
MIN_AREA = 600                  # isse chhote lal dhabbe ignore (pixels)
MAX_AREA_RATIO = 0.5            # frame ke 50% se bada lal hissa sign nahi ho sakta
ASPECT_RANGE = (0.6, 1.6)       # sign lagbhag square hota hai (chaudai / unchai)
MIN_WHITE_RATIO = 0.04          # asli sign ke andar thoda safed hissa hota hai
MAX_CANDIDATES = 3              # ek frame mein kitne lal hisse model ko dikhane hain

# Flicker rokne ke liye: pichhle 6 frames mein se 4 mein wahi sign dikhna chahiye
STABLE_WINDOW = 6
STABLE_REQUIRED = 4
HOLD_SECONDS = 1.0              # sign hatne ke baad itni der tak dikhta rahe

# ---------- Awaaz ----------
ALERT_LANG = os.environ.get("ALERT_LANG", "en")    # "en" (English) ya "hi" (Hindi)

# ---------- Drowsiness (aankhein band) ----------
FACE_MODEL_PATH = os.path.join(BASE_DIR, "model", "face_landmarker.task")
EAR_RATIO = 0.75               # aankh tab band jab EAR, khuli aankh ke EAR ke 75% se kam ho
EAR_DEFAULT_OPEN = 0.28        # shuru ka andaza (baad mein aapki aankh se khud seekhta hai)
CALIBRATION_FRAMES = 20        # shuru ke itne frames mein aankhein khuli maani jaati hain
DROWSY_SECONDS = 1.5           # itni der aankhein band rahein to DROWSY alarm (jhapak ignore)
PERCLOS_WINDOW = 30            # pichhle itne second dekhkar thakaan naapte hain
PERCLOS_LIMIT = 0.30           # is se zyada waqt aankhein band rahi to Fatigue
YAWN_MAR = 0.6                 # munh itna khula to jamhai
YAWN_SECONDS = 1.2             # itni der khula rahe tabhi jamhai
YAWNS_LIMIT = 3                # 5 minute mein itni jamhai = Fatigue
NO_FACE_SECONDS = 3.0          # itni der chehra na dikhe to warning

# ---- Lal rang ki range (webcam ke cast ke liye thodi chhoot) ----
RED_HUE_MAX = 12
RED_SAT_MIN = 80