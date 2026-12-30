


   # AI Driver Assistance System

Detects **traffic signs** from a webcam and warns the driver by **voice** when they show signs of **drowsiness** (closed eyes, yawning). Everything runs in the browser, so nothing needs to be installed.

**Live demo:** https://ai-driver-assistance-live.onrender.com


> Runs on a free server: it sleeps after 15 minutes of inactivity and takes about a minute to wake up.

## Features

- **Traffic sign detection:** Stop, No Entry, Pedestrian, Speed Limit, Yield (5 classes)
- **Voice alerts (gTTS):** while a sign stays in view, the alert repeats every 3 seconds, in English or Hindi
- **Drowsiness detection:** DROWSY alert when the eyes stay closed for 1.5 seconds
- **Fatigue detection:** PERCLOS (share of the last 30 seconds with closed eyes) and repeated yawning
- **Login / Signup:** SQLite, hashed passwords, 7-day session
- **Multi-user:** each user has their own detection state

## How it works

```
Browser webcam (getUserMedia)
   -> a JPEG frame (640 px wide) every ~150 ms
   -> POST /api/detect (Flask)
        1. Sign:   red-region candidates (HSV + white balance) -> CNN (MobileNetV2-based, TFLite) -> confirmed over 4 of the last 6 frames
        2. Driver: MediaPipe FaceLandmarker -> EAR (eyes), MAR (mouth), PERCLOS
   -> JSON result
   -> The browser draws the overlay and plays the voice alert
```

## Model

- Architecture: MobileNetV2-based classifier, 224x224 input, 5 classes
- Validation accuracy: **93.6%** on 1,302 held-out images (the 20% of the training folder that was not used for training)
- Per class: NoEntry 99.1%, Pedestrian 100%, Yield 100%, SpeedLimit 88.1%, Stop 82.1%
- Most common errors: SpeedLimit and Stop being confused with each other or with No Entry (all round, red-bordered signs)
- The class sizes are unbalanced (for example, Pedestrian has far fewer images), so per-class numbers on small classes are less reliable
- To limit false alerts, the server only accepts a prediction with confidence of at least 0.80 and a clear gap over the second-best class

You can reproduce the accuracy with `python evaluate.py <dataset-folder> --val-split 0.2`.

## Training

The sign classifier is trained with `training/train_model.py`:

- Transfer learning: MobileNetV2 pre-trained on ImageNet, base layers frozen
- New head: GlobalAveragePooling2D -> Dense(128, ReLU) -> Dense(5, softmax)
- Adam optimizer, categorical cross-entropy, 5 epochs, batch size 32, 224x224 input
- 80/20 train/validation split from a single folder of class sub-folders (`data/train/<class>/`)
- The dataset is not included in this repository because of its size

Run it from a folder that contains `data/train/` with one sub-folder per class:

```bash
python training/train_model.py
```

## Tech stack

| Purpose | Technology |
|---|---|
| Backend | Python, Flask, gunicorn |
| Sign model | MobileNetV2-based CNN, TFLite (`ai-edge-litert`) |
| Face / eyes | MediaPipe FaceLandmarker |
| Image processing | OpenCV, NumPy |
| Voice | gTTS (pre-generated mp3 files) |
| Auth | SQLite, Werkzeug password hashing, Flask sessions |
| Frontend | HTML, CSS, vanilla JavaScript |
| Deployment | Docker, Render |

## Run locally

```bash
git clone https://github.com/Chitranshu-07/AI-Driver-Assistance-Live.git
cd AI-Driver-Assistance-Live
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements-deploy.txt
python app.py
```

Then open `http://127.0.0.1:5000`. The camera works only on **localhost or HTTPS**.

## Privacy

Frames are sent to the server only for detection and are processed in memory. They are never saved.

## Limitations

- The sign model has no "background" class, so plain red objects can occasionally be misread. Filters reduce this.
- Sign candidates are found by their red border, so signs without a red border are detected less reliably.
- The accuracy numbers come from a validation split, not a separate test set, and real webcam conditions (lighting, phone screens) are harder than the dataset.
- The free hosting plan has little CPU, so detection can be slow.
- The free hosting disk is temporary, so accounts are lost on redeploy.

## Planned improvements

- Lane departure warning
- Detection history and statistics
- Persistent database

## Author

Chitranshu Kumar, <https://www.linkedin.com/in/chitranshu-kumar-0773432b1/>
