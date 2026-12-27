const video = document.getElementById("cam");
const overlay = document.getElementById("overlay");
const octx = overlay.getContext("2d");
const toggleBtn = document.getElementById("toggle");
const soundBtn = document.getElementById("sound");
const placeholder = document.getElementById("placeholder");
const badge = document.getElementById("badge");
const errorBox = document.getElementById("error");

// sign card
const signEl = document.getElementById("sign");
const confEl = document.getElementById("confidence");
const confBar = document.getElementById("conf-bar");
const signCard = document.getElementById("sign-card");
const statusText = document.getElementById("status-text");

// driver card
const driverCard = document.getElementById("driver-card");
const driverState = document.getElementById("driver-state");
const driverMsg = document.getElementById("driver-msg");
const dEyes = document.getElementById("d-eyes");
const dEar = document.getElementById("d-ear");
const dClosed = document.getElementById("d-closed");
const dPerclos = document.getElementById("d-perclos");
const dYawns = document.getElementById("d-yawns");

const SEND_WIDTH = 640;     // server ko itni chaudai ka frame bhejte hain
const LOOP_MS = 150;        // do requests ke beech kam se kam itna gap
const COLORS = { danger: "#ff4d5e", caution: "#ffb020" };
const LANG = document.body.dataset.lang || "en";
const ALERT_COOLDOWN_MS = 3000;     // sign dikhta rahe to har 3 second par dobara bolega

const DRIVER_TITLES = {
  alert: "ALERT",
  calibrating: "CALIBRATING…",
  yawn: "YAWNING",
  fatigue: "FATIGUE",
  no_face: "NO FACE",
  drowsy: "DROWSY!",
};

const grab = document.createElement("canvas");   // frame kheenchne ka chhupa hua canvas
let stream = null;
let running = false;
let soundOn = true;
let lastAlertAt = {};               // har alert ki pichhli awaaz ka time
let currentAudio = null;

// Har browser ki apni pehchaan (server alag-alag users ko alag rakhta hai)
const clientId = (() => {
  try {
    let id = sessionStorage.getItem("cid");
    if (!id) {
      id = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2));
      sessionStorage.setItem("cid", id);
    }
    return id;
  } catch (e) {
    return String(Math.random()).slice(2);
  }
})();

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function setBadge(text, live) {
  badge.textContent = text;
  badge.className = live ? "badge live" : "badge";
}

function showError(msg) {
  errorBox.textContent = msg;
}

function resetPanel(text) {
  octx.clearRect(0, 0, overlay.width, overlay.height);
  signEl.textContent = "–";
  confEl.textContent = "–";
  confBar.style.width = "0%";
  signCard.className = "card sign-card safe";
  statusText.textContent = text;

  driverCard.className = "card driver-card safe";
  driverState.textContent = "–";
  driverMsg.textContent = text;
  dEyes.textContent = dEar.textContent = dClosed.textContent = dPerclos.textContent = dYawns.textContent = "–";
}

// ---------------- Awaaz ----------------

function playAlert(label, cooldown = ALERT_COOLDOWN_MS, urgent = false) {
  if (!soundOn) return;
  const now = Date.now();
  if (lastAlertAt[label] && now - lastAlertAt[label] < cooldown) return;
  if (currentAudio && !currentAudio.paused) {
    if (!urgent) return;                 // pehli awaaz poori hone do
    currentAudio.pause();                // lekin DROWSY jaisi zaroori awaaz beech mein bol sakti hai
  }

  lastAlertAt[label] = now;
  currentAudio = new Audio(`/static/audio/${LANG}_${label.toLowerCase()}.mp3`);
  currentAudio.play().catch(() => {});   // browser rok de to chup raho
}

// ---------------- Result dikhana ----------------

function drawBoxes(d) {
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;     // size set karne se canvas saaf bhi ho jata hai
  const sx = overlay.width / d.frame.w;
  const sy = overlay.height / d.frame.h;
  const color = COLORS[d.severity] || COLORS.caution;

  octx.lineWidth = Math.max(3, overlay.width / 250);
  octx.font = `bold ${Math.max(16, overlay.width / 45)}px sans-serif`;
  octx.strokeStyle = color;

  for (const b of d.boxes) {
    octx.strokeRect(b.x * sx, b.y * sy, b.w * sx, b.h * sy);
    const tw = octx.measureText(b.text).width;
    const th = Math.max(16, overlay.width / 45);
    const ty = Math.max(th + 8, b.y * sy);
    octx.fillStyle = color;
    octx.fillRect(b.x * sx, ty - th - 8, tw + 12, th + 8);
    octx.fillStyle = "#fff";
    octx.fillText(b.text, b.x * sx + 6, ty - 6);
  }
}

function drawEyes(d) {
  const dr = d.driver;
  if (!dr || dr.status !== "ok" || !dr.points || !dr.points.length) return;
  const sx = overlay.width / d.frame.w;
  const sy = overlay.height / d.frame.h;
  octx.fillStyle = dr.closed ? "#ff4d5e" : "#2ee6a6";
  const r = Math.max(2.5, overlay.width / 300);
  for (const [x, y] of dr.points) {
    octx.beginPath();
    octx.arc(x * sx, y * sy, r, 0, Math.PI * 2);
    octx.fill();
  }
}

function renderDriver(dr) {
  if (!dr || dr.status === "loading") {
    driverCard.className = "card driver-card safe";
    driverState.textContent = "…";
    driverMsg.textContent = (dr && dr.message) || "Face model load ho raha hai…";
    return;
  }
  if (dr.status === "error") {
    driverCard.className = "card driver-card caution";
    driverState.textContent = "ERROR";
    driverMsg.textContent = "Driver monitor chalu nahi hua: " + dr.message;
    return;
  }

  driverCard.className = "card driver-card " + dr.severity;
  driverState.textContent = DRIVER_TITLES[dr.state] || dr.state;
  driverMsg.textContent = dr.message;
  dEyes.textContent = !dr.face ? "–" : (dr.closed ? "Band" : "Khuli");
  dEar.textContent = dr.face ? dr.ear.toFixed(2) : "–";
  dClosed.textContent = dr.closed_for.toFixed(1) + " s";
  dPerclos.textContent = Math.round(dr.perclos * 100) + "%";
  dYawns.textContent = dr.yawns;

  if (dr.state === "drowsy") playAlert("drowsy", 3000, true);
  else if (dr.state === "fatigue") playAlert("fatigue", 20000, false);
}

function render(d) {
  if (!running) return;

  if (d.status === "loading_model") {
    resetPanel("AI model load ho raha hai… (pehli baar 10-30 second)");
    return;
  }
  if (d.status === "model_error") {
    resetPanel("Model error: " + d.message);
    return;
  }
  if (d.status !== "ok") return;

  signEl.textContent = d.sign;
  confEl.textContent = d.label ? Math.round(d.confidence * 100) + "%" : "–";
  confBar.style.width = d.label ? Math.round(d.confidence * 100) + "%" : "0%";
  signCard.className = "card sign-card " + d.severity;
  statusText.textContent = !d.label ? "Sab theek hai" : (d.severity === "danger" ? "WARNING!" : "Savdhan");

  if (d.label) playAlert(d.label);      // sign dikhta rahe to har ALERT_COOLDOWN_MS par bolega

  drawBoxes(d);
  drawEyes(d);
  renderDriver(d.driver);
}

// ---------------- Frames bhejne ka loop ----------------

async function detectLoop() {
  while (running) {
    const t0 = performance.now();
    let wait = LOOP_MS;
    try {
      if (video.videoWidth) {
        const scale = SEND_WIDTH / video.videoWidth;
        grab.width = SEND_WIDTH;
        grab.height = Math.round(video.videoHeight * scale);
        grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);

        const blob = await new Promise((res) => grab.toBlob(res, "image/jpeg", 0.7));
        if (blob) {
          const resp = await fetch("/api/detect", {
            method: "POST",
            headers: { "Content-Type": "image/jpeg", "X-Client-Id": clientId },
            body: blob,
          });

          if (resp.status === 401) {
            window.location.href = "/login";      // session khatam, dobara login
            return;
          }
          
          if (resp.ok) {
            const data = await resp.json();
            render(data);
            if (data.status === "loading_model") wait = 1000;
          } else {
            statusText.textContent = "Server error (" + resp.status + ")";
          }
        }
      }
    } catch (e) {
      statusText.textContent = "Server se connection nahi ho paa raha";
      wait = 1000;
    }
    await sleep(Math.max(50, wait - (performance.now() - t0)));
  }
}

// ---------------- Camera on / off ----------------

async function startCamera() {
  showError("");

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Camera allow nahi hai. Page HTTPS ya localhost par kholna zaroori hai.");
    return;
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    placeholder.style.display = "none";
    toggleBtn.textContent = "Stop camera";
    setBadge("● LIVE", true);

    running = true;
    resetPanel("Detection chal raha hai…");
    detectLoop();
  } catch (err) {
    const messages = {
      NotAllowedError: "Camera ki permission nahi mili. Address bar ke camera icon se Allow karein.",
      NotFoundError: "Is device mein camera nahi mila.",
      NotReadableError: "Camera kisi aur app mein khula hai. Use band karke dobara try karein.",
    };
    showError(messages[err.name] || "Camera error: " + err.message);
  }
}

function stopCamera() {
  running = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  placeholder.style.display = "grid";
  toggleBtn.textContent = "Start camera";
  setBadge("Camera off", false);
  resetPanel("Camera start karein");
}

toggleBtn.addEventListener("click", () => {
  if (stream) stopCamera();
  else startCamera();
});

soundBtn.addEventListener("click", () => {
  soundOn = !soundOn;
  soundBtn.textContent = soundOn ? "🔊 Sound on" : "🔇 Sound off";
});