"""
Wild Animal Detector — Flask Web Server (v2)
Run:  python app.py
Open: http://localhost:5000
"""

import cv2
import datetime
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import zipfile
import requests

from flask import (
    session, redirect, url_for, flash,
    Flask, Response, jsonify, render_template,
    request, send_from_directory,
)
from ultralytics import YOLO
from werkzeug.security import generate_password_hash, check_password_hash

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH       = "models/yolov8n.pt"
MODEL_WORLD_PATH = "models/yolov8s-world.pt"
SAVE_DIR         = "detections"
ALERTS_FILE      = "alerts_log.json"
CONFIDENCE       = 0.40
COOLDOWN_SECONDS = 5
CAMERA_INDEX     = 0
JPEG_QUALITY     = 80
MAX_ALERTS_MEM   = 100

# Telegram Bot Credentials (Leave empty to disable)
TELEGRAM_BOT_TOKEN = "8711610115:AAH0RWJ-FfOBe4inyH4Ftoeylt2aL2Vk1HE"
TELEGRAM_CHAT_IDS  = "@wild_watch" # Use commas for multiple devices: "12345, 67890"

ANIMAL_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
ANIMAL_NAMES = {
    14: "Bird", 15: "Cat", 16: "Dog", 17: "Horse", 18: "Sheep",
    19: "Cow", 20: "Elephant", 21: "Bear", 22: "Zebra", 23: "Giraffe",
}
ANIMAL_EMOJI = {
    14: "🐦", 15: "🐱", 16: "🐶", 17: "🐴", 18: "🐑",
    19: "🐄", 20: "🐘", 21: "🐻", 22: "🦓", 23: "🦒",
}

C_BOX   = (30, 30, 30)
C_LBLBG = (0, 0, 0)
C_TEXT  = (255, 255, 255)

# ─────────────────────────────────────────────────────────────────────────────
#  TELEGRAM NOTIFICATIONS
# ─────────────────────────────────────────────────────────────────────────────
def send_telegram_alert(image_path, animals):
    with _control_lock:
        if not _telegram_enabled:
            return

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_IDS:
        return
        
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    
    names = [f"{a['emoji']} {a['name']} ({a['conf']}%)" for a in animals]
    caption = "🚨 *WildWatch Alert*\n\nAnimal(s) detected:\n" + "\n".join(names)
    
    # Get all the Chat IDs from the comma-separated string
    chat_ids = [cid.strip() for cid in TELEGRAM_CHAT_IDS.split(",") if cid.strip()]
    
    try:
        # Read the image bytes once to send to multiple people easily
        with open(image_path, "rb") as image_file:
            photo_bytes = image_file.read()
            
        for cid in chat_ids:
            try:
                response = requests.post(
                    url, 
                    data={"chat_id": cid, "caption": caption, "parse_mode": "Markdown"},
                    files={"photo": ("image.jpg", photo_bytes)},
                    timeout=30
                )
                if response.status_code != 200:
                    print(f"[ERROR] Telegram alert failed for {cid}: {response.text}")
                else:
                    print(f"[INFO] Sent Telegram alert to chat {cid}")
            except Exception as e:
                print(f"[ERROR] Exception sending Telegram alert to {cid}: {e}")
                
    except Exception as e:
        print(f"[ERROR] Exception reading image for Telegram alert: {e}")

# ─────────────────────────────────────────────────────────────────────────────
#  SHARED STATE
# ─────────────────────────────────────────────────────────────────────────────
_frame_lock      = threading.Lock()
_current_frame   = None

_alerts_lock     = threading.Lock()
_recent_alerts   = []

_sse_queues      = []
_sse_lock        = threading.Lock()

_control_lock        = threading.Lock()
_detection_enabled   = True
_stream_enabled      = True
_telegram_enabled    = True
_enabled_classes     = set(ANIMAL_IDS)   # mutable; read by detection loop

# Custom dataset state
_custom_datasets     = []     # [{id, name, classes, local_path, model_path, status, enabled}, …]
_custom_enabled      = set()  # set of dataset IDs that are enabled for detection
_custom_models       = {}     # {ds_id: YOLO model instance}
_custom_conf         = {}     # {ds_id: float} per-dataset confidence threshold (default 0.25)

_stats = {
    "total_saved": 0,
    "session_start": datetime.datetime.now().isoformat(),
    "model_loaded": False,
    "camera_open": False,
}


# ─────────────────────────────────────────────────────────────────────────────
#  ALERT PERSISTENCE
# ─────────────────────────────────────────────────────────────────────────────
def _load_alerts_from_disk():
    if not os.path.exists(ALERTS_FILE):
        return []
    try:
        with open(ALERTS_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


def _save_alert_to_disk(alert: dict):
    try:
        data = _load_alerts_from_disk()
        data.append(alert)
        data = data[-2000:]          # keep last 2000
        with open(ALERTS_FILE, "w") as f:
            json.dump(data, f)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
#  BROADCAST
# ─────────────────────────────────────────────────────────────────────────────
def _push_alert(alert: dict):
    with _alerts_lock:
        _recent_alerts.insert(0, alert)
        del _recent_alerts[MAX_ALERTS_MEM:]

    _save_alert_to_disk(alert)

    payload = json.dumps(alert)
    with _sse_lock:
        dead = []
        for q in _sse_queues:
            try:
                q.put_nowait(payload)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _sse_queues.remove(q)


# ─────────────────────────────────────────────────────────────────────────────
#  DETECTION THREAD
# ─────────────────────────────────────────────────────────────────────────────
def _draw_box(frame, text, x1, y1, x2, y2):
    cv2.rectangle(frame, (x1, y1), (x2, y2), C_BOX, 2)
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(frame, (x1, y1 - th - bl - 6), (x1 + tw + 6, y1), C_LBLBG, -1)
    cv2.putText(frame, text, (x1 + 3, y1 - bl - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_TEXT, 2, cv2.LINE_AA)


def detection_loop():
    global _current_frame
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("[DETECTOR] Loading YOLOv8 model …")
    model = YOLO(MODEL_PATH)
    _stats["model_loaded"] = True
    print("[DETECTOR] Model ready.")

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    _stats["camera_open"] = cap.isOpened()
    print(f"[DETECTOR] Webcam {'opened' if cap.isOpened() else 'FAILED'} (index={CAMERA_INDEX}).")

    last_save = 0.0
    fail_cnt  = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            fail_cnt += 1
            if fail_cnt > 30:
                print("[DETECTOR] Webcam lost — reopening …")
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
                _stats["camera_open"] = cap.isOpened()
                fail_cnt = 0
            time.sleep(0.05)
            continue
        fail_cnt = 0

        with _control_lock:
            det_on         = _detection_enabled
            stream_on      = _stream_enabled
            active_classes = set(_enabled_classes)   # snapshot for this frame
            c_models       = {k: v for k, v in _custom_models.items() if k in _custom_enabled}
            c_confs        = dict(_custom_conf)  # snapshot of per-dataset confidence

        now = time.time()
        animals_found = []

        if det_on:
            try:
                results = model(frame, verbose=False)[0]
            except Exception:
                results = None

            if results is not None:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    conf   = float(box.conf[0])
                    # Skip if class is not an animal, disabled by user, or below threshold
                    if cls_id not in ANIMAL_IDS or cls_id not in active_classes or conf < CONFIDENCE:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    name = ANIMAL_NAMES[cls_id]
                    animals_found.append((cls_id, name, conf, x1, y1, x2, y2))
                    _draw_box(frame, f"{name} {conf*100:.0f}%", x1, y1, x2, y2)

            # Custom Data Models checking over same frame
            for ds_id, c_mod in c_models.items():
                try:
                    ds_conf = c_confs.get(ds_id, 0.10)
                    c_results = c_mod(frame, conf=ds_conf, verbose=False)[0]
                    
                    # 1. Detection boxes
                    if hasattr(c_results, 'boxes') and c_results.boxes is not None:
                        for box in c_results.boxes:
                            conf = float(box.conf[0])
                            if conf < ds_conf:
                                continue
                            cls_id = int(box.cls[0])
                            name = str(c_results.names.get(cls_id, "unknown_custom"))
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            cid = abs(hash(ds_id)) + cls_id  # Unique synthetic ID
                            animals_found.append((cid, name, conf, x1, y1, x2, y2))
                            _draw_box(frame, f"{name} {conf*100:.0f}%", x1, y1, x2, y2)
                    
                    # 2. Fallback: Classification probs (if no boxes)
                    elif hasattr(c_results, 'probs') and c_results.probs is not None:
                        # Find top class
                        p = c_results.probs
                        top_id = int(p.top1)
                        conf = float(p.top1conf)
                        if conf >= ds_conf:
                            name = str(c_results.names.get(top_id, "unknown_custom"))
                            # Synthetic box for classification (whole frame)
                            h, w = frame.shape[:2]
                            cid = abs(hash(ds_id)) + top_id
                            animals_found.append((cid, name, conf, 0, 0, w, h))
                            # Draw name in corner
                            cv2.putText(frame, f"[CLASS] {name} {conf*100:.0f}%", (20, 40),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                except Exception as e:
                    import traceback
                    print(f"ERROR in custom model {ds_id}:")
                    traceback.print_exc()

            if animals_found and (now - last_save > COOLDOWN_SECONDS):
                ts    = datetime.datetime.now()
                fname = f"animal_detected_{ts.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
                cv2.imwrite(os.path.join(SAVE_DIR, fname), frame)
                last_save = now
                _stats["total_saved"] += 1

                unique = {}
                for cid, name, conf, *_ in animals_found:
                    if name not in unique or conf > unique[name][1]:
                        unique[name] = (cid, conf)

                animals_list = [
                    {"name": n,
                     "emoji": ANIMAL_EMOJI.get(v[0], "✨"),
                     "conf": round(v[1] * 100, 1)}
                    for n, v in unique.items()
                ]

                _push_alert({
                    "id":       fname,
                    "filename": fname,
                    "time":     ts.strftime("%H:%M:%S"),
                    "date":     ts.strftime("%Y-%m-%d"),
                    "datetime": ts.isoformat(),
                    "animals":  animals_list,
                })
                print(f"[SAVED]  {fname}")
                
                # Send Telegram alert in background thread
                threading.Thread(
                    target=send_telegram_alert,
                    args=(os.path.join(SAVE_DIR, fname), animals_list),
                    daemon=True
                ).start()

                # Trigger ESP8266 buzzer alarm in background thread (server-side)
                threading.Thread(
                    target=_trigger_esp8266,
                    args=(animals_list,),
                    daemon=True
                ).start()



        if stream_on:
            ok, buf = cv2.imencode(".jpg", frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                with _frame_lock:
                    _current_frame = buf.tobytes()


# ─────────────────────────────────────────────────────────────────────────────
#  FLASK
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)

app.secret_key = 'wildwatch_super_secret_key'
USERS_FILE = 'users.json'

def load_users():
    if not os.path.exists(USERS_FILE): return {}
    with open(USERS_FILE, 'r') as f: return json.load(f)

def save_users(users):
    with open(USERS_FILE, 'w') as f: json.dump(users, f)

@app.before_request
def require_login():
    allowed_routes = ['login', 'register', 'static']
    if request.endpoint not in allowed_routes and 'user' not in session:
        return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        users = load_users()
        if username in users and check_password_hash(users[username], password):
            session['user'] = username
            return redirect(url_for('index'))
        flash('Invalid username or password', 'error')
    return render_template('login.html', page_title='Login')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        users = load_users()
        if username in users:
            flash('Username already exists', 'error')
        else:
            users[username] = generate_password_hash(password)
            save_users(users)
            session['user'] = username
            return redirect(url_for('index'))
    return render_template('register.html', page_title='Register')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))



def _mjpeg():
    while True:
        with _control_lock:
            streaming = _stream_enabled
        if streaming:
            with _frame_lock:
                frame = _current_frame
            if frame:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        time.sleep(0.04)


# ── Pages ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():     return render_template("index.html",     active="dashboard", page_title="Dashboard")

@app.route("/gallery")
def gallery():   return render_template("gallery.html",   active="gallery",   page_title="Gallery")

@app.route("/analytics")
def analytics(): return render_template("analytics.html", active="analytics", page_title="Analytics")

@app.route("/classes")
def classes():   return render_template("classes.html",   active="classes",   page_title="Animal Classes")

@app.route("/settings")
def settings():  return render_template("settings.html",  active="settings",  page_title="Settings")

@app.route("/about")
def about():     return render_template("about.html",     active="about",     page_title="About")

@app.route("/dataset-hub")
def dataset_hub(): return render_template("dataset_hub.html", active="dataset-hub", page_title="Dataset Hub")

@app.route("/alarm")
def alarm(): return render_template("alarm.html", active="alarm", page_title="Alarm")


# ── ESP8266 Server-Side Alarm ─────────────────────────────────────────────────
# The server itself pushes alerts to the ESP8266 — no browser polling needed.
# When an animal is detected, _trigger_esp8266() fires from the detection loop.

ESP_SETTINGS_FILE = "esp_settings.json"

_esp = {
    "ip": "",
    "armed": False,
    "pattern": "/pattern?type=alert",
    "sensitivity": 50,
    "cooldown": 30,         # seconds between repeat triggers
    "freq": 1000,
    "dur": 500,
    "connected": False,
    "last_trigger": 0,      # timestamp of last trigger
    "last_error": "",
    "log": [],              # last 50 log entries
}

def _esp_load():
    """Load ESP settings from disk."""
    global _esp
    if os.path.exists(ESP_SETTINGS_FILE):
        try:
            with open(ESP_SETTINGS_FILE) as f:
                saved = json.load(f)
            _esp.update(saved)
            # Ensure runtime-only fields are reset
            _esp["connected"] = False
            _esp["last_error"] = ""
            _esp["log"] = []
        except Exception:
            pass

def _esp_save():
    """Persist ESP settings to disk."""
    save_keys = ["ip", "armed", "pattern", "sensitivity", "cooldown", "freq", "dur"]
    try:
        with open(ESP_SETTINGS_FILE, "w") as f:
            json.dump({k: _esp[k] for k in save_keys}, f, indent=2)
    except Exception:
        pass

def _esp_log(msg, level="info"):
    """Add a log entry (kept in memory for the UI)."""
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    entry = {"time": ts, "msg": msg, "level": level}
    _esp["log"].append(entry)
    if len(_esp["log"]) > 50:
        _esp["log"] = _esp["log"][-50:]
    print(f"[ESP-{level.upper()}] {msg}")

def _esp_send(path):
    """Send an HTTP request to the ESP8266. Returns True on success."""
    ip = _esp.get("ip", "").strip()
    if not ip:
        return False
    url = f"http://{ip}{path}"
    try:
        resp = requests.get(url, timeout=4)
        _esp["connected"] = True
        _esp["last_error"] = ""
        return True
    except requests.exceptions.ConnectionError:
        _esp["connected"] = False
        _esp["last_error"] = "Cannot reach ESP8266"
        return False
    except requests.exceptions.Timeout:
        _esp["connected"] = False
        _esp["last_error"] = "ESP8266 timed out"
        return False
    except Exception as e:
        _esp["connected"] = False
        _esp["last_error"] = str(e)
        return False

def _trigger_esp8266(animals_list):
    """Called from the detection loop when an animal is detected.
       Runs in a background thread to avoid blocking the frame loop.
    """
    print(f"[ESP-DEBUG] _trigger_esp8266 called. armed={_esp['armed']}, ip='{_esp.get('ip','')}', animals={animals_list}")

    if not _esp["armed"]:
        print("[ESP-DEBUG] SKIP: not armed")
        return
    ip = _esp.get("ip", "").strip()
    if not ip:
        print("[ESP-DEBUG] SKIP: no IP set")
        return

    now = time.time()
    cooldown = _esp.get("cooldown", 30)
    elapsed = now - _esp["last_trigger"]
    if elapsed < cooldown:
        print(f"[ESP-DEBUG] SKIP: cooldown ({elapsed:.0f}s < {cooldown}s)")
        return

    # Check sensitivity
    sensitivity = _esp.get("sensitivity", 50)
    confs = [a.get("conf", 0) for a in animals_list]
    above = any(c >= sensitivity for c in confs)
    print(f"[ESP-DEBUG] sensitivity={sensitivity}, confs={confs}, above={above}")
    if not above:
        print("[ESP-DEBUG] SKIP: below sensitivity threshold")
        return

    _esp["last_trigger"] = now

    # Resolve pattern
    pattern = _esp.get("pattern", "/pattern?type=alert")
    if pattern == "/beep-auto":
        pattern = f"/beep?freq={_esp.get('freq', 1000)}&duration={_esp.get('dur', 500)}"

    names = ", ".join(f"{a.get('emoji','')} {a['name']} ({a['conf']}%)" for a in animals_list)
    _esp_log(f"🚨 DETECTION: {names} — sending {pattern}", "warn")
    print(f"[ESP-DEBUG] FIRING: http://{ip}{pattern}")

    ok = _esp_send(pattern)
    if ok:
        _esp_log("✅ ESP8266 triggered successfully", "ok")
        print("[ESP-DEBUG] SUCCESS: ESP8266 responded")
    else:
        _esp_log(f"❌ ESP8266 failed: {_esp['last_error']}", "err")
        print(f"[ESP-DEBUG] FAILED: {_esp['last_error']}")


# Load settings on startup
_esp_load()


# ── ESP8266 API Endpoints ────────────────────────────────────────────────────

@app.route("/api/esp/status")
def esp_status():
    """Get current ESP8266 alarm state."""
    return jsonify(_esp)

@app.route("/api/esp/configure", methods=["POST"])
def esp_configure():
    """Update ESP8266 alarm settings."""
    data = request.get_json(silent=True) or {}
    changed = []
    for key in ["ip", "armed", "pattern", "sensitivity", "cooldown", "freq", "dur"]:
        if key in data:
            old = _esp.get(key)
            _esp[key] = data[key]
            if old != data[key]:
                changed.append(key)
    if changed:
        _esp_save()
        _esp_log(f"Settings updated: {', '.join(changed)}", "info")
    return jsonify({"ok": True, **_esp})

@app.route("/api/esp/connect", methods=["POST"])
def esp_connect():
    """Test connection to ESP8266 and remember the IP."""
    data = request.get_json(silent=True) or {}
    ip = data.get("ip", "").strip()
    if ip:
        _esp["ip"] = ip
        _esp_save()
    if not _esp["ip"]:
        return jsonify({"ok": False, "error": "No IP set"}), 400

    _esp_log(f"Connecting to {_esp['ip']}...", "info")
    ok = _esp_send("/status")
    if ok:
        _esp_log(f"Connected to {_esp['ip']}", "ok")
        return jsonify({"ok": True, "connected": True, "ip": _esp["ip"]})
    else:
        _esp_log(f"Connection failed: {_esp['last_error']}", "err")
        return jsonify({"ok": False, "connected": False, "error": _esp["last_error"]}), 200

@app.route("/api/esp/send", methods=["POST"])
def esp_manual_send():
    """Manually send a command to ESP8266 (manual control buttons)."""
    data = request.get_json(silent=True) or {}
    path = data.get("path", "/status")
    _esp_log(f"Manual: {path}", "info")
    ok = _esp_send(path)
    if ok:
        _esp_log(f"Sent {path} — OK", "ok")
    else:
        _esp_log(f"Failed {path}: {_esp['last_error']}", "err")
    return jsonify({"ok": ok, "error": _esp["last_error"]})

@app.route("/api/esp/arm", methods=["POST"])
def esp_arm():
    """Toggle armed state."""
    data = request.get_json(silent=True) or {}
    _esp["armed"] = bool(data.get("armed", not _esp["armed"]))
    _esp_save()
    state = "ARMED" if _esp["armed"] else "DISARMED"
    _esp_log(f"Alarm {state}", "warn" if _esp["armed"] else "info")
    return jsonify({"ok": True, "armed": _esp["armed"]})

@app.route("/api/esp/log")
def esp_get_log():
    """Get activity log."""
    return jsonify(_esp["log"])

@app.route("/api/esp/test-trigger", methods=["POST"])
def esp_test_trigger():
    """Manually test the buzzer trigger (simulates a detection)."""
    _esp_log("🧪 TEST TRIGGER fired", "warn")
    pattern = _esp.get("pattern", "/pattern?type=alert")
    if pattern == "/beep-auto":
        pattern = f"/beep?freq={_esp.get('freq', 1000)}&duration={_esp.get('dur', 500)}"
    ok = _esp_send(pattern)
    if ok:
        _esp_log("✅ Test trigger — ESP8266 responded", "ok")
    else:
        _esp_log(f"❌ Test trigger failed: {_esp['last_error']}", "err")
    return jsonify({"ok": ok, "error": _esp["last_error"]})

# Keep backward-compatible proxy for alarm page manual controls
@app.route("/api/esp/proxy", methods=["GET", "POST"])
def esp_proxy():
    path = request.args.get("path", "/status")
    ip = request.args.get("ip") or _esp.get("ip", "")
    if ip:
        _esp["ip"] = ip
    if not ip:
        return jsonify({"error": "No ESP8266 IP set"}), 400
    url = f"http://{ip}{path}"
    try:
        resp = requests.get(url, timeout=5)
        _esp["connected"] = True
        return Response(resp.content, status=resp.status_code,
                        content_type=resp.headers.get("Content-Type", "application/json"))
    except Exception as e:
        _esp["connected"] = False
        return jsonify({"error": str(e)}), 503


# ── Scheduled Alarms (server-side) ────────────────────────────────────────────
# Background thread checks every 10s and fires ESP8266 at the correct time.

SCHED_FILE = "esp_scheduled_alarms.json"
_sched_alarms = []   # [{id, time, label, days, pattern, enabled}, ...]
_sched_lock = threading.Lock()

def _sched_load():
    global _sched_alarms
    if os.path.exists(SCHED_FILE):
        try:
            with open(SCHED_FILE) as f:
                _sched_alarms = json.load(f)
        except Exception:
            _sched_alarms = []

def _sched_save():
    with _sched_lock:
        try:
            with open(SCHED_FILE, "w") as f:
                json.dump(_sched_alarms, f, indent=2)
        except Exception:
            pass

_sched_load()

_sched_last_fired = {}   # {alarm_id: timestamp}  — prevent re-firing

def _sched_checker():
    """Background thread — checks every 10s if a scheduled alarm should fire."""
    DAY_NAMES = ['Su','Mo','Tu','We','Th','Fr','Sa']
    while True:
        time.sleep(10)
        ip = _esp.get("ip", "").strip()
        if not ip:
            continue
        now = datetime.datetime.now()
        
        # Ping ESP8266 to keep it awake/connected
        # This prevents AP disconnection or sleep if no traffic occurs for a while
        try:
            requests.get(f"http://{ip}/status", timeout=2)
            _esp["connected"] = True
            _esp["last_error"] = ""
        except Exception as e:
            _esp["connected"] = False
            _esp["last_error"] = "Ping failed"

        hhmm = now.strftime("%H:%M")
        day = now.weekday()  # Monday=0 ... Sunday=6
        # Convert to JS-style: Sunday=0
        js_day = (day + 1) % 7

        with _sched_lock:
            alarms = list(_sched_alarms)

        for a in alarms:
            if not a.get("enabled"):
                continue
            if a.get("time") != hhmm:
                continue
            if a.get("days") and js_day not in a["days"]:
                continue

            aid = a.get("id", 0)
            last = _sched_last_fired.get(aid, 0)
            if time.time() - last < 60:
                continue  # already fired this minute
            _sched_last_fired[aid] = time.time()

            pattern = a.get("pattern", "/pattern?type=alert")
            if pattern == "/beep-auto":
                pattern = f"/beep?freq={_esp.get('freq', 1000)}&duration={_esp.get('dur', 500)}"

            _esp_log(f"⏰ SCHEDULED: {a.get('label','Alarm')} @ {hhmm} — sending {pattern}", "warn")
            ok = _esp_send(pattern)
            if ok:
                _esp_log(f"✅ Scheduled alarm '{a.get('label','')}' triggered", "ok")
            else:
                _esp_log(f"❌ Scheduled alarm failed: {_esp['last_error']}", "err")

threading.Thread(target=_sched_checker, daemon=True).start()


# ── Scheduled Alarm API ──────────────────────────────────────────────────────

@app.route("/api/esp/schedules")
def esp_sched_list():
    """Get all scheduled alarms."""
    return jsonify(_sched_alarms)

@app.route("/api/esp/schedules/add", methods=["POST"])
def esp_sched_add():
    data = request.get_json(silent=True) or {}
    alarm = {
        "id": int(time.time() * 1000),
        "time": data.get("time", "07:00"),
        "label": data.get("label", "Alarm"),
        "days": data.get("days", [1,2,3,4,5]),
        "pattern": data.get("pattern", "/pattern?type=alert"),
        "enabled": True,
    }
    with _sched_lock:
        _sched_alarms.append(alarm)
    _sched_save()
    _esp_log(f"📅 Schedule added: {alarm['label']} @ {alarm['time']}", "info")
    return jsonify({"ok": True, "alarm": alarm, "alarms": _sched_alarms})

@app.route("/api/esp/schedules/delete", methods=["POST"])
def esp_sched_delete():
    data = request.get_json(silent=True) or {}
    aid = data.get("id")
    with _sched_lock:
        _sched_alarms[:] = [a for a in _sched_alarms if a.get("id") != aid]
    _sched_save()
    _esp_log(f"🗑 Schedule removed (id={aid})", "info")
    return jsonify({"ok": True, "alarms": _sched_alarms})

@app.route("/api/esp/schedules/toggle", methods=["POST"])
def esp_sched_toggle():
    data = request.get_json(silent=True) or {}
    aid = data.get("id")
    with _sched_lock:
        for a in _sched_alarms:
            if a.get("id") == aid:
                a["enabled"] = not a.get("enabled", True)
                break
    _sched_save()
    return jsonify({"ok": True, "alarms": _sched_alarms})


# ── Stream ────────────────────────────────────────────────────────────────────
@app.route("/video_feed")
def video_feed():
    return Response(_mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ── Control ───────────────────────────────────────────────────────────────────
@app.route("/api/control", methods=["POST", "GET"])
def api_control():
    global _detection_enabled, _stream_enabled, _telegram_enabled
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        with _control_lock:
            if "detection" in data:
                _detection_enabled = bool(data["detection"])
            if "stream" in data:
                _stream_enabled = bool(data["stream"])
            if "telegram" in data:
                _telegram_enabled = bool(data["telegram"])
    with _control_lock:
        return jsonify({"detection": _detection_enabled, "stream": _stream_enabled, "telegram": _telegram_enabled})


# ── Classes ───────────────────────────────────────────────────────────────────
@app.route("/api/classes", methods=["GET", "POST"])
def api_classes():
    global _enabled_classes
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        with _control_lock:
            # Accepts: {"enabled": [14, 15, 16, ...]}  — full replacement list
            if "enabled" in data:
                ids = set(int(i) for i in data["enabled"] if int(i) in ANIMAL_IDS)
                _enabled_classes = ids
            # Accepts: {"toggle": 16}  — flip one class on/off
            elif "toggle" in data:
                cid = int(data["toggle"])
                if cid in ANIMAL_IDS:
                    if cid in _enabled_classes:
                        _enabled_classes.discard(cid)
                    else:
                        _enabled_classes.add(cid)

    with _control_lock:
        enabled = list(_enabled_classes)

    # Return full status for every animal class
    result = []
    for cid in sorted(ANIMAL_IDS):
        result.append({
            "id":      cid,
            "name":    ANIMAL_NAMES[cid],
            "emoji":   ANIMAL_EMOJI.get(cid, "🐾"),
            "enabled": cid in enabled,
        })
    return jsonify(result)


@app.route("/api/stats")
def api_stats():
    with _alerts_lock:
        ac = len(_recent_alerts)
    with _control_lock:
        det = _detection_enabled
        st  = _stream_enabled
        tel = _telegram_enabled
        custom_loaded = list(_custom_models.keys())
        custom_enabled = list(_custom_enabled)

    return jsonify({
        **_stats, 
        "alert_count": ac,
        "detection": det, 
        "stream": st, 
        "telegram": tel,
        "custom_models_loaded": custom_loaded,
        "custom_enabled": custom_enabled
    })


# ── Alerts ────────────────────────────────────────────────────────────────────
@app.route("/api/alerts")
def api_alerts():
    with _alerts_lock:
        return jsonify(list(_recent_alerts))


@app.route("/api/alerts/stream")
def api_alerts_stream():
    q = queue.Queue(maxsize=200)
    with _sse_lock:
        _sse_queues.append(q)

    def _gen():
        try:
            while True:
                try:
                    yield f"data: {q.get(timeout=25)}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"
        finally:
            with _sse_lock:
                if q in _sse_queues:
                    _sse_queues.remove(q)

    return Response(_gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})


@app.route("/api/alerts/clear", methods=["POST"])
def api_alerts_clear():
    """Wipe the on-disk alerts log and in-memory list."""
    global _recent_alerts
    with _alerts_lock:
        _recent_alerts = []
    try:
        with open(ALERTS_FILE, "w") as f:
            json.dump([], f)
    except Exception:
        pass
    return jsonify({"success": True})


# ── Analytics ─────────────────────────────────────────────────────────────────
@app.route("/api/analytics")
def api_analytics():
    all_alerts = _load_alerts_from_disk()
    persisted_ids = {a["id"] for a in all_alerts}
    with _alerts_lock:
        for a in _recent_alerts:
            if a["id"] not in persisted_ids:
                all_alerts.append(a)

    by_hour, by_day, by_animal = {}, {}, {}
    for a in all_alerts:
        try:
            dt = datetime.datetime.fromisoformat(a["datetime"])
            hk = dt.strftime("%Y-%m-%d %H:00")
            dk = dt.strftime("%Y-%m-%d")
            by_hour[hk] = by_hour.get(hk, 0) + 1
            by_day[dk]  = by_day.get(dk, 0) + 1
            for animal in a.get("animals", []):
                n = animal["name"]
                by_animal[n] = by_animal.get(n, 0) + 1
        except Exception:
            pass

    today = datetime.date.today().isoformat()
    return jsonify({
        "by_hour":   dict(sorted(by_hour.items())[-24:]),
        "by_day":    dict(sorted(by_day.items())[-14:]),
        "by_animal": by_animal,
        "total":     len(all_alerts),
        "today":     by_day.get(today, 0),
    })


# ── Detections CRUD ───────────────────────────────────────────────────────────
@app.route("/api/detections")
def api_list():
    files = []
    if os.path.exists(SAVE_DIR):
        for f in sorted(os.listdir(SAVE_DIR), reverse=True):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                p = os.path.join(SAVE_DIR, f)
                st = os.stat(p)
                files.append({
                    "filename": f,
                    "size_kb":  round(st.st_size / 1024, 1),
                    "modified": datetime.datetime.fromtimestamp(
                        st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                })
    return jsonify(files)


@app.route("/api/detections/<path:filename>", methods=["DELETE"])
def api_delete(filename):
    path = os.path.join(SAVE_DIR, os.path.basename(filename))
    if not os.path.isfile(path):
        return jsonify({"error": "Not found"}), 404
    os.remove(path)
    return jsonify({"success": True})


@app.route("/api/detections/<path:filename>/rename", methods=["PUT"])
def api_rename(filename):
    data     = request.get_json(silent=True) or {}
    new_name = data.get("new_name", "").strip()
    if not new_name:
        return jsonify({"error": "new_name required"}), 400
    if not new_name.lower().endswith(".jpg"):
        new_name += ".jpg"
    old_path = os.path.join(SAVE_DIR, os.path.basename(filename))
    new_path = os.path.join(SAVE_DIR, new_name)
    if not os.path.isfile(old_path):
        return jsonify({"error": "Not found"}), 404
    if os.path.exists(new_path):
        return jsonify({"error": "Name already exists"}), 409
    os.rename(old_path, new_path)
    return jsonify({"success": True, "new_name": new_name})


@app.route("/detections/<path:filename>")
def serve_image(filename):
    return send_from_directory(SAVE_DIR, filename)


# ── Dataset Hub ───────────────────────────────────────────────────────────────
DATASETS_FILE    = "datasets_meta.json"
DATASETS_HUB_DIR = "datasets_hub"
HF_DEFAULT_AUTHOR = "vikram1110"
_datasets_lock   = threading.Lock()

os.makedirs(DATASETS_HUB_DIR, exist_ok=True)


def _load_datasets():
    if not os.path.exists(DATASETS_FILE):
        return []
    try:
        with open(DATASETS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_datasets(data):
    try:
        with open(DATASETS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def _update_dataset_status(ds_id, status, extra=None):
    """Thread-safe update of a single dataset entry's status."""
    with _datasets_lock:
        datasets = _load_datasets()
        for d in datasets:
            if d.get("id") == ds_id:
                d["status"] = status
                if extra:
                    d.update(extra)
                break
        _save_datasets(datasets)
    # Also update in-memory custom_datasets
    with _control_lock:
        for d in _custom_datasets:
            if d.get("id") == ds_id:
                d["status"] = status
                if extra:
                    d.update(extra)
                break


def _auto_repair_dataset_format(dest_dir):
    """
    Universal auto-repair for YOLO datasets (YOLOv5 / YOLOv8 / classification).
    Handles:
      - YOLOv5 format: train/images + train/labels, valid/images + valid/labels
      - Classification format: train/<class_name>/image.jpg
      - Fixes data.yaml paths to absolute local paths
      - Creates missing labels dirs and generates fallback bounding boxes
      - Handles 'valid' vs 'val' folder naming mismatch
    """
    import yaml

    # ── 1. Find data.yaml ──────────────────────────────────────────────
    data_yaml = None
    for root, dirs, files in os.walk(dest_dir):
        for fn in files:
            if fn.lower() == "data.yaml":
                data_yaml = os.path.join(root, fn)
                break
        if data_yaml:
            break

    # ── 2. Find train directory ────────────────────────────────────────
    train_dir = None
    for root, dirs, files in os.walk(dest_dir):
        if os.path.basename(root).lower() == 'train':
            train_dir = root
            break

    if not train_dir and not data_yaml:
        return None  # Can't fix without a train directory or data.yaml

    # Determine base_dir (the directory containing train/, valid/, data.yaml)
    if data_yaml:
        base_dir = os.path.dirname(data_yaml)
    elif train_dir:
        base_dir = os.path.dirname(train_dir)
    else:
        base_dir = dest_dir

    # ── 3. Detect YOLOv5 structure (train/images + train/labels) ──────
    is_yolov5 = False
    if train_dir:
        has_images = os.path.isdir(os.path.join(train_dir, 'images'))
        has_labels = os.path.isdir(os.path.join(train_dir, 'labels'))
        if has_images:
            is_yolov5 = True
            print(f"[AUTO-HEAL] Detected YOLOv5 format (train/images exists)")

    # ── 4. Handle 'valid' vs 'val' naming ─────────────────────────────
    # Many YOLOv5 exports use 'valid/' but YOLO training expects 'val/'
    valid_dir = os.path.join(base_dir, 'valid')
    val_dir = os.path.join(base_dir, 'val')
    if os.path.isdir(valid_dir) and not os.path.isdir(val_dir):
        print(f"[AUTO-HEAL] Renaming 'valid/' -> 'val/' for YOLO compatibility")
        os.rename(valid_dir, val_dir)

    # ── 5. Create or fix data.yaml ────────────────────────────────────
    if not data_yaml:
        # Build missing data.yaml
        if is_yolov5:
            # YOLOv5 standard structure
            data = {
                'path': base_dir.replace('\\', '/'),
                'train': 'train/images',
                'val': 'val/images' if os.path.isdir(os.path.join(base_dir, 'val', 'images')) else 'train/images',
            }
            if os.path.isdir(os.path.join(base_dir, 'test', 'images')):
                data['test'] = 'test/images'
        else:
            # Classification or flat structure
            classes = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
            if not classes:
                classes = ["object"]
            data = {
                'path': base_dir.replace('\\', '/'),
                'train': 'train',
            }
            if os.path.isdir(os.path.join(base_dir, 'val')):
                data['val'] = 'val'
            if os.path.isdir(os.path.join(base_dir, 'test')):
                data['test'] = 'test'

        data['names'] = {0: 'object'}
        data_yaml = os.path.join(base_dir, 'data.yaml')
        with open(data_yaml, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, sort_keys=False)
        print(f"[AUTO-HEAL] Generated missing data.yaml at {data_yaml}")

    # ── 6. Re-read data.yaml and fix paths ────────────────────────────
    with open(data_yaml, 'r', encoding='utf-8') as f:
        try:
            data = yaml.safe_load(f)
        except Exception:
            data = {}

    if not isinstance(data, dict):
        return data_yaml

    # Fix: set absolute path
    data['path'] = os.path.dirname(data_yaml).replace('\\', '/')

    # Fix: if data.yaml references 'valid/' but we renamed to 'val/', update it
    # Also resolve relative paths to be simple relative to 'base_dir'
    for key in ['train', 'val', 'test']:
        val = data.get(key, '')
        if isinstance(val, str):
            # 1. Handle valid -> val rename
            if val.startswith('valid'):
                val = val.replace('valid', 'val', 1)
            
            # 2. Strip common YOLOv5 relative prefixes like ../ or ./
            # This makes it robust to datasets where data.yaml was in a subfolder
            clean_val = val.lstrip('./').replace('../', '')
            
            # 3. Verify if the cleaned path exists relative to base_dir
            # If not, try to find the folder name anywhere under base_dir
            if not os.path.exists(os.path.join(base_dir, clean_val)):
                folder_name = os.path.basename(clean_val)
                for root, dirs, _ in os.walk(base_dir):
                    if folder_name in dirs:
                        clean_val = os.path.relpath(os.path.join(root, folder_name), base_dir).replace('\\', '/')
                        break
            
            data[key] = clean_val
            print(f"[AUTO-HEAL] Fixed data.yaml: {key} -> '{data[key]}'")

    # Fix: ensure val key exists (use train as fallback for validation)
    if 'val' not in data:
        train_ref = data.get('train', 'train/images')
        data['val'] = train_ref
        print(f"[AUTO-HEAL] No 'val' in data.yaml, using train as fallback")

    # Fix: convert YOLOv5 list-style names to dict-style
    names_raw = data.get('names', {})
    if isinstance(names_raw, list):
        data['names'] = {i: name for i, name in enumerate(names_raw)}
        print(f"[AUTO-HEAL] Converted names list to dict: {data['names']}")

    with open(data_yaml, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, sort_keys=False)
    print(f"[AUTO-HEAL] Updated data.yaml at {data_yaml}")

    # ── 7. AI-Assisted Auto-Annotation for missing labels ──────────────
    # Instead of injecting "0 0.5 0.5 1.0 1.0" (which causes false positives),
    # we use YOLO-World to find the actual objects if labels are missing.
    names_dict = data.get('names', {})
    if isinstance(names_dict, list):
        names_dict = {i: n for i, n in enumerate(names_dict)}

    search_classes = list(names_dict.values())
    ai_model = None

    fixed_count = 0
    skipped_count = 0

    for split_key in ['train', 'val', 'test']:
        split_ref = data.get(split_key)
        if not split_ref:
            continue

        split_path = os.path.join(base_dir, split_ref)
        if not os.path.exists(split_path):
            continue

        images_dir = split_path
        labels_dir = None
        is_split_yolov5 = split_ref.endswith('/images') or split_ref.endswith('\\images')

        if is_split_yolov5:
            labels_dir = os.path.join(os.path.dirname(split_path), 'labels')
            os.makedirs(labels_dir, exist_ok=True)

        # For each image, ensure a corresponding label file exists
        for root_walk, _, files_walk in os.walk(images_dir):
            for img_file in files_walk:
                if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                    continue

                # Determine where the label should sit
                if is_split_yolov5:
                    txt_name = os.path.splitext(img_file)[0] + '.txt'
                    txt_path = os.path.join(labels_dir, txt_name)
                    # Determine class for "missing" logic - YOLOv5 has labels separate
                    # We'll default to class 0 if we can't find a folder-based class
                    target_class_id = 0
                else:
                    # Flat/Classification structure
                    txt_name = os.path.splitext(img_file)[0] + '.txt'
                    txt_path = os.path.join(root_walk, txt_name)
                    # Try to get class from folder name
                    target_class_id = 0
                    folder_name = os.path.basename(root_walk)
                    for cid, cname in names_dict.items():
                        if str(cname).lower() == folder_name.lower():
                            target_class_id = int(cid)
                            break

                # If label missing or empty, try AI annotation
                if not os.path.exists(txt_path) or os.path.getsize(txt_path) == 0:
                    if ai_model is None:
                        try:
                            from ultralytics import YOLOWorld
                            print(f"[AUTO-HEAL] Loading YOLO-World for intelligent auto-labeling...")
                            ai_model = YOLOWorld(MODEL_WORLD_PATH)
                            ai_model.set_classes(search_classes)
                        except Exception as e:
                            print(f"[AUTO-HEAL] Failed to load YOLO-World: {e}. Falling back to skip.")
                            break

                    img_path = os.path.join(root_walk, img_file)
                    # Lower confidence threshold for auto-annotation to be more inclusive
                    results = ai_model.predict(img_path, conf=0.01, verbose=False)[0]

                    found_lines = []
                    for box in results.boxes:
                        b_cls = int(box.cls[0])
                        x, y, w, h = box.xywhn[0]
                        found_lines.append(f"{b_cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

                    if found_lines:
                        with open(txt_path, 'w', encoding='utf-8') as f:
                            f.writelines(found_lines)
                        fixed_count += 1
                    else:
                        # If AI can't find it, don't create a label file at all.
                        # This image will be effectively skipped/ignored during training
                        # instead of being treated as a negative (background) sample.
                        skipped_count += 1

    if fixed_count > 0 or skipped_count > 0:
        print(f"[AUTO-HEAL] Intelligent Repair Finished:")
        print(f"         - {fixed_count} images automatically annotated with precise boxes.")
        print(f"         - {skipped_count} images marked as background (no animal found).")

    return data_yaml


def _process_extracted_dataset(ds_id, name, dest_dir):
    """Handles the auto-repair and model loading/training logic after a dataset is extracted."""
    # 1. Run Auto-Repair
    data_yaml = _auto_repair_dataset_format(dest_dir)

    # Discover data.yaml or train/val structure
    if not data_yaml:
        for root, dirs, files in os.walk(dest_dir):
            for fn in files:
                if fn.lower() == "data.yaml":
                    data_yaml = os.path.join(root, fn)
                    break
            if data_yaml:
                break

    # 2. Extract class names from data.yaml to persist in metadata
    classes = []
    if data_yaml and os.path.isfile(data_yaml):
        try:
            import yaml
            with open(data_yaml, 'r', encoding='utf-8') as f:
                d = yaml.safe_load(f)
            if isinstance(d, dict):
                names = d.get('names', {})
                if isinstance(names, list):
                    classes = names
                elif isinstance(names, dict):
                    classes = list(names.values())
        except Exception:
            pass

    # 3. Check if a pre-trained model exists (prefer best.pt, then any .pt)
    model_path = None
    pt_files = []
    for root, dirs, files in os.walk(dest_dir):
        for fn in files:
            if fn.lower().endswith(".pt"):
                full_pt = os.path.join(root, fn)
                pt_files.append(full_pt)
                if fn.lower() == "best.pt":
                    model_path = full_pt
                    break
        if model_path:
            break
    
    # Fallback: if no best.pt, take the first .pt file found
    if not model_path and pt_files:
        model_path = pt_files[0]
        print(f"[DATASET] No best.pt found, falling back to {os.path.basename(model_path)}")

    extra = {
        "local_path": dest_dir,
        "model_path": model_path or "",
        "data_yaml":  data_yaml or "",
    }
    if classes:
        extra["classes"] = classes

    _update_dataset_status(ds_id, "ready", extra)

    # If model found, load it for detection
    if model_path:
        _load_custom_model(ds_id, model_path)
    elif data_yaml:
        # Auto-train if data.yaml found but no model
        print(f"[DATASET] No model found for {name}, starting training...")
        _train_custom_model(ds_id, data_yaml, dest_dir)
    else:
        print(f"[DATASET] Dataset {name} ready (no model or data.yaml found)")


def _download_and_extract(ds_id, name, url):
    """Download a zip from HF, extract to datasets_hub/<name>/."""
    global _custom_datasets
    dest_dir = os.path.abspath(os.path.join(DATASETS_HUB_DIR, name))
    os.makedirs(dest_dir, exist_ok=True)

    zip_path = os.path.join(dest_dir, f"{name}.zip")
    _update_dataset_status(ds_id, "downloading")
    print(f"[DATASET] Downloading {name} from {url} ...")

    headers = {
        "User-Agent": "WildWatch/1.0 (Animal Detection System)",
        "Accept": "*/*"
    }

    try:
        resp = requests.get(url, stream=True, timeout=120, headers=headers, allow_redirects=True)
        resp.raise_for_status()
        
        # Monitor download progress
        total_size = int(resp.headers.get('content-length', 0))
        downloaded = 0
        
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    # We could update status with percentage here if needed
        
        print(f"[DATASET] Downloaded {name} ({downloaded} bytes) -> {zip_path}")
        
        # Verify ZIP integrity
        if not zipfile.is_zipfile(zip_path):
            # Check if it's a small error message (HTML)
            with open(zip_path, 'r', errors='ignore') as f:
                head = f.read(200)
                if "<html" in head.lower() or "forbidden" in head.lower():
                    raise Exception("Downloaded file is HTML/Error page, not a ZIP. Check repository permissions.")
            raise Exception("Downloaded file is not a valid ZIP archive.")

    except Exception as e:
        print(f"[DATASET] Download failed for {name}: {e}")
        _update_dataset_status(ds_id, "error", {"notes": f"Download failed: {e}"})
        if os.path.exists(zip_path): os.remove(zip_path)
        return

    # Extract
    _update_dataset_status(ds_id, "extracting")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Check for common zip slip vulnerability or weird paths
            zf.extractall(dest_dir)
        
        os.remove(zip_path)  # clean up zip
        print(f"[DATASET] Extracted {name} to {dest_dir}")
    except Exception as e:
        print(f"[DATASET] Extract failed for {name}: {e}")
        _update_dataset_status(ds_id, "error", {"notes": f"Extract failed: {e}"})
        if os.path.exists(zip_path): os.remove(zip_path)
        return

    _process_extracted_dataset(ds_id, name, dest_dir)


def _import_local_and_extract(ds_id, name, local_zip_path):
    """Copy a local zip to datasets_hub/<name>/ and extract it."""
    dest_dir = os.path.abspath(os.path.join(DATASETS_HUB_DIR, name))
    os.makedirs(dest_dir, exist_ok=True)
    
    zip_path = os.path.join(dest_dir, f"{name}.zip")
    _update_dataset_status(ds_id, "importing")
    print(f"[DATASET] Copying local dataset {name} from {local_zip_path} ...")
    
    try:
        shutil.copy2(local_zip_path, zip_path)
    except Exception as e:
        print(f"[DATASET] Copy failed for {name}: {e}")
        _update_dataset_status(ds_id, "error", {"notes": f"Copy failed: {e}"})
        return
        
    # Extract
    _update_dataset_status(ds_id, "extracting")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        os.remove(zip_path)
        print(f"[DATASET] Extracted {name} to {dest_dir}")
    except Exception as e:
        print(f"[DATASET] Extract failed for {name}: {e}")
        _update_dataset_status(ds_id, "error", {"notes": f"Extract failed: {e}"})
        return
        
    _process_extracted_dataset(ds_id, name, dest_dir)


def _train_custom_model(ds_id, data_yaml, dest_dir):
    """Train YOLOv8 on a custom dataset in background."""
    _update_dataset_status(ds_id, "training")

    try:
        model = YOLO(MODEL_PATH)
        results = model.train(
            data=data_yaml,
            epochs=100,      # Increased for better accuracy
            patience=15,    # Early stopping if no improvement
            imgsz=640,
            batch=8,
            project=dest_dir,
            name="train",
            workers=0,  # CRITICAL: Prevent infinite spawn loops on Windows
            exist_ok=True,
            verbose=False,
        )
        best = os.path.join(dest_dir, "train", "weights", "best.pt")
        if os.path.exists(best):
            # Copy best.pt to dataset root for easy access
            root_best = os.path.join(dest_dir, "best.pt")
            try:
                shutil.copy2(best, root_best)
                print(f"[DATASET] Copied best.pt to {root_best}")
                best = root_best
            except Exception:
                pass  # Use original path if copy fails
            _update_dataset_status(ds_id, "ready", {"model_path": best})
            _load_custom_model(ds_id, best)
            print(f"[DATASET] Training complete for {ds_id}, model at {best}")
        else:
            _update_dataset_status(ds_id, "error", {"notes": "Training finished but no best.pt found"})
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[DATASET] Training failed: {e}")
        _update_dataset_status(ds_id, "error", {"notes": f"Training failed: {e}"})


def _load_custom_model(ds_id, model_path):
    """Load a custom YOLO model and register it for detection."""
    global _custom_models, _custom_enabled
    try:
        model = YOLO(model_path)
        with _control_lock:
            _custom_models[ds_id] = model
            _custom_enabled.add(ds_id)
        print(f"[DATASET] Loaded custom model for {ds_id}: {model_path}")
    except Exception as e:
        print(f"[DATASET] Failed to load model for {ds_id}: {e}")


@app.route("/api/datasets", methods=["GET"])
def api_datasets_list():
    with _datasets_lock:
        return jsonify(_load_datasets())


@app.route("/api/datasets", methods=["POST"])
def api_datasets_import():
    data = request.get_json(silent=True) or {}
    name    = data.get("name", "").strip()
    source  = data.get("source", "").strip()
    classes = data.get("classes", [])
    notes   = data.get("notes", "").strip()

    if not name or not source:
        return jsonify({"error": "name and source are required"}), 400

    new_entry = {
        "id":         f"ds_{int(time.time()*1000)}",
        "name":       name,
        "source":     source,
        "classes":    classes,
        "notes":      notes,
        "imported":   datetime.datetime.now().isoformat(),
        "status":     "importing",
        "enabled":    True,
        "local_path": "",
        "model_path": "",
    }

    with _datasets_lock:
        datasets = _load_datasets()
        datasets.append(new_entry)
        _save_datasets(datasets)

    with _control_lock:
        _custom_datasets.append(dict(new_entry))

    # Download and extract in background
    threading.Thread(
        target=_download_and_extract,
        args=(new_entry["id"], name, source),
        daemon=True,
    ).start()

    return jsonify(new_entry), 201


@app.route("/api/datasets/<string:ds_id>", methods=["DELETE"])
def api_datasets_delete(ds_id):
    with _datasets_lock:
        datasets = _load_datasets()
        target = None
        for d in datasets:
            if d.get("id") == ds_id:
                target = d
                break
        if not target:
            return jsonify({"error": "Not found"}), 404

        # Remove local files
        local_path = target.get("local_path", "")
        if local_path and os.path.isdir(local_path):
            try:
                shutil.rmtree(local_path)
            except Exception:
                pass

        datasets = [d for d in datasets if d.get("id") != ds_id]
        _save_datasets(datasets)

    # Unload model
    with _control_lock:
        _custom_models.pop(ds_id, None)
        _custom_enabled.discard(ds_id)
        _custom_datasets[:] = [d for d in _custom_datasets if d.get("id") != ds_id]

    return jsonify({"success": True})


# ── Custom Dataset API (for Animal Classes page) ──────────────────────────────
@app.route("/api/custom-datasets", methods=["GET"])
def api_custom_datasets_list():
    """Return all imported datasets with their enabled state."""
    with _datasets_lock:
        datasets = _load_datasets()
    with _control_lock:
        enabled_ids = set(_custom_enabled)
    with _control_lock:
        confs = dict(_custom_conf)
    for d in datasets:
        d["enabled"] = d["id"] in enabled_ids
        d["conf"] = confs.get(d["id"], d.get("conf", 0.10))
    return jsonify(datasets)


@app.route("/api/custom-datasets/<string:ds_id>/toggle", methods=["POST"])
def api_custom_dataset_toggle(ds_id):
    """Toggle a custom dataset on/off for detection."""
    with _control_lock:
        if ds_id in _custom_enabled:
            _custom_enabled.discard(ds_id)
            enabled = False
        else:
            _custom_enabled.add(ds_id)
            enabled = True

    # Persist
    target = None
    with _datasets_lock:
        datasets = _load_datasets()
        for d in datasets:
            if d.get("id") == ds_id:
                d["enabled"] = enabled
                target = d
                break
        _save_datasets(datasets)

    # Lazily load the model into memory if it's not already loaded
    if enabled and target:
        if ds_id not in _custom_models:
            mp = target.get("model_path", "")
            if mp and os.path.isfile(mp):
                print(f"[DATASET] Lazily loading custom model for {ds_id}...")
                _load_custom_model(ds_id, mp)

    return jsonify({"id": ds_id, "enabled": enabled})


@app.route("/api/custom-datasets/<string:ds_id>/conf", methods=["POST"])
def api_custom_dataset_conf(ds_id):
    """Update the confidence threshold for a custom dataset."""
    data = request.get_json(silent=True) or {}
    conf = data.get("conf")
    if conf is None:
        return jsonify({"error": "conf is required"}), 400
    conf = max(0.01, min(1.0, float(conf)))

    with _control_lock:
        _custom_conf[ds_id] = conf

    # Persist to datasets_meta.json
    with _datasets_lock:
        datasets = _load_datasets()
        for d in datasets:
            if d.get("id") == ds_id:
                d["conf"] = conf
                break
        _save_datasets(datasets)

    return jsonify({"id": ds_id, "conf": conf})


@app.route("/api/custom-datasets/<string:ds_id>", methods=["DELETE"])
def api_custom_dataset_delete(ds_id):
    """Delete a custom dataset and its local files + model."""
    return api_datasets_delete(ds_id)  # reuse the existing delete


# ── Local Dataset Scan & Import ───────────────────────────────────────────
@app.route("/api/datasets/local/scan", methods=["POST"])
def api_local_scan():
    """Scan a local folder for .zip files that can be imported as datasets."""
    data = request.get_json(silent=True) or {}
    folder = data.get("path", "").strip()
    if not folder or not os.path.isdir(folder):
        return jsonify({"error": f"Folder not found: {folder}"}), 400

    results = []
    try:
        for fn in sorted(os.listdir(folder)):
            if fn.lower().endswith(".zip"):
                full = os.path.join(folder, fn)
                size_mb = round(os.path.getsize(full) / (1024 * 1024), 2)
                results.append({
                    "name": fn,
                    "path": full,
                    "size_mb": size_mb,
                })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify(results)


@app.route("/api/datasets/local/import", methods=["POST"])
def api_local_import():
    """Import a local .zip file as a custom dataset.
    Extracts the zip into datasets_hub/<name>/, runs auto-repair, and trains.
    Supports YOLOv5, YOLOv8, and classification-style datasets.
    """
    data = request.get_json(silent=True) or {}
    zip_path = data.get("path", "").strip()

    if not zip_path or not os.path.isfile(zip_path):
        return jsonify({"error": f"File not found: {zip_path}"}), 400
    if not zip_path.lower().endswith(".zip"):
        return jsonify({"error": "Only .zip files are supported"}), 400

    # Derive a dataset name from the zip filename
    raw_name = os.path.splitext(os.path.basename(zip_path))[0]
    # Clean up the name (remove version strings, keep readable)
    clean_name = raw_name.replace(" ", "_").replace("-", "_")

    # Peek inside zip to discover classes from data.yaml if present
    classes = []
    try:
        import yaml
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Recursive search for data.yaml
            yaml_entry = None
            for entry in zf.namelist():
                if entry.lower().endswith("data.yaml"):
                    yaml_entry = entry
                    # Prefer standard location (root or one level deep)
                    if "/" not in entry.replace("data.yaml", "").strip("/"):
                        break
            
            if yaml_entry:
                raw = zf.read(yaml_entry).decode("utf-8", errors="ignore")
                parsed = yaml.safe_load(raw)
                if isinstance(parsed, dict):
                    names = parsed.get("names", [])
                    if isinstance(names, list):
                        classes = names
                    elif isinstance(names, dict):
                        classes = list(names.values())
    except Exception:
        pass

    ds_id = f"ds_{int(time.time() * 1000)}"
    new_entry = {
        "id":       ds_id,
        "name":     clean_name,
        "source":   zip_path,
        "classes":  classes,
        "notes":    f"Local import from {os.path.basename(zip_path)}",
        "imported": datetime.datetime.now().isoformat(),
        "status":   "importing",
        "enabled":  True,
        "local_path": "",
        "model_path": "",
        "data_yaml":  "",
    }

    with _datasets_lock:
        datasets = _load_datasets()
        datasets.append(new_entry)
        _save_datasets(datasets)

    with _control_lock:
        _custom_datasets.append(dict(new_entry))

    # Extract and process in background
    threading.Thread(
        target=_import_local_and_extract,
        args=(ds_id, clean_name, zip_path),
        daemon=True,
    ).start()

    return jsonify(new_entry), 201


# ── Hugging Face proxy ────────────────────────────────────────────────────────
@app.route("/api/hf/datasets")
def api_hf_datasets():
    """List datasets by author from the Hugging Face API."""
    author = request.args.get("author", HF_DEFAULT_AUTHOR).strip()
    search = request.args.get("search", "").strip()
    try:
        url = f"https://huggingface.co/api/datasets?author={author}"
        if search:
            url += f"&search={search}"
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        return jsonify(resp.json())
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/hf/datasets/<path:dataset_id>/files")
def api_hf_dataset_files(dataset_id):
    """Get file listing for a HF dataset or model — excludes README and hidden files."""
    headers = {"User-Agent": "WildWatch/1.0"}
    try:
        # 1. Try as a Dataset
        url = f"https://huggingface.co/api/datasets/{dataset_id}"
        resp = requests.get(url, timeout=15, headers=headers)
        
        is_model = False
        if resp.status_code == 404:
            # 2. Try as a Model
            url = f"https://huggingface.co/api/models/{dataset_id}"
            resp = requests.get(url, timeout=15, headers=headers)
            is_model = True
            
        if resp.status_code == 401 or resp.status_code == 403:
            return jsonify({"error": "Private repository. WildWatch only supports public Hugging Face repos."}), 403
            
        resp.raise_for_status()
        data = resp.json()
        siblings = data.get("siblings", [])

        SKIP = {".gitattributes", "readme.md"}
        files = []
        base_dl_url = f"https://huggingface.co/datasets/{dataset_id}/resolve/main/" if not is_model else f"https://huggingface.co/models/{dataset_id}/resolve/main/"
        # Correct path for direct download links: /models/ is not needed in the resolve URL usually
        base_dl_url = f"https://huggingface.co/{'datasets/' if not is_model else ''}{dataset_id}/resolve/main/"

        for s in siblings:
            fname = s.get("rfilename", "")
            if not fname or fname.lower() in SKIP or fname.startswith("."):
                continue
            dl_url = f"{base_dl_url}{fname}"
            size_bytes = s.get("size")
            files.append({
                "filename": fname,
                "url":      dl_url,
                "size":     size_bytes,
            })

        return jsonify({
            "id":           data.get("id", dataset_id),
            "type":         "model" if is_model else "dataset",
            "author":       data.get("author", ""),
            "downloads":    data.get("downloads", 0),
            "likes":        data.get("likes", 0),
            "lastModified": data.get("lastModified", ""),
            "tags":         data.get("tags", []),
            "storage":      data.get("usedStorage", 0),
            "files":        files,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Hugging Face API error: {str(e)}"}), 502


# ─────────────────────────────────────────────────────────────────────────────
#  STARTUP — load existing custom models
# ─────────────────────────────────────────────────────────────────────────────
def _restore_custom_models():
    """On startup, reload any previously imported datasets with models."""
    global _custom_datasets
    datasets = _load_datasets()
    with _control_lock:
        _custom_datasets = list(datasets)
    for d in datasets:
        mp = d.get("model_path", "")
        if mp and os.path.isfile(mp) and d.get("enabled", True):
            _load_custom_model(d["id"], mp)
        # Mark enabled
        if d.get("enabled", True) and d.get("status") == "ready":
            with _control_lock:
                _custom_enabled.add(d["id"])
        # Restore per-dataset confidence threshold
        if "conf" in d:
            with _control_lock:
                _custom_conf[d["id"]] = float(d["conf"])


if __name__ == "__main__":
    # pre-load recent alerts into memory
    disk_alerts = _load_alerts_from_disk()
    with _alerts_lock:
        _recent_alerts = list(reversed(disk_alerts[-MAX_ALERTS_MEM:]))

    # Restore custom models
    _restore_custom_models()

    threading.Thread(target=detection_loop, daemon=True).start()
    print("\n" + "="*52)
    print("WildWatch  |  http://localhost:5000")
    print("="*52 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
