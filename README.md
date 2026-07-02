# 🐘 WildWatch

> **Real-time wild animal detection** powered by YOLOv8, Flask, and ESP8266 WiFi Buzzer alarm.

---

## 📖 Overview

WildWatch is a full-stack animal detection system that uses your webcam and a YOLOv8 AI model to detect wild animals in real time. When an animal is spotted, it:

- 📸 Saves a timestamped detection image
- 📱 Sends a **Telegram photo alert**
- 🔔 Triggers an **ESP8266 WiFi Buzzer** alarm
- 📊 Logs all events for analytics

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎥 Live Stream | Real-time webcam feed with bounding boxes |
| 🤖 YOLOv8 Detection | Detects 10 COCO animal classes + custom trained classes |
| 📱 Telegram Alerts | Sends photo + animal name to your Telegram bot |
| 🔔 ESP8266 Alarm | WiFi buzzer triggers on detection — works across all pages |
| 📊 Analytics | Charts of detections by hour, day, and animal type |
| 🖼️ Gallery | Browse, rename, and delete saved detection images |
| 🧬 Dataset Hub | Import datasets from Hugging Face or local ZIP |
| 🏋️ Custom Training | Auto-train YOLOv8 on imported datasets |
| ⏰ Scheduled Alarms | Time-based buzzer alarms with repeat day selection |
| 🌙 Dark / Light Theme | Cycle between dark, light, and system themes |

---

## 📁 Project Structure

```
wildwatch/
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── yolov8n.pt             # YOLOv8 nano model (auto-downloaded)
├── .gitignore
├── README.md
│
├── templates/              # HTML page templates (Jinja2)
│   ├── base.html           # Shared layout + global alarm monitor
│   ├── index.html          # Dashboard (live stream + alerts)
│   ├── analytics.html      # Detection analytics & charts
│   ├── gallery.html        # Saved detections gallery
│   ├── classes.html        # Animal class management
│   ├── alarm.html          # ESP8266 buzzer alarm config
│   ├── dataset_hub.html    # Dataset import & training
│   ├── settings.html       # App settings (Telegram, camera)
│   └── about.html          # About page
│
├── static/
│   ├── css/
│   │   └── style.css       # Global stylesheet (dark/light themes)
│   └── js/
│       ├── sidebar.js      # Sidebar controls & theme toggle
│       ├── index.js        # Dashboard live stream logic
│       ├── analytics.js    # Chart rendering
│       ├── gallery.js      # Gallery grid & actions
│       ├── classes.js      # Class toggle management
│       ├── dataset_hub.js  # Dataset import & training UI
│       └── settings.js     # Settings page logic
│
├── WildTrainerApp/         # Standalone training app (decoupled)
│   ├── app.py              # WildTrainer Flask server
│   └── templates/
│
├── hf_preprocessor/        # Hugging Face dataset preprocessing tools
│   └── wildtrainer.py
│
├── detections/             # Auto-created — saved detection images
├── datasets_hub/           # Auto-created — imported datasets
└── runs/                   # Auto-created — YOLO training outputs
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run WildWatch

```bash
python app.py
```

### 3. Open in browser

```
http://localhost:5000
```

---

## ⚙️ Configuration

Edit the top of `app.py` to change these settings:

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `yolov8n.pt` | YOLOv8 model file |
| `CONFIDENCE` | `0.40` | Min detection confidence (0–1) |
| `COOLDOWN_SECONDS` | `5` | Seconds between repeated saves |
| `CAMERA_INDEX` | `0` | Webcam device index |
| `TELEGRAM_BOT_TOKEN` | `""` | Your Telegram bot token |
| `TELEGRAM_CHAT_IDS` | `""` | Comma-separated chat IDs / @channels |

---

## 🔔 ESP8266 WiFi Buzzer Setup

1. Flash your ESP8266 NodeMCU with firmware that exposes these HTTP endpoints:
   - `GET /status` → `{"on": bool, "freq": int, "ip": "..."}`
   - `GET /on` / `GET /off`
   - `GET /beep?freq=1000&duration=500`
   - `GET /setfreq?freq=1000`
   - `GET /pattern?type=alert|doorbell|success|error|sos`

2. Connect ESP8266 to the **same WiFi network** as this computer.

3. Go to **Alarm** in the sidebar → enter the ESP8266 IP → click **Connect**.

4. Toggle **Armed** ON — the buzzer will fire automatically on every animal detection, even when you navigate to other pages.

> All ESP8266 requests are proxied through Flask (`/api/esp/proxy`) — no CORS issues.

---

## 📱 Telegram Setup

1. Create a bot via [@BotFather](https://t.me/botfather) and copy the token.
2. Add the token and your chat ID / channel username to `app.py`:
   ```python
   TELEGRAM_BOT_TOKEN = "your-token-here"
   TELEGRAM_CHAT_IDS  = "@your_channel"
   ```
3. Or configure via the **Settings** page.

---

## 🧬 Custom Dataset Training

1. Go to **Dataset Hub** in the sidebar.
2. Import a dataset from Hugging Face (enter the dataset ID) or upload a local ZIP.
3. WildWatch auto-repairs the dataset format and starts YOLOv8 training.
4. Once trained, the custom model is automatically loaded for detection.

---

## 🛠️ Requirements

- Python ≥ 3.8
- Webcam
- Internet connection (first run — downloads `yolov8n.pt` ~6 MB)

See `requirements.txt` for full Python package list.

---

## 🌐 Pages

| URL | Page |
|---|---|
| `/` | Dashboard (live stream) |
| `/analytics` | Detection analytics |
| `/gallery` | Saved images gallery |
| `/classes` | Manage animal classes |
| `/alarm` | ESP8266 buzzer alarm |
| `/dataset-hub` | Import & train datasets |
| `/settings` | App settings |
| `/about` | About WildWatch |

---

*Built with Python · Flask · YOLOv8 · OpenCV · ESP8266 · Telegram Bot API*
