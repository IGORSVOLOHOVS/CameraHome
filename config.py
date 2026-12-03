import os

def load_env(path=".env"):
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip()

# Load env variables on import
load_env()

# Bot & API Credentials
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SPREADSHEET_ID = os.getenv("SPREADSHEET_ID")
CREDENTIALS_FILE = os.getenv("CREDENTIALS_FILE", "credentials.json")

# App Settings
CAMERA_ID = int(os.getenv("CAMERA_ID", "0"))
MODEL_PATH = os.getenv("MODEL_PATH", "yolov8n_float16.tflite")
CONFIDENCE_THRESHOLD = float(os.getenv("THRESHOLD", "0.25"))
COOLDOWN = int(os.getenv("COOLDOWN", "30"))

# Scheduler
INTERVAL_HOURS = float(os.getenv("INTERVAL_HOURS", "3"))
SIMULATION = os.getenv("SIMULATION", "False").lower() in ("true", "1", "yes")

# Demo mode: offline run without Telegram, Google, camera or network.
# Enable with DEMO=1 in the environment or `python main.py --demo`.
DEMO = os.getenv("DEMO", "False").lower() in ("true", "1", "yes")
SAMPLE_IMAGE = os.getenv("SAMPLE_IMAGE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample", "plant.jpg"))
DEMO_OUTPUT = os.getenv("DEMO_OUTPUT", "out.jpg")

# MQTT (For future expansion)
MQTT_HOST = os.getenv("MQTT_HOST")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "home/plant/metrics")
