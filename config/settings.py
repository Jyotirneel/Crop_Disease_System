"""
Global configuration — paths, model params, API settings.
"""
from pathlib import Path

BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
MODELS_DIR  = BASE_DIR / "ml" / "models"
UPLOADS_DIR = BASE_DIR / "uploads"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── API ───────────────────────────────────────────────────
API_TITLE       = "Crop Disease Detection & Suitability Analysis API"
API_VERSION     = "1.0.0"
API_DESCRIPTION = "ML-powered crop analysis for farmers"
HOST            = "0.0.0.0"
PORT            = 8000
DEBUG           = True

# ── ML Model ──────────────────────────────────────────────
IMAGE_SIZE          = (224, 224)
BATCH_SIZE          = 32
EPOCHS              = 30
LEARNING_RATE       = 0.001
NUM_CROP_CLASSES    = 7
NUM_DISEASE_CLASSES = 15

CROP_MODEL_PATH    = str(MODELS_DIR / "crop_classifier.h5 ")
DISEASE_MODEL_PATH = str(MODELS_DIR / "disease_detector.h5")

# ── External APIs (free, no key needed) ───────────────────
GEO_API_URL     = "http://ip-api.com/json/{ip}"
WEATHER_API_URL = "https://wttr.in/{city}?format=j1"

# ── Upload ────────────────────────────────────────────────
MAX_FILE_SIZE_MB   = 10
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}