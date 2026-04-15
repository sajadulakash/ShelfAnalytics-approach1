import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Google Cloud Vision
GOOGLE_APPLICATION_CREDENTIALS = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
if GOOGLE_APPLICATION_CREDENTIALS:
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GOOGLE_APPLICATION_CREDENTIALS

# Gemini
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# Storage
UPLOAD_DIR = BASE_DIR / "uploads" / "cropped"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

CATALOG_UPLOAD_DIR = BASE_DIR / "uploads" / "catalog"
CATALOG_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RUNS_DIR = RESULTS_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_UPLOAD_DIR = BASE_DIR / "uploads" / "raw"
RAW_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DETECTION_DIR = BASE_DIR / "uploads" / "detections"
DETECTION_DIR.mkdir(parents=True, exist_ok=True)

PRODUCT_CATALOG_PATH = DATA_DIR / "product_catalog.json"

YOLO_MODEL_PATH = BASE_DIR / "models" / "best.pt"

# Default candidate labels (can be overridden per request)
DEFAULT_LABELS = [
    "Lifebuoy Handwash",
    "Lifebuoy Handwash Refill",
    "Harpic",
    "Domex Ocean Fresh",
    "Domex Lime Fresh",
    "Quick Bite Cookies Chocolate Chip Packet",
    "Quick Bite Cookies Chocolate Chip Jar",
]
