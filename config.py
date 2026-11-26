"""config.py - central configuration (paths, security, thresholds, crime-category weights)."""
import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_env_file():
    """Tiny .env reader (KEY=VALUE per line) so no extra package is needed."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env_file()


def _secret_key():
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    key_file = ROOT / "instance" / "secret.key"
    key_file.parent.mkdir(exist_ok=True)
    if not key_file.exists():
        key_file.write_text(secrets.token_hex(32))
    return key_file.read_text().strip()


class Config:
    APP_NAME = "HI-AWSM - Smart Women Safety Intelligence System"
    TAGLINE = "Predict. Protect. Prevent."
    SECRET_KEY = _secret_key()
    DATABASE = os.environ.get("DATABASE_PATH", str(ROOT / "database" / "hi_awsm.db"))
    UPLOAD_DIR = ROOT / "uploads"
    REPORT_DIR = ROOT / "reports"
    MODEL_DIR = ROOT / "trained_models"
    DATA_DIR = ROOT / "data"
    # optional: path of a CSV that is loaded automatically as an extra dataset (configurable dataset path)
    DATASET_PATH = os.environ.get("DATASET_PATH", "")
    MAX_CONTENT_LENGTH = 20 * 1024 * 1024          # 20 MB upload limit
    ALLOWED_EXTENSIONS = {"csv"}
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    PERMANENT_SESSION_LIFETIME_DAYS = 14
    HOST = os.environ.get("HOST", "127.0.0.1")
    PORT = int(os.environ.get("PORT", "5000"))
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
    TESTING = False
    WTF_CSRF_ENABLED = True


# ---------------------------------------------------------------- domain constants (documented in the UI)
CRIME_CATEGORIES = [
    "Rape", "Kidnapping & Abduction of Women", "Dowry Deaths",
    "Assault on Women with Intent to Outrage Modesty", "Insult to Modesty of Women",
    "Cruelty by Husband or His Relatives", "Importation of Girls from Foreign Country",
]
# severity weights W_i used in the geospatial risk score (design choice, editable here)
CRIME_WEIGHTS = {
    "Rape": 1.00, "Kidnapping & Abduction of Women": 0.80, "Dowry Deaths": 0.90,
    "Assault on Women with Intent to Outrage Modesty": 0.60, "Insult to Modesty of Women": 0.40,
    "Cruelty by Husband or His Relatives": 0.50, "Importation of Girls from Foreign Country": 0.70,
}
# column-name keywords used to recognise NCRB crime columns in uploaded files
CATEGORY_ALIASES = {
    "Rape": ["rape"], "Kidnapping & Abduction of Women": ["kidnap", "abduct"], "Dowry Deaths": ["dowry"],
    "Assault on Women with Intent to Outrage Modesty": ["assault", "outrage"], "Insult to Modesty of Women": ["insult"],
    "Cruelty by Husband or His Relatives": ["cruelty", "husband"], "Importation of Girls from Foreign Country": ["importation", "import"],
}
SLOT_LABELS = ["00:00-02:59", "03:00-05:59", "06:00-08:59", "09:00-11:59", "12:00-14:59", "15:00-17:59", "18:00-20:59", "21:00-23:59"]
NIGHT_SLOTS = (0, 1, 6, 7)
N_SLOTS = 8
SEQ_LEN = 6
WARMUP = SEQ_LEN + 5
HIGH_QUANTILE = 0.70
FUSION_KAPPA = 40.0
PRIORITY_LAMBDA = 0.70
TAU1_RECALL = 0.95
RISK_ZONE_BANDS = (0.20, 0.50)       # Rg < 0.20 low zone, < 0.50 medium zone, otherwise high zone
MAX_DISTRICT_DISTANCE_KM = 250.0     # farther than this from every district centroid = outside dataset coverage
MODEL_NAMES = ["SVM", "Random Forest", "XGBoost", "ANN", "LSTM"]
