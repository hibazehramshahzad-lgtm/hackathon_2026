"""Shared settings for the Sahulat fraud-detection project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "fraud_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
DB_PATH = Path(os.environ.get("SAHULAT_DB", ROOT / "data" / "sahulat.db"))  # env override used by tests
LOG_PATH = ROOT / "logs" / "app.log"

# Fixed category lists so training and live scoring build identical columns.
METHODS = ["Card", "JazzCash", "Cash on Service", "Easypaisa", "Sahulat Wallet", "Raast"]
CHANNELS = ["App", "Web", "AI Assistant"]

# Risk bands applied to the model's fraud probability.
HIGH_THRESHOLD = 0.70    # >= this  -> HOLD payment, send to analyst
MEDIUM_THRESHOLD = 0.30  # >= this  -> REVIEW (extra verification)
