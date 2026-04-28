"""
core/detector.py
Core prediction engine.
Loads the trained pipeline and runs ML + heuristic scoring.
"""

import os
import sys

# Ensure project root is on path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import joblib

# Import BEFORE loading model so joblib can unpickle correctly
from core.features import extract_lexical_features  # noqa: F401
from core.deep_scanner import deep_scan_url

_MODEL_PATH = os.path.join(_PROJECT_ROOT, "model", "phishing_model.pkl")

try:
    _model = joblib.load(_MODEL_PATH)
except FileNotFoundError:
    raise FileNotFoundError(
        f"\n[detector] Model not found at: {_MODEL_PATH}\n"
        "Please run  python train_advanced.py  first.\n"
    )


def predict_url(url: str) -> tuple:
    """
    Returns:
        label       : 'phishing' | 'legitimate' | 'error'
        probability : confidence score 0.0 to 1.0
        deep_report : heuristic scan results dict
    """
    try:
        proba             = _model.predict_proba([url])[0]
        probability_legit = proba[0]
        probability_phish = proba[1]
        prediction        = int(_model.predict([url])[0])

        deep_report = deep_scan_url(url)
        penalty     = deep_report.get("score_penalty", 0)
        threshold   = deep_report.get("override_threshold", 75)

        if penalty >= threshold:
            prediction        = 1
            probability_phish = max(probability_phish, 0.90 + penalty / 1000.0)

        if prediction == 1:
            label       = "phishing"
            probability = probability_phish
        else:
            label       = "legitimate"
            probability = probability_legit

        return label, float(min(probability, 0.9999)), deep_report

    except Exception as exc:
        import traceback
        traceback.print_exc()
        return "error", 0.0, {"error": str(exc)}
