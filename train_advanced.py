"""
train_advanced.py
Trains the phishing detection pipeline.
Run this once:  python train_advanced.py
Generates:      model/phishing_model.pkl
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import joblib

from sklearn.ensemble                import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics                 import accuracy_score, classification_report
from sklearn.model_selection         import train_test_split
from sklearn.pipeline                import FeatureUnion, Pipeline
from sklearn.preprocessing           import FunctionTransformer

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "model", "phishing_model.pkl")
PHISH_PATH  = os.path.join(BASE_DIR, "data", "verified_online.csv")
TRANCO_PATH = os.path.join(BASE_DIR, "data", "tranco_GV4WK-1m.csv")

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.features import extract_lexical_features

print("=" * 55)
print("  Phishing Detector — Training Pipeline")
print("=" * 55)

# Load phishing URLs
print("\n[1/5] Loading phishing data...")
phish_df          = pd.read_csv(PHISH_PATH)[["url"]].copy()
phish_df["label"] = 1
print(f"      Phishing URLs : {len(phish_df):,}")

# Load legitimate domains
print("[2/5] Loading legitimate domains...")
legit_df = pd.read_csv(TRANCO_PATH, header=None, names=["rank", "domain"])
print(f"      Legit domains : {len(legit_df):,}")

# Balance dataset — 20k each
NUM_SAMPLES  = min(len(phish_df), 20_000)
phish_sample = phish_df.sample(NUM_SAMPLES, random_state=42)
legit_sample = legit_df.sample(NUM_SAMPLES, random_state=42).copy()

np.random.seed(42)
protocols             = np.where(np.random.rand(len(legit_sample)) > 0.5, "https://", "http://")
legit_sample["url"]   = protocols + legit_sample["domain"]
legit_sample          = legit_sample[["url"]]
legit_sample["label"] = 0

data = (
    pd.concat([phish_sample, legit_sample], ignore_index=True)
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)
print(f"\n      Combined : {len(data):,} rows "
      f"(phishing={data['label'].sum():,}, legit={(data['label']==0).sum():,})")

# Build pipeline
print("\n[3/5] Building feature pipeline...")
X = data["url"].values
y = data["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

lexical_tf = FunctionTransformer(extract_lexical_features, validate=False)
tfidf_tf   = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=2000)

combined = FeatureUnion([
    ("lexical", lexical_tf),
    ("tfidf",   tfidf_tf),
])

clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    n_jobs=-1,
    random_state=42,
    class_weight="balanced",
)

pipeline = Pipeline([
    ("features", combined),
    ("clf",      clf),
])

# Train
print("[4/5] Training model (may take a few minutes)...")
pipeline.fit(X_train, y_train)

# Evaluate
print("\n[5/5] Evaluating...")
preds = pipeline.predict(X_test)
acc   = accuracy_score(y_test, preds)
print(f"\n      Accuracy : {acc * 100:.2f}%\n")
print(classification_report(y_test, preds, target_names=["legitimate", "phishing"]))

# Save
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(pipeline, MODEL_PATH)
print(f"✅  Model saved → {MODEL_PATH}")
print("    Start the server with:  python app.py\n")
