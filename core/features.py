"""
core/features.py
Single source of truth for all URL feature extraction.
Used by both train_advanced.py and detector.py.
"""

import re
import numpy as np
from typing import List

SUSPICIOUS_WORDS = [
    "login", "secure", "update", "bank", "verify",
    "account", "paypal", "admin", "confirm", "support",
]


def extract_lexical_features(urls: List[str]) -> np.ndarray:
    """
    Extract 11 lexical features from a list of URLs.
    Feature index map:
      0  URL length
      1  Number of dots
      2  Number of hyphens
      3  Number of forward-slashes
      4  Number of digit characters
      5  Has '@' symbol          (1 / 0)
      6  Has raw IP address      (1 / 0)
      7  Starts with HTTPS       (1 / 0)
      8  Contains suspicious kw  (1 / 0)
      9  Number of '?' characters
      10 Number of '=' characters
    """
    features = []
    for url in urls:
        row = [
            len(url),
            url.count("."),
            url.count("-"),
            url.count("/"),
            sum(c.isdigit() for c in url),
            1 if "@" in url else 0,
            1 if re.search(r"\d+\.\d+\.\d+\.\d+", url) else 0,
            1 if url.startswith("https") else 0,
            1 if any(w in url.lower() for w in SUSPICIOUS_WORDS) else 0,
            url.count("?"),
            url.count("="),
        ]
        features.append(row)
    return np.array(features)
