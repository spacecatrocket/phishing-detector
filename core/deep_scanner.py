"""
core/deep_scanner.py
Lightweight heuristic deep scan layer.
Runs alongside the ML model and overrides only when penalty >= 65.
"""

import re
import socket
import urllib.parse
from difflib import SequenceMatcher

# --- Pattern-based similarity detection ---
def normalize_for_similarity(d: str) -> str:
    return (
        d.replace("0", "o")
         .replace("1", "l")
         .replace("3", "e")
         .replace("@", "a")
    )

def similarity_score(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


try:
    import requests as _requests
    _REQUESTS_OK = True
except ImportError:
    _REQUESTS_OK = False


OVERRIDE_THRESHOLD = 65


def deep_scan_url(url: str) -> dict:
    url_warnings:     list = []
    dns_warnings:     list = []
    content_warnings: list = []
    nlp_warnings:     list = []
    score_penalty:    int  = 0

    parsed = urllib.parse.urlparse(url)
    domain = parsed.netloc.split(":")[0].lower()

    # --- Pattern-based brand impersonation ---
    known_brands = ["google", "facebook", "https://psvcet.ac.in/","paypal", "amazon", "bank"]

    base_domain = domain.split(".")[0]
    normalized = normalize_for_similarity(base_domain)

    for brand in known_brands:
        sim = similarity_score(normalized, brand)

        if sim > 0.8 and base_domain != brand:
            url_warnings.append(
                f"Pattern match with brand '{brand}' (similarity {sim:.2f})"
            )
            score_penalty += int(60 * sim)

    # --- Numeric domain check ---
    if re.search(r"[0-9]", domain):
        url_warnings.append("Numeric characters in domain — possible spoofing")
        score_penalty += 15

    # 1. URL-Level Analysis
    if "@" in url:
        url_warnings.append("Contains '@' symbol — credential-obfuscation risk")
        score_penalty += 20

    if domain.count("-") > 2:
        url_warnings.append(f"Multiple hyphens in domain: {domain}")
        score_penalty += 10

    if re.search(r"\d+\.\d+\.\d+\.\d+", domain):
        url_warnings.append("Domain is a raw IP address — highly suspicious")
        score_penalty += 30

    if len(url) > 100:
        url_warnings.append("Unusually long URL — possible evasion tactic")
        score_penalty += 5

    _suspicious_url_kws = ["login", "verify", "secure", "account", "bank", "update", "paypal"]
    found_kws = [kw for kw in _suspicious_url_kws if kw in url.lower()]
    if found_kws:
        url_warnings.append(f"Suspicious keywords in URL: {', '.join(found_kws)}")
        score_penalty += 15

    subdomain_parts = domain.split(".")
    if len(subdomain_parts) > 3:
        url_warnings.append(f"Excessive subdomain depth: {domain}")
        score_penalty += 10

    # 2. DNS Check
    try:
        socket.gethostbyname(domain)
    except Exception:
        dns_warnings.append("Domain does not resolve — likely fake or offline")
        score_penalty += 30

    # 3. Content Analysis
    if not _REQUESTS_OK:
        content_warnings.append("requests library unavailable — HTML analysis skipped")
    else:
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            res = _requests.get(url, timeout=3, headers=headers, allow_redirects=True)
            html = res.text.lower()

            final_domain = urllib.parse.urlparse(res.url).netloc.lower()
            if final_domain and final_domain != domain:
                content_warnings.append(f"Redirected to a different domain: {final_domain}")
                score_penalty += 15

            if "<form" in html:
                content_warnings.append("Web form detected — page requests user input")

            if 'type="password"' in html or "type='password'" in html:
                content_warnings.append("Password input field detected — credential-harvesting risk")
                score_penalty += 20

            if "<iframe" in html and ("display:none" in html or "visibility:hidden" in html):
                content_warnings.append("Hidden iframe detected — possible malicious redirect")
                score_penalty += 15

            # NLP urgency
            _urgency_kws = [
                "immediately", "urgent", "suspended", "blocked",
                "verify now", "limited time", "your account has been",
            ]
            found_urgency = [kw for kw in _urgency_kws if kw in html]
            if len(found_urgency) >= 2:
                nlp_warnings.append(f"Multiple urgency cues: {', '.join(found_urgency)}")
                score_penalty += 20
            elif len(found_urgency) == 1:
                nlp_warnings.append(f"Urgency language detected: {found_urgency[0]}")
                score_penalty += 8

        except _requests.exceptions.Timeout:
            content_warnings.append("Server timed out — common with phishing kits")
            score_penalty += 10
        except _requests.exceptions.RequestException:
            pass

    return {
        "url_warnings":       url_warnings,
        "dns_warnings":       dns_warnings,
        "content_warnings":   content_warnings,
        "nlp_warnings":       nlp_warnings,
        "score_penalty":      score_penalty,
        "override_threshold": OVERRIDE_THRESHOLD,
    }
