import math
import re
from urllib.parse import urlparse
import pandas as pd

def calculate_shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    probabilities = [float(text.count(c)) / len(text) for c in set(text)]
    return -sum(p * math.log2(p) for p in probabilities)

def extract_url_features(url: str) -> dict:
    parsed = urlparse(url if "://" in url else f"http://{url}")
    hostname = parsed.netloc
    path = parsed.path

    return {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "at_count": url.count("@"),
        "question_count": url.count("?"),
        "equal_count": url.count("="),
        "slash_count": url.count("/"),
        "digit_count": sum(c.isdigit() for c in url),
        "digit_ratio": sum(c.isdigit() for c in url) / max(len(url), 1),
        "has_ip": 1 if re.search(r"\d+\.\d+\.\d+\.\d+", hostname) else 0,
        "has_https": 1 if url.lower().startswith("https://") else 0,
        "entropy": calculate_shannon_entropy(url),
        "suspicious_words": sum(
            word in url.lower()
            for word in ["login", "verify", "secure", "account", "update", "bank", "free"]
        ),
    }

def extract_features_df(urls: list[str]) -> pd.DataFrame:
    return pd.DataFrame([extract_url_features(u) for u in urls])
