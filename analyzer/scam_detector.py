"""Scam & Phishing Message Detection inference and explainability module.

Loads the pre-trained TF-IDF + classifier pipeline saved via joblib and
combines probabilistic ML predictions with suspicious pattern detection,
human-readable explanations, and safety recommendations.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "analyzer" / "ml_models" / "scam_classifier.joblib"
METADATA_PATH = BASE_DIR / "analyzer" / "ml_models" / "model_metadata.json"

ESTIMATE_DISCLAIMER = (
    "Note: This result is an automated machine-learning probability estimate trained on "
    "historical SMS and email datasets. It is not a guarantee of safety or authenticity—always "
    "verify unexpected requests through official channels."
)

# Regex patterns for transparent rule-based phishing & scam indicators.
_URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
_SHORT_URL_PATTERN = re.compile(
    r"\b(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|ow\.ly|rb\.gy|cutt\.ly|is\.gd|shorturl\.at)/\S*",
    re.IGNORECASE,
)
_IP_URL_PATTERN = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?:/\S*)?", re.IGNORECASE)

_SUSPICIOUS_PATTERN_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "Urgency & Account Threat Language",
        "Creates artificial time pressure or threatens account suspension/blocking.",
        re.compile(
            r"\b(?:urgent|immediately|act now|within \d+ hours?|expires? today|final warning|"
            r"account (?:suspended|locked|blocked|deactivated|compromised)|limited time)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Credential, OTP, or Verification Request",
        "Asks to verify identity, enter credentials, or share sensitive codes (OTP/PIN/KYC).",
        re.compile(
            r"\b(?:otp|pin|password|passcode|cvv|kyc|verify (?:your )?(?:account|identity|details)|"
            r"confirm (?:your )?(?:account|identity|payment)|update (?:your )?(?:kyc|details|billing)|"
            r"sign in|log ?in)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Financial, Prize, or Reward Lure",
        "Promises unexpected prizes, cash rewards, refunds, or urgent money transfers.",
        re.compile(
            r"\b(?:won|winner|lottery|prize|cash reward|claim (?:your|now)|free gift|refund|"
            r"inheritance|crypto|bitcoin|wire transfer|bank account)\b|[$£€₹]\s?\d+",
            re.IGNORECASE,
        ),
    ),
    (
        "Call-to-Action Bait",
        "Directs the recipient to click a link or contact an unverified number quickly.",
        re.compile(
            r"\b(?:click (?:here|the link|below)|tap here|follow this link|call now|reply (?:yes|now|with))\b",
            re.IGNORECASE,
        ),
    ),
]


@lru_cache(maxsize=1)
def load_scam_model():
    """Load the persisted scikit-learn pipeline once per process."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained scam detection model not found at {MODEL_PATH}. "
            "Run training/train_scam_model.py first."
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_model_metadata() -> dict[str, object]:
    """Load saved evaluation metadata for display and transparency."""
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def _extract_model_influential_terms(pipeline, normalized_text: str, top_n: int = 8) -> list[dict[str, object]]:
    """Extract top positive n-grams in the input that push toward Suspicious."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

    tfidf_matrix = vectorizer.transform([normalized_text])
    feature_indices = tfidf_matrix.nonzero()[1]
    if len(feature_indices) == 0:
        return []

    feature_names = vectorizer.get_feature_names_out()
    tfidf_values = tfidf_matrix.toarray()[0]

    # LogisticRegression exposes signed coef_; MultinomialNB exposes feature_log_prob_.
    if hasattr(classifier, "coef_"):
        weights = classifier.coef_[0]
    elif hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    else:
        return []

    contributors: list[tuple[float, str]] = []
    for idx in feature_indices:
        contribution = float(tfidf_values[idx] * weights[idx])
        if contribution > 0:
            contributors.append((contribution, str(feature_names[idx])))

    contributors.sort(reverse=True)
    return [
        {"term": term, "weight": round(score, 4)}
        for score, term in contributors[:top_n]
    ]


def detect_suspicious_patterns(text: str) -> list[dict[str, object]]:
    """Detect transparent regex-based phishing and scam patterns in raw text."""
    findings: list[dict[str, object]] = []

    urls = _URL_PATTERN.findall(text)
    if urls:
        findings.append(
            {
                "category": "Embedded Links / URLs",
                "description": "Contains web links that may lead to fake login or malicious pages.",
                "matches": list(dict.fromkeys(urls))[:5],
            }
        )

    short_urls = _SHORT_URL_PATTERN.findall(text)
    if short_urls:
        findings.append(
            {
                "category": "Shortened URLs",
                "description": "Uses URL shorteners that obscure the real destination domain.",
                "matches": list(dict.fromkeys(short_urls))[:5],
            }
        )

    ip_urls = _IP_URL_PATTERN.findall(text)
    if ip_urls:
        findings.append(
            {
                "category": "Direct IP Address URL",
                "description": "Links to a raw IP address instead of an official domain name.",
                "matches": list(dict.fromkeys(ip_urls))[:5],
            }
        )

    for category, description, pattern in _SUSPICIOUS_PATTERN_RULES:
        matches = [m.group(0) for m in pattern.finditer(text)]
        if matches:
            # Preserve unique matches case-insensitively in order of appearance.
            unique_matches: list[str] = []
            seen: set[str] = set()
            for match in matches:
                lower = match.lower()
                if lower not in seen:
                    seen.add(lower)
                    unique_matches.append(match)
            findings.append(
                {
                    "category": category,
                    "description": description,
                    "matches": unique_matches[:5],
                }
            )

    if re.search(r"!{2,}", text):
        findings.append(
            {
                "category": "Excessive Punctuation",
                "description": "Uses repeated exclamation marks often seen in urgent scam bait.",
                "matches": re.findall(r"!{2,}", text)[:3],
            }
        )

    return findings


def _determine_risk_level(suspicious_probability: float) -> tuple[str, str]:
    """Map predicted probability (%) to classification label and risk tier."""
    if suspicious_probability >= 75.0:
        return "Suspicious", "High Risk"
    if suspicious_probability >= 50.0:
        return "Suspicious", "Moderate Risk"
    return "Legitimate (Estimated)", "Low Risk"


def _build_explanations(
    classification: str,
    suspicious_probability: float,
    influential_terms: list[dict[str, object]],
    patterns: list[dict[str, object]],
) -> list[str]:
    """Generate clear, human-readable explanations for the prediction."""
    reasons: list[str] = []

    if classification == "Suspicious":
        reasons.append(
            f"The machine-learning classifier estimated a {suspicious_probability:.1f}% "
            "probability that this message resembles known spam or phishing patterns."
        )
    else:
        reasons.append(
            f"The machine-learning classifier estimated a low ({suspicious_probability:.1f}%) "
            "spam/phishing probability, meaning the wording aligns more closely with ordinary messages."
        )

    if influential_terms:
        top_terms_str = ", ".join(f'"{item["term"]}"' for item in influential_terms[:5])
        reasons.append(
            f"Keywords/phrases contributing toward a suspicious score: {top_terms_str}."
        )

    for pattern in patterns:
        matched_preview = ", ".join(f'"{m}"' for m in pattern["matches"][:3])
        reasons.append(f"{pattern['category']} detected ({matched_preview}): {pattern['description']}")

    if classification != "Suspicious" and patterns:
        reasons.append(
            "Caution: Even though the overall statistical score is below 50%, specific risky patterns "
            "were detected above—inspect them carefully before taking any action."
        )

    return reasons


def _build_safety_recommendations(
    classification: str,
    patterns: list[dict[str, object]],
) -> list[str]:
    """Generate actionable safety recommendations based on detected signals."""
    categories = {p["category"] for p in patterns}
    recommendations: list[str] = []

    if "Embedded Links / URLs" in categories or "Shortened URLs" in categories or "Direct IP Address URL" in categories:
        recommendations.append(
            "Do not click embedded or shortened links directly. Open the official website or app manually by typing the address yourself."
        )

    if "Credential, OTP, or Verification Request" in categories:
        recommendations.append(
            "Never share OTP codes, PINs, passwords, CVV numbers, or KYC documents via SMS, WhatsApp, or email."
        )

    if "Urgency & Account Threat Language" in categories or "Financial, Prize, or Reward Lure" in categories:
        recommendations.append(
            "Ignore urgent threats or unexpected prize claims; verify account alerts directly using the organization's official customer support number."
        )

    if classification == "Suspicious":
        recommendations.append(
            "Do not reply, download attachments, or transfer money. Report and block the sender if the message is unsolicited."
        )
    else:
        recommendations.append(
            "Continue exercising standard caution: verify the sender's address/number if the message requests money, personal data, or clicking a link."
        )

    return recommendations


def analyze_message_safety(text: str | None, channel: str = "general") -> dict[str, object]:
    """Analyze an SMS, WhatsApp, or email message for scam/phishing risk."""
    safe_text = text if isinstance(text, str) else ""
    normalized = re.sub(r"\s+", " ", safe_text).strip()

    if not normalized:
        return {
            "original_text": safe_text,
            "channel": channel,
            "classification": "",
            "risk_level": "",
            "suspicious_probability": 0.0,
            "legitimate_probability": 0.0,
            "suspicious_terms": [],
            "detected_patterns": [],
            "explanations": [],
            "recommendations": [],
            "disclaimer": ESTIMATE_DISCLAIMER,
            "model_name": "",
        }

    pipeline = load_scam_model()
    metadata = load_model_metadata()

    probabilities = pipeline.predict_proba([normalized])[0]
    legit_prob = round(float(probabilities[0]) * 100.0, 2)
    suspicious_prob = round(float(probabilities[1]) * 100.0, 2)

    classification, risk_level = _determine_risk_level(suspicious_prob)
    influential_terms = _extract_model_influential_terms(pipeline, normalized)
    patterns = detect_suspicious_patterns(safe_text)
    explanations = _build_explanations(classification, suspicious_prob, influential_terms, patterns)
    recommendations = _build_safety_recommendations(classification, patterns)

    return {
        "original_text": safe_text,
        "channel": channel,
        "classification": classification,
        "risk_level": risk_level,
        "suspicious_probability": suspicious_prob,
        "legitimate_probability": legit_prob,
        "suspicious_terms": influential_terms,
        "detected_patterns": patterns,
        "explanations": explanations,
        "recommendations": recommendations,
        "disclaimer": ESTIMATE_DISCLAIMER,
        "model_name": metadata.get("selected_model", "logistic_regression"),
    }
