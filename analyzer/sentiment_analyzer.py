"""VADER-based Sentiment Analysis engine for TextSage.

Uses NLTK's SentimentIntensityAnalyzer with a locally stored vader_lexicon
(no runtime network downloads). Separates:
1. Overall VADER polarity proportions (pos, neg, neu) and normalized compound score.
2. Context-aware detected sentiment words/phrases (accounting for negations and modifiers).
3. Heuristic explanations describing how VADER scored the text as a whole.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer, VaderConstants

BASE_DIR = Path(__file__).resolve().parent.parent
LOCAL_NLTK_DATA_DIR = BASE_DIR / "analyzer" / "nltk_data"

_CLAUSE_BREAK_PATTERN = re.compile(r"[.!?,;:\n]+$")
_STRIP_PUNCT = ".,!?;:\"'()[]{}"


class SentimentResourceError(RuntimeError):
    """Raised when the offline VADER lexicon resource is missing."""


def _ensure_local_nltk_path() -> None:
    """Register the project-local nltk_data directory before default paths."""
    local_path = str(LOCAL_NLTK_DATA_DIR)
    if local_path not in nltk.data.path:
        nltk.data.path.insert(0, local_path)


def _verify_vader_lexicon_available() -> None:
    """Confirm vader_lexicon exists locally; never download during a request."""
    _ensure_local_nltk_path()
    for resource in ("sentiment/vader_lexicon.zip", "sentiment/vader_lexicon/vader_lexicon.txt"):
        try:
            nltk.data.find(resource)
            return
        except LookupError:
            continue

    raise SentimentResourceError(
        "Offline VADER lexicon resource ('vader_lexicon') was not found in "
        f"{LOCAL_NLTK_DATA_DIR}. Run the offline setup command from README.md "
        "before using the Sentiment Analyzer."
    )


@lru_cache(maxsize=1)
def load_vader_analyzer() -> SentimentIntensityAnalyzer:
    """Load and cache SentimentIntensityAnalyzer using the local lexicon."""
    _verify_vader_lexicon_available()
    return SentimentIntensityAnalyzer()


@lru_cache(maxsize=1)
def _get_vader_constants() -> VaderConstants:
    """Cache VADER's negation and degree-modifier constants."""
    return VaderConstants()


def _classify_compound(compound_score: float) -> str:
    """Map VADER's normalized compound score [-1, 1] to a sentiment label."""
    if compound_score >= 0.05:
        return "Positive"
    if compound_score <= -0.05:
        return "Negative"
    return "Neutral"


def _is_negation_token(lower_token: str, constants: VaderConstants) -> bool:
    """Return True if a token acts as a VADER negation cue."""
    return lower_token in constants.NEGATE or lower_token.endswith("n't")


def _extract_sentiment_cues(
    text: str,
    analyzer: SentimentIntensityAnalyzer,
    constants: VaderConstants,
) -> dict[str, object]:
    """Identify lexicon-matched sentiment words/phrases with negation & modifier context.

    These cues show which words/phrases VADER recognizes and how nearby negations
    or degree modifiers affect their directional interpretation; they are not
    presented as exact additive contributions to the final compound score.
    """
    lexicon = analyzer.lexicon
    raw_tokens = text.split()
    text_is_all_caps = text.isupper()

    positive_cues: list[dict[str, object]] = []
    negative_cues: list[dict[str, object]] = []
    seen_phrases: set[str] = set()

    detected_negations: list[str] = []
    detected_boosters: list[str] = []
    detected_dampeners: list[str] = []
    has_contrastive_but = False
    has_all_caps_emphasis = False

    # Store clean lowercase tokens along with clause-boundary flags for lookback.
    # Each entry: (display_word, lower_word, ends_clause, booster_consumed)
    token_history: list[list[object]] = []

    for raw_token in raw_tokens:
        ends_clause = bool(_CLAUSE_BREAK_PATTERN.search(raw_token))
        stripped = raw_token.strip(_STRIP_PUNCT)
        lower_stripped = stripped.lower()

        if lower_stripped == "but":
            has_contrastive_but = True

        if (
            not text_is_all_caps
            and len(stripped) > 1
            and stripped.isalpha()
            and stripped.isupper()
        ):
            has_all_caps_emphasis = True

        # Check exact raw token first (captures emoticons like ":)" or ":("),
        # then stripped lowercase word.
        matched_key = None
        display_word = stripped or raw_token
        if raw_token in lexicon:
            matched_key = raw_token
            display_word = raw_token
        elif lower_stripped and lower_stripped in lexicon:
            matched_key = lower_stripped
            display_word = stripped

        if matched_key is not None:
            base_valence = float(lexicon[matched_key])
            if base_valence != 0.0:
                # Inspect up to 3 preceding tokens in the same clause.
                negator_word = None
                modifier_word = None
                modifier_delta = 0.0

                for dist, prev_item in enumerate(reversed(token_history[-3:]), start=1):
                    prev_display, prev_lower, prev_ends_clause, booster_used = prev_item
                    if prev_ends_clause:
                        break
                    if negator_word is None and _is_negation_token(prev_lower, constants):
                        negator_word = prev_display
                    elif (
                        modifier_word is None
                        and dist <= 2
                        and not booster_used
                        and prev_lower in constants.BOOSTER_DICT
                    ):
                        modifier_word = prev_display
                        modifier_delta = float(constants.BOOSTER_DICT[prev_lower])
                        prev_item[3] = True

                is_caps_word = (
                    not text_is_all_caps
                    and len(stripped) > 1
                    and stripped.isalpha()
                    and stripped.isupper()
                )

                # Build contextual phrase & note.
                phrase_parts: list[str] = []
                context_notes: list[str] = []

                if negator_word:
                    phrase_parts.append(negator_word)
                    detected_negations.append(negator_word)
                    context_notes.append(f"negated by '{negator_word}'")

                if modifier_word:
                    phrase_parts.append(modifier_word)
                    if modifier_delta > 0:
                        detected_boosters.append(modifier_word)
                        context_notes.append(f"intensified by '{modifier_word}'")
                    else:
                        detected_dampeners.append(modifier_word)
                        context_notes.append(f"dampened by '{modifier_word}'")

                if is_caps_word:
                    context_notes.append("ALL-CAPS emphasis")

                phrase_parts.append(display_word)
                phrase = " ".join(phrase_parts)
                phrase_key = phrase.lower()

                if phrase_key not in seen_phrases:
                    seen_phrases.add(phrase_key)
                    # Determine directional sentiment after local negation check.
                    is_positive_in_context = base_valence > 0
                    if negator_word:
                        is_positive_in_context = not is_positive_in_context

                    cue_item = {
                        "phrase": phrase,
                        "lexicon_word": matched_key,
                        "base_valence": round(base_valence, 2),
                        "context_note": ", ".join(context_notes) if context_notes else "lexicon match",
                        "is_negated": bool(negator_word),
                    }
                    if is_positive_in_context:
                        positive_cues.append(cue_item)
                    else:
                        negative_cues.append(cue_item)

        token_history.append([display_word, lower_stripped, ends_clause, False])

    # Sort strongest base lexicon matches first, capping each list cleanly.
    positive_cues.sort(key=lambda item: abs(float(item["base_valence"])), reverse=True)
    negative_cues.sort(key=lambda item: abs(float(item["base_valence"])), reverse=True)

    return {
        "positive_cues": positive_cues[:10],
        "negative_cues": negative_cues[:10],
        "heuristics": {
            "negations": list(dict.fromkeys(detected_negations)),
            "intensifiers": list(dict.fromkeys(detected_boosters)),
            "dampeners": list(dict.fromkeys(detected_dampeners)),
            "has_contrastive_but": has_contrastive_but,
            "has_all_caps_emphasis": has_all_caps_emphasis,
            "exclamation_count": text.count("!"),
        },
    }


def _build_vader_scoring_explanations(
    sentiment_label: str,
    compound: float,
    pos_pct: float,
    neg_pct: float,
    neu_pct: float,
    cues_info: dict[str, object],
) -> list[str]:
    """Explain how VADER arrived at the overall compound and proportion scores."""
    explanations: list[str] = []

    if sentiment_label == "Positive":
        threshold_desc = "at or above VADER's +0.05 positive threshold"
    elif sentiment_label == "Negative":
        threshold_desc = "at or below VADER's -0.05 negative threshold"
    else:
        threshold_desc = "between -0.05 and +0.05 (VADER's neutral range)"

    explanations.append(
        f"VADER produced an overall normalized compound score of {compound:+.4f} "
        f"({threshold_desc}), classifying the text as {sentiment_label}."
    )
    explanations.append(
        f"Across the text's tokens, VADER measured {pos_pct:.1f}% positive, "
        f"{neg_pct:.1f}% negative, and {neu_pct:.1f}% neutral sentiment proportions."
    )

    heuristics = cues_info["heuristics"]
    if heuristics["negations"]:
        neg_list = ", ".join(f'"{w}"' for w in heuristics["negations"][:4])
        explanations.append(
            f"Negation handling applied: words like {neg_list} invert and scale the polarity "
            "of nearby sentiment words."
        )

    if heuristics["intensifiers"] or heuristics["dampeners"]:
        modifiers = heuristics["intensifiers"] + heuristics["dampeners"]
        mod_list = ", ".join(f'"{w}"' for w in modifiers[:4])
        explanations.append(
            f"Degree modifiers detected ({mod_list}): VADER adjusts sentiment intensity "
            "for following sentiment words."
        )

    if heuristics["has_contrastive_but"]:
        explanations.append(
            "Contrastive conjunction ('but') detected: VADER places greater weight on the "
            "clause following 'but' when computing overall polarity."
        )

    if heuristics["exclamation_count"] > 0 or heuristics["has_all_caps_emphasis"]:
        emphasis_notes: list[str] = []
        if heuristics["exclamation_count"] > 0:
            emphasis_notes.append(f"{heuristics['exclamation_count']} exclamation mark(s)")
        if heuristics["has_all_caps_emphasis"]:
            emphasis_notes.append("ALL-CAPS words")
        explanations.append(
            f"Emphasis cues detected ({' and '.join(emphasis_notes)}): VADER amplifies "
            "overall sentiment intensity."
        )

    explanations.append(
        "Note: VADER computes the compound score nonlinearly across full sentences using "
        "punctuation, capitalization, modifiers, and negation rules—detected words below "
        "reflect lexicon cues in context rather than exact additive parts of the compound score."
    )

    return explanations


def analyze_sentiment(text: str | None, category: str = "general") -> dict[str, object]:
    """Analyze sentiment of reviews, feedback, comments, or social media text with VADER."""
    safe_text = text if isinstance(text, str) else ""
    stripped = safe_text.strip()

    if not stripped:
        return {
            "original_text": safe_text,
            "category": category,
            "sentiment_label": "",
            "compound_score": 0.0,
            "compound_percent": 50.0,
            "positive_score": 0.0,
            "negative_score": 0.0,
            "neutral_score": 0.0,
            "positive_percent": 0.0,
            "negative_percent": 0.0,
            "neutral_percent": 0.0,
            "positive_cues": [],
            "negative_cues": [],
            "scoring_explanations": [],
            "heuristics": {},
        }

    analyzer = load_vader_analyzer()
    constants = _get_vader_constants()

    scores = analyzer.polarity_scores(stripped)
    compound = round(float(scores["compound"]), 4)
    pos_raw = round(float(scores["pos"]), 4)
    neg_raw = round(float(scores["neg"]), 4)
    neu_raw = round(float(scores["neu"]), 4)

    pos_pct = round(pos_raw * 100.0, 1)
    neg_pct = round(neg_raw * 100.0, 1)
    neu_pct = round(neu_raw * 100.0, 1)
    # Map compound [-1.0, +1.0] to [0.0%, 100.0%] for the visual polarity gauge.
    compound_percent = round(((compound + 1.0) / 2.0) * 100.0, 1)

    sentiment_label = _classify_compound(compound)
    cues_info = _extract_sentiment_cues(stripped, analyzer, constants)
    scoring_explanations = _build_vader_scoring_explanations(
        sentiment_label=sentiment_label,
        compound=compound,
        pos_pct=pos_pct,
        neg_pct=neg_pct,
        neu_pct=neu_pct,
        cues_info=cues_info,
    )

    return {
        "original_text": safe_text,
        "category": category,
        "sentiment_label": sentiment_label,
        "compound_score": compound,
        "compound_percent": compound_percent,
        "positive_score": pos_raw,
        "negative_score": neg_raw,
        "neutral_score": neu_raw,
        "positive_percent": pos_pct,
        "negative_percent": neg_pct,
        "neutral_percent": neu_pct,
        "positive_cues": cues_info["positive_cues"],
        "negative_cues": cues_info["negative_cues"],
        "scoring_explanations": scoring_explanations,
        "heuristics": cues_info["heuristics"],
    }
