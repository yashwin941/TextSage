
"""Offline Emotion Detection engine using INT8 ONNX Runtime and GoEmotions.

Loads the locally stored SamLowe/roberta-base-go_emotions-onnx quantized model
and tokenizer (never downloading during user requests), applies sigmoid
activation for multi-label classification across all 28 GoEmotions labels,
and transparently aggregates them into seven target emotion categories:
Joy, Sadness, Anger, Fear, Love, Surprise, and Neutral.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


BASE_DIR = Path(__file__).resolve().parent.parent
EMOTION_MODEL_DIR = BASE_DIR / "analyzer" / "ml_models" / "emotion_model"
ONNX_MODEL_PATH = EMOTION_MODEL_DIR / "onnx" / "model_quantized.onnx"
TOKENIZER_PATH = EMOTION_MODEL_DIR / "tokenizer.json"
CONFIG_PATH = EMOTION_MODEL_DIR / "config.json"

MAX_SEQUENCE_LENGTH = 512
SECONDARY_EMOTION_THRESHOLD = 20.0


# Complete, non-overlapping partition of all 28 GoEmotions labels.
EMOTION_GROUP_MAPPING: dict[str, tuple[str, ...]] = {
    "Joy": (
        "joy", "amusement", "excitement", "optimism",
        "pride", "relief", "approval",
    ),
    "Love": (
        "love", "caring", "admiration", "gratitude", "desire",
    ),
    "Sadness": (
        "sadness", "disappointment", "grief", "remorse",
        "embarrassment",
    ),
    "Anger": (
        "anger", "annoyance", "disapproval", "disgust",
    ),
    "Fear": (
        "fear", "nervousness",
    ),
    "Surprise": (
        "surprise", "confusion", "curiosity", "realization",
    ),
    "Neutral": (
        "neutral",
    ),
}


# Reverse lookup from each GoEmotions label to its target category.
RAW_LABEL_TO_CATEGORY: dict[str, str] = {
    raw_label: category
    for category, raw_labels in EMOTION_GROUP_MAPPING.items()
    for raw_label in raw_labels
}


class EmotionResourceError(RuntimeError):
    """Raised when local emotion model resources are missing or invalid."""


def _verify_local_model_files() -> None:
    """Verify all required ONNX and tokenizer files exist locally."""

    required_files = (
        ONNX_MODEL_PATH,
        TOKENIZER_PATH,
        CONFIG_PATH,
    )

    missing = [
        str(path.relative_to(BASE_DIR)).replace("\\", "/")
        for path in required_files
        if not path.is_file()
    ]

    if missing:
        raise EmotionResourceError(
            "Offline emotion model files are missing: "
            + ", ".join(missing)
            + ". Run 'python training/download_emotion_model.py' during setup."
        )


@lru_cache(maxsize=1)
def load_emotion_runtime() -> tuple[
    ort.InferenceSession,
    Tokenizer,
    dict[int, str],
]:
    """Load and cache the ONNX session, tokenizer, and label mapping."""

    _verify_local_model_files()

    # Load and validate model configuration.
    try:
        config = json.loads(
            CONFIG_PATH.read_text(encoding="utf-8")
        )

        id2label = {
            int(idx): str(label).lower()
            for idx, label in config["id2label"].items()
        }

    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        AttributeError,
        ValueError,
        TypeError,
    ) as exc:
        raise EmotionResourceError(
            f"Emotion model configuration is invalid: {exc}"
        ) from exc

    # Ensure the configuration contains exactly the expected 28 labels.
    expected_labels = set(RAW_LABEL_TO_CATEGORY)
    actual_labels = set(id2label.values())

    if (
        len(id2label) != 28
        or len(actual_labels) != 28
        or actual_labels != expected_labels
        or set(id2label.keys()) != set(range(28))
    ):
        raise EmotionResourceError(
            "Emotion model configuration must contain exactly "
            "the 28 expected GoEmotions labels."
        )

    # Load tokenizer and ONNX model.
    try:
        tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        tokenizer.enable_truncation(max_length=MAX_SEQUENCE_LENGTH)

        session = ort.InferenceSession(
            str(ONNX_MODEL_PATH),
            providers=["CPUExecutionProvider"],
        )

    except Exception as exc:
        raise EmotionResourceError(
            f"Could not load the local emotion model: {exc}"
        ) from exc

    # Validate ONNX model input and output structure.
    input_names = {item.name for item in session.get_inputs()}
    output_names = {item.name for item in session.get_outputs()}

    if not {"input_ids", "attention_mask"}.issubset(input_names):
        raise EmotionResourceError(
            "Emotion ONNX model has an unexpected input structure."
        )

    if "logits" not in output_names:
        raise EmotionResourceError(
            "Emotion ONNX model does not provide the expected logits output."
        )

    return session, tokenizer, id2label


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable element-wise sigmoid scores."""

    clipped = np.clip(logits, -60.0, 60.0)

    return 1.0 / (1.0 + np.exp(-clipped))


def _build_explanation(
    primary: dict[str, object],
    secondary_emotions: list[dict[str, object]],
    raw_predictions: list[dict[str, object]],
    was_truncated: bool,
) -> str:
    """Generate a transparent explanation of the emotion prediction."""

    primary_name = primary["emotion"]
    primary_score = primary["confidence"]
    driven_by = primary["driven_by"]

    if str(driven_by).lower() == str(primary_name).lower():
        lead_sentence = (
            f"The primary detected emotion is {primary_name} "
            f"({primary_score:.1f}% model score)."
        )
    else:
        lead_sentence = (
            f"The primary detected emotion is {primary_name} "
            f"({primary_score:.1f}% model score), "
            f"driven by the GoEmotions sub-label '{driven_by}'."
        )

    parts = [lead_sentence]

    if secondary_emotions:
        secondary_summary = ", ".join(
            f"{item['emotion']} ({item['confidence']:.1f}%)"
            for item in secondary_emotions
        )

        parts.append(
            "Because this model supports multi-label emotion detection, "
            f"secondary emotions were also detected: {secondary_summary}."
        )

    else:
        parts.append(
            "No other emotion category crossed the "
            f"{SECONDARY_EMOTION_THRESHOLD:.1f}% "
            "multi-label secondary threshold."
        )

    top_raw_summary = ", ".join(
        f"{item['raw_label']} ({item['confidence']:.1f}%)"
        for item in raw_predictions[:3]
    )

    parts.append(
        f"Top underlying GoEmotions signals: {top_raw_summary}."
    )

    if was_truncated:
        parts.append(
            f"Note: Input exceeded {MAX_SEQUENCE_LENGTH} RoBERTa tokens "
            "and was truncated for inference."
        )

    return " ".join(parts)


def detect_emotions(
    text: str | None,
    category: str = "general",
) -> dict[str, object]:
    """Detect primary and secondary emotions using offline ONNX GoEmotions."""

    safe_text = text if isinstance(text, str) else ""
    stripped = safe_text.strip()

    # Handle empty input without loading the model.
    if not stripped:
        return {
            "original_text": safe_text,
            "category": category,
            "primary_emotion": None,
            "secondary_emotions": [],
            "ranked_emotions": [],
            "raw_predictions": [],
            "explanation": "",
            "was_truncated": False,
            "mapping_info": EMOTION_GROUP_MAPPING,
        }

    session, tokenizer, id2label = load_emotion_runtime()

    # Check token count before truncation.
    # Use a separate tokenizer instance to avoid changing the cached
    # tokenizer's truncation settings during concurrent requests.
    full_tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    full_encoding = full_tokenizer.encode(stripped)

    was_truncated = len(full_encoding.ids) > MAX_SEQUENCE_LENGTH

    # The cached tokenizer already has truncation enabled.
    encoding = tokenizer.encode(stripped)

    input_ids = np.array(
        [encoding.ids],
        dtype=np.int64,
    )

    attention_mask = np.array(
        [encoding.attention_mask],
        dtype=np.int64,
    )

    # Run ONNX inference.
    try:
        logits = session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            },
        )[0]

    except Exception as exc:
        raise EmotionResourceError(
            f"Emotion model inference failed: {exc}"
        ) from exc

    # Validate model output shape.
    if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != 28:
        raise EmotionResourceError(
            "Emotion model returned an unexpected output shape. "
            "Expected one prediction containing 28 emotion scores."
        )

    probs = _sigmoid(logits[0])

    # Convert all 28 model outputs into label-score pairs.
    raw_scores: dict[str, float] = {
        id2label[idx]: float(probs[idx])
        for idx in range(len(probs))
    }

    # Aggregate the 28 labels into seven target categories.
    ranked_emotions: list[dict[str, object]] = []

    for target_emotion, mapped_labels in EMOTION_GROUP_MAPPING.items():

        sublabel_pairs = [
            (label, raw_scores[label])
            for label in mapped_labels
        ]

        # Use the strongest underlying label for each category.
        top_sublabel, max_score = max(
            sublabel_pairs,
            key=lambda item: item[1],
        )

        score_percentage = round(max_score * 100.0, 1)

        contributing_sublabels = [
            {
                "label": label,
                "confidence": round(score * 100.0, 1),
            }
            for label, score in sorted(
                sublabel_pairs,
                key=lambda item: item[1],
                reverse=True,
            )
            if score * 100.0 >= 5.0
        ]

        ranked_emotions.append(
            {
                "emotion": target_emotion,
                "confidence": score_percentage,
                "driven_by": top_sublabel,
                "mapped_labels": list(mapped_labels),
                "contributing_sublabels": contributing_sublabels,
            }
        )

    # Rank categories from highest to lowest model score.
    ranked_emotions.sort(
        key=lambda item: item["confidence"],
        reverse=True,
    )

    primary_emotion = ranked_emotions[0]

    # Secondary emotions must cross the configured threshold.
    # Neutral is excluded from secondary emotion reporting.
    secondary_emotions = [
        item
        for item in ranked_emotions[1:]
        if (
            float(item["confidence"]) >= SECONDARY_EMOTION_THRESHOLD
            and item["emotion"] != "Neutral"
        )
    ]

    # Preserve all underlying GoEmotions signals for transparency.
    raw_predictions = [
        {
            "raw_label": raw_label,
            "target_emotion": RAW_LABEL_TO_CATEGORY[raw_label],
            "confidence": round(score * 100.0, 1),
        }
        for raw_label, score in sorted(
            raw_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]

    # Show the top six labels and any additional labels scoring >= 10%.
    top_raw_predictions = [
        item
        for index, item in enumerate(raw_predictions)
        if index < 6 or item["confidence"] >= 10.0
    ][:10]

    explanation = _build_explanation(
        primary=primary_emotion,
        secondary_emotions=secondary_emotions,
        raw_predictions=top_raw_predictions,
        was_truncated=was_truncated,
    )

    return {
        "original_text": safe_text,
        "category": category,
        "primary_emotion": primary_emotion,
        "secondary_emotions": secondary_emotions,
        "ranked_emotions": ranked_emotions,
        "raw_predictions": top_raw_predictions,
        "explanation": explanation,
        "was_truncated": was_truncated,
        "mapping_info": EMOTION_GROUP_MAPPING,
    }
