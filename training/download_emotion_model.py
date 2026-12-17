"""Download the quantized INT8 ONNX emotion model locally for offline inference.

Source: SamLowe/roberta-base-go_emotions-onnx (MIT License)
Destination: analyzer/ml_models/emotion_model/
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

BASE_DIR = Path(__file__).resolve().parent.parent
TARGET_DIR = BASE_DIR / "analyzer" / "ml_models" / "emotion_model"
REPO_ID = "SamLowe/roberta-base-go_emotions-onnx"

REQUIRED_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "onnx/model_quantized.onnx",
    "onnx/ort_config_quantized.json",
    "README.md",
]


def download_emotion_model() -> Path:
    """Download required quantized ONNX and tokenizer files into TARGET_DIR."""
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_FILES:
        print(f"Downloading {filename}...")
        hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            local_dir=str(TARGET_DIR),
        )
    print(f"All model files downloaded to: {TARGET_DIR}")
    return TARGET_DIR


if __name__ == "__main__":
    download_emotion_model()
