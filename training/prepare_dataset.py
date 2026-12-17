"""Download and prepare the combined SMS Spam + Email Phishing dataset.

Sources:
1. UCI Machine Learning Repository - SMS Spam Collection
   https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
2. Hugging Face (zefang-liu/phishing-email-dataset) - Phishing_Email.csv
   https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/main/Phishing_Email.csv

Output:
- datasets/combined_messages.csv (columns: text, label, source, original_label)
- datasets/dataset_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import urllib.request
import zipfile

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
RAW_DIR = DATASETS_DIR / "raw"

UCI_SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
PHISHING_EMAIL_URL = (
    "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset"
    "/resolve/main/Phishing_Email.csv"
)


def download_file(url: str, destination: Path) -> Path:
    """Download a file from `url` to `destination` if not already cached."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Using cached file: {destination}")
        return destination

    print(f"Downloading {url} -> {destination}")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "TextSage-DatasetPrep/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as out:
        while True:
            chunk = response.read(65536)
            if not chunk:
                break
            out.write(chunk)
    return destination


def normalize_message_text(value: object) -> str:
    """Normalize whitespace without stripping URLs, punctuation, or digits."""
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", value).strip()


def load_uci_sms_dataset() -> pd.DataFrame:
    """Download, extract, and standardize the UCI SMS Spam Collection."""
    zip_path = RAW_DIR / "sms_spam_collection.zip"
    extract_dir = RAW_DIR / "sms_spam_collection"
    download_file(UCI_SMS_URL, zip_path)

    tsv_path = extract_dir / "SMSSpamCollection"
    if not tsv_path.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    df = pd.read_csv(
        tsv_path,
        sep="\t",
        header=None,
        names=["original_label", "text"],
        encoding="utf-8",
    )
    label_map = {"ham": 0, "spam": 1}
    df["label"] = df["original_label"].str.strip().str.lower().map(label_map)
    df["source"] = "uci_sms_spam"
    return df[["text", "label", "source", "original_label"]]


def load_phishing_email_dataset() -> pd.DataFrame:
    """Download and standardize the Phishing_Email.csv dataset."""
    csv_path = RAW_DIR / "Phishing_Email.csv"
    download_file(PHISHING_EMAIL_URL, csv_path)

    df = pd.read_csv(csv_path, encoding="utf-8")

    # Identify expected columns across known versions of Phishing_Email.csv.
    text_col = "Email Text" if "Email Text" in df.columns else "text"
    label_col = "Email Type" if "Email Type" in df.columns else "email_type"
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Unexpected columns in Phishing_Email.csv: {list(df.columns)}")

    df = df.rename(columns={text_col: "text", label_col: "original_label"})
    label_map = {"safe email": 0, "phishing email": 1}
    df["label"] = df["original_label"].astype(str).str.strip().str.lower().map(label_map)
    df["source"] = "phishing_email_dataset"
    return df[["text", "label", "source", "original_label"]]


def prepare_combined_dataset() -> dict[str, object]:
    """Combine, clean, deduplicate, and save the unified dataset."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    sms_df = load_uci_sms_dataset()
    email_df = load_phishing_email_dataset()

    combined = pd.concat([sms_df, email_df], ignore_index=True)
    raw_count = len(combined)

    # Drop invalid labels and empty/missing texts.
    combined = combined.dropna(subset=["text", "label"]).copy()
    combined["label"] = combined["label"].astype(int)
    combined["text"] = combined["text"].apply(normalize_message_text)
    combined = combined[combined["text"].str.len() > 0].copy()

    # Drop any text that appears with conflicting labels, then deduplicate exact texts.
    label_nunique = combined.groupby("text")["label"].nunique()
    conflicting_texts = set(label_nunique[label_nunique > 1].index)
    if conflicting_texts:
        combined = combined[~combined["text"].isin(conflicting_texts)].copy()

    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(combined)

    output_csv = DATASETS_DIR / "combined_messages.csv"
    combined.to_csv(output_csv, index=False, encoding="utf-8")

    summary = {
        "sources": {
            "uci_sms_spam": {
                "url": UCI_SMS_URL,
                "raw_rows": int(len(sms_df)),
                "retained_rows": int((combined["source"] == "uci_sms_spam").sum()),
            },
            "phishing_email_dataset": {
                "url": PHISHING_EMAIL_URL,
                "raw_rows": int(len(email_df)),
                "retained_rows": int((combined["source"] == "phishing_email_dataset").sum()),
            },
        },
        "raw_total_rows": int(raw_count),
        "conflicting_texts_removed": int(len(conflicting_texts)),
        "duplicate_rows_removed": int(duplicates_removed),
        "final_rows": int(len(combined)),
        "label_distribution": {
            "legitimate_0": int((combined["label"] == 0).sum()),
            "suspicious_1": int((combined["label"] == 1).sum()),
        },
        "output_csv": str(output_csv.relative_to(BASE_DIR)).replace("\\", "/"),
    }

    summary_path = DATASETS_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    prepare_combined_dataset()
