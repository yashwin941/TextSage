# TextSage — NLP Text Analyzer, Spell Checker, Scam Detector & Sentiment Analyzer

**TextSage** is a web-based Natural Language Processing (NLP) and Machine Learning application built with Django and Python. It provides four integrated tools:

1. **NLP Text Analyzer & Spell Checker** (`/`): text statistics, tokenization, word frequencies, spell checking, Levenshtein Minimum Edit Distance suggestions, and regex-based text cleaning.
2. **Scam & Phishing Message Detector** (`/scam-detector/`): a TF-IDF + Machine Learning classifier that estimates suspicious-message risk, highlights suspicious patterns, and provides safety recommendations.
3. **Sentiment Analyzer** (`/sentiment-analyzer/`): an offline NLTK VADER-based tool that classifies text as Positive, Negative, or Neutral and explains sentiment cues.
4. **Emotion Detector** (`/emotion-detector/`): an offline, transformer-based emotion detection tool using a quantized RoBERTa ONNX model. It identifies seven emotion categories, including Joy, Sadness, Anger, Fear, Love, Surprise, and Neutral, and can identify multiple emotions in one text.
---

## Project Overview

**TextSage** is a web-based Natural Language Processing (NLP) and Machine Learning platform that brings four text intelligence tools together in one Django application.

The platform helps users analyze written text, identify potential scam and phishing messages, understand sentiment, and detect emotions expressed in natural language.

Its four integrated modules are:

- **NLP Text Analyzer & Spell Checker:** Performs text statistics, tokenization, word-frequency analysis, dictionary-based spell checking, Levenshtein Minimum Edit Distance suggestions, and regex-based text cleaning.
- **Scam & Phishing Detector:** Uses a TF-IDF and Logistic Regression machine learning pipeline, supported by pattern-based checks, to estimate suspicious-message risk.
- **Sentiment Analyzer:** Uses the offline NLTK VADER analyzer to classify text as Positive, Negative, or Neutral and display sentiment-related cues.
- **Emotion Detector:** Uses a quantized RoBERTa transformer model through ONNX Runtime to identify seven emotion categories and detect multiple emotions within a single text.

The application separates responsibilities into modular NLP engines, Django views, URL routing, and HTML templates. Its machine learning and NLP inference components run locally using pre-downloaded resources, without requiring external APIs during normal user requests.

Each module has its own interface and processing logic, while sharing a consistent responsive dashboard design.
---

## Objectives

- Implement foundational NLP text processing pipelines in Python using regular expressions and dictionary-based spell checking.
- Demonstrate a manual dynamic-programming implementation of the **Levenshtein Minimum Edit Distance** algorithm rather than relying blindly on black-box correction functions.
- Rank candidate spelling corrections transparently using minimum edit distance and English word usage frequency.
- Connect the NLP engine to a clean, responsive Django frontend that preserves original user input while presenting structured analysis results.
- Verify both the NLP engine and web views with automated Django unit and integration tests.

---

## Features

1. **Word, Sentence, and Character Counter (`compute_text_statistics`)**
   - Counts total words using the word tokenizer.
   - Counts total sentences by splitting on sentence-ending punctuation (`.`, `!`, `?`).
   - Counts total characters including spaces (`len(text)`) and characters excluding whitespace (`re.sub(r"\s+", "", text)`).

2. **Text Tokenization (`tokenize_words`)**
   - Extracts individual word tokens using the regular expression `\b[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?\b` (supporting contractions such as `isn't` and alphanumeric tokens).
   - Preserves original word casing for display.

3. **Word Frequency Analysis (`compute_word_frequency`)**
   - Counts unique word occurrences case-insensitively using `collections.Counter`.
   - Sorts entries in descending order of frequency (with alphabetical ordering as a deterministic tie-breaker).

4. **Spell Checking (`detect_misspelled_words`)**
   - Uses `pyspellchecker` (`SpellChecker.unknown`) to detect misspelled English words.
   - Ignores numeric tokens and all-uppercase abbreviations (such as `NLP`, `HTML`, `AI`, and `API`).
   - Avoids reporting duplicate mistakes (case-insensitively) and preserves the first observed original spelling for display.

5. **Spelling Correction Suggestions using Levenshtein Minimum Edit Distance (`levenshtein_distance` & `get_spelling_suggestions`)**
   - Manually implements the Levenshtein minimum edit distance algorithm via dynamic programming with unit cost (`1`) for insertion, deletion, and substitution operations.
   - Retrieves candidate words from `pyspellchecker.candidates(...)`, ranks them primarily by ascending Levenshtein edit distance (with `word_usage_frequency` descending as a tie-breaker), and returns up to **3** suggestions per misspelled word along with each suggestion's edit distance (`d`).

6. **Regex-Based Text Cleaning (`clean_text`)**
   - Removes unwanted special symbols using `[^A-Za-z0-9\s.,!?;:'"()-]` while preserving meaningful punctuation.
   - Normalizes consecutive spaces, tabs, and line breaks into single spaces.
   - Returns the cleaned text separately while keeping the original input unchanged in the input area.

- **Scam & Phishing Message Detection (`analyzer/scam_detector.py` & `training/`)**:
  7. **Legitimate vs. Suspicious Classification & Risk Probability**: Loads the pre-trained `joblib` pipeline (`analyzer/ml_models/scam_classifier.joblib`) to estimate spam/phishing probability (`0–100%`) and map it to `Low Risk`, `Moderate Risk`, or `High Risk`.
  8. **Suspicious Words, Patterns & Explainability**: Combines positive TF-IDF + classifier feature weights with regex pattern checks (embedded URLs, shortened URLs, IP links, urgency threats, OTP/credential/KYC requests, and financial/prize lures) to explain *why* a message was flagged.
  9. **Safety Recommendations & Honest Estimation Disclaimer**: Surfaces tailored safety steps and explicitly communicates that predictions are probabilistic estimates—never a guarantee of safety.

- **Sentiment Analysis (`analyzer/sentiment_analyzer.py`)**:
  10. **Positive / Negative / Neutral Classification**: Uses NLTK's **VADER** (`SentimentIntensityAnalyzer`) with standard compound score thresholds (`>= 0.05` Positive, `<= -0.05` Negative, `-0.05` to `0.05` Neutral).
  11. **Polarity Proportions & Visual Representation**: Reports `pos`, `neg`, `neu`, and `compound` (`-1.0` to `+1.0`) scores alongside a compound polarity gauge and token proportion bars.
  12. **Context-Aware Word Cues & VADER Explanations**: Separates lexicon-matched words/phrases (accounting for local negations like `"not good"` and degree modifiers like `"very helpful"`) from heuristic explanations of how VADER scored the text.
- **Emotion Detection (`analyzer/emotion_detector.py`)**:
  13. **Seven Emotion Categories**: Uses a quantized RoBERTa transformer model to classify text into Joy, Love, Sadness, Anger, Fear, Surprise, and Neutral.
  14. **Multi-Label Emotion Detection**: Uses independent sigmoid scores to identify multiple emotions in a single text rather than forcing every input into one category.
  15. **Underlying Emotion Signals**: Displays contributing GoEmotions labels to provide additional insight into the model's predictions.
  16. **Offline Inference**: Runs locally using ONNX Runtime and pre-downloaded model files without external API calls.
---

## Technologies Used

- **Python (`3.13.2`)** — Core programming language and standard library modules (`re`, `collections.Counter`, `json`, `pathlib`).
- **Django (`6.1.4`)** — Web framework for URL routing, views, CSRF protection, template rendering, and automated testing.
- **scikit-learn (`1.10.0`), pandas (`3.1.2`), numpy (`2.5.5`), joblib (`1.6.0`)** — Dataset preparation, TF-IDF vectorization, Logistic Regression and Multinomial Naive Bayes training/evaluation, and serialized scam-classifier inference.
- **NLTK (`3.10.4` + offline `vader_lexicon`)** — Lexicon- and rule-based VADER sentiment analysis stored locally in `analyzer/nltk_data/`.
- **Hugging Face Hub (`2.7.0`)** — Downloads the pre-trained GoEmotions ONNX model and its tokenizer/configuration files during initial setup.
- **ONNX Runtime (`1.32.0`) and Tokenizers (`0.23.3`)** — Run the quantized RoBERTa emotion model locally and tokenize input text for inference.
- **HTML5 / CSS3 / Vanilla JavaScript** — Responsive dashboard templates (`index.html`, `scam_detector.html`, `sentiment_analyzer.html`, `emotion_detector.html`), styling (`style.css`), live character counter, and Clear reset (`script.js`).
- **pyspellchecker (`0.9.1`)** — English dictionary lookup, unknown word detection, correction candidates, and word usage frequencies.
- **Regular Expressions and Dynamic Programming** — Text tokenization, cleaning, pattern detection, and manual Levenshtein Minimum Edit Distance calculation.

## NLP Concepts Used and Explanations

### 1. Regular Expressions (Regex)
Regular expressions define patterns for matching and transforming text. In TextSage:
- **Tokenization** uses `\b[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?\b` to separate words from surrounding punctuation while keeping apostrophes inside contractions intact.
- **Sentence Segmentation** splits on `[.!?]+` to count sentences cleanly even when punctuation repeats (e.g., `!!`).
- **Text Cleaning** uses `[^A-Za-z0-9\s.,!?;:'"()-]` to strip noisy symbols and `\s+` to collapse irregular spacing and newlines.

### 2. Tokenization & Case Normalization
Tokenization breaks raw text into discrete word units (tokens). TextSage preserves original token casing for readability in the Tokenization and Spell Checker cards, while applying `.lower()` during Word Frequency counting so `NLP` and `nlp` are counted as the same term.

### 3. Term Frequency Distribution
Counting how often each normalized word appears helps summarize dominant terms in a passage. Sorting frequencies in descending order highlights the most repeated words first.

### 4. Dictionary-Based Spell Checking
Each unique lowercase alphabetic word is checked against an English word frequency dictionary via `pyspellchecker`. All-uppercase acronyms (`NLP`, `HTML`, `AI`, `API`) and numeric tokens are skipped to prevent false positives on common technical abbreviations.

### 5. Levenshtein Minimum Edit Distance
Minimum edit distance measures how dissimilar two strings are by counting the minimum number of single-character edits needed to transform a misspelled `source` word into a `target` candidate:
- **Insertion** (e.g., `studing` → `studying`, distance = `1`)
- **Deletion** (e.g., `studying` → `studing`, distance = `1`)
- **Substitution** (e.g., `cat` → `cut`, distance = `1`)

TextSage builds a `(m + 1) × (n + 1)` dynamic programming matrix `dp`, where `dp[i][j]` stores the edit distance between `source[:i]` and `target[:j]`. Candidates generated by `pyspellchecker` are scored with this custom `levenshtein_distance()` function and ranked from lowest edit distance upward, breaking equal-distance ties using English word usage frequency.

---

## Scam & Phishing Detector: Datasets, Training, Evaluation & Limitations

### Dataset Sources
The model is trained offline (`training/prepare_dataset.py` and `training/train_scam_model.py`) on two publicly available labelled datasets combined into a unified binary schema (`0 = legitimate`, `1 = suspicious`):

1. **UCI SMS Spam Collection** (`https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip`)
   - Raw rows: `5,572` (`ham` → `0`, `spam` → `1`)
   - Retained after cleaning/deduplication: `5,158`
2. **Phishing Email Dataset (`zefang-liu/phishing-email-dataset`)** (`https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/main/Phishing_Email.csv`)
   - Raw rows: `18,650` (`Safe Email` → `0`, `Phishing Email` → `1`)
   - Retained after cleaning/deduplication: `17,513`

### Preprocessing & Split
- Dropped null/empty messages and rows with invalid labels.
- Normalized whitespace while **preserving** URLs, digits, and currency/punctuation signals (crucial for phishing detection).
- Removed `1` conflicting duplicate text and `999` exact duplicate texts, yielding **`22,671` unique messages** (`15,493` legitimate, `7,178` suspicious).
- Performed a stratified **80/20** split (`18,136` training / `4,535` test) stratified jointly by both dataset source and class label.

### Model Training & Evaluation Results
Both **Logistic Regression** (`alpha=0.5`, `class_weight="balanced"`, `max_iter=1000`) and **Multinomial Naive Bayes** (`alpha=0.5`) were trained with `TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=2, max_features=25000)`:

| Model | 5-Fold CV F1 | Test Accuracy | Precision | Recall | Test F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **0.9503** | **0.9687** | 0.9462 | **0.9554** | **0.9508** | **0.9937** |
| Multinomial Naive Bayes | 0.9316 | 0.9621 | **0.9560** | 0.9227 | 0.9391 | 0.9914 |

**Per-Source Held-Out Test Performance (Selected Model: Logistic Regression):**
- **Email Phishing (`3,504` test samples)**: Accuracy `0.9746`, Precision `0.9765`, Recall `0.9549`, F1 `0.9656`
- **SMS Spam (`1,031` test samples)**: Accuracy `0.9486`, Precision `0.7193`, Recall `0.9609`, F1 `0.8227`
- **Confusion Matrix (Overall `4,535` test samples)**: `TN=3021`, `FP=78`, `FN=64`, `TP=1372`.

**Selection Decision**: Logistic Regression outperformed Multinomial Naive Bayes on 5-fold CV F1, Test Accuracy, Recall, F1-Score, and ROC-AUC, and was saved via `joblib` to `analyzer/ml_models/scam_classifier.joblib` (with metrics recorded in `analyzer/ml_models/model_metadata.json`).

### Limitations
- **Probabilistic Estimates Only**: Predictions are statistical estimates based on text patterns in historical datasets and never guarantee that a message is safe or malicious.
- **SMS Precision vs. Recall Trade-off**: Using `class_weight="balanced"` achieves high recall on SMS spam (`0.9609`) at the expense of lower precision (`0.7193`), meaning some brief benign SMS messages with promotional or numeric phrasing may be flagged conservatively.
- **No WhatsApp-Native Corpus or Metadata**: The training corpus consists of SMS and email text; WhatsApp messages are analyzed based on shared linguistic/link patterns rather than sender phone numbers, forwarding tags, images, or domain WHOIS/SSL reputation.
- **Zero-Day / Obfuscated Attacks**: Novel social-engineering wording, homoglyph domains, or image-only scams without text cues may evade text-based TF-IDF detection.

---

## Sentiment Analyzer: VADER Setup & Limitations

### Offline `vader_lexicon` Setup
To ensure the Sentiment Analyzer works **100% offline** and never triggers network downloads during user requests, `vader_lexicon` is stored locally under `analyzer/nltk_data/`. If setting up on a fresh machine where `analyzer/nltk_data/sentiment/vader_lexicon.zip` is missing, download it once during setup:

```powershell
.\venv\Scripts\python.exe -c "import nltk; nltk.download('vader_lexicon', download_dir='analyzer/nltk_data')"
```

If the local lexicon is absent at runtime, `analyzer/sentiment_analyzer.py` raises `SentimentResourceError` and the `/sentiment-analyzer/` view displays a setup notice instead of downloading at request time.

### Limitations
- **Sarcasm & Irony**: As a lexicon- and rule-based analyzer, VADER can misclassify subtle sarcasm (e.g., praising a broken feature ironically).
- **Domain-Specific & English Scope**: VADER's lexicon is tuned for general English social media, reviews, and feedback; specialized technical jargon or non-English text may receive `Neutral` scores.
- **Non-Additive Scoring**: VADER applies nonlinear normalization and clause-level heuristics (negations, intensifiers, `"but"`, capitalization, punctuation), so detected lexicon words indicate directional cues in context rather than exact additive parts of the `compound` score.

---
## Emotion Detector: Model Architecture, Processing & Limitations

### Model and Architecture

TextSage uses the pre-trained **RoBERTa GoEmotions model** (`SamLowe/roberta-base-go_emotions-onnx`) in its quantized INT8 ONNX format.

- **Model Architecture:** RoBERTa-based transformer.
- **Training Labels:** 28 original GoEmotions labels.
- **Output Type:** Multi-label classification using independent sigmoid scores.
- **Runtime:** ONNX Runtime with CPU inference.
- **Tokenization:** Hugging Face Tokenizers.
- **Execution:** Local inference using downloaded model and tokenizer files.

### Emotion Categories

The original 28 GoEmotions labels are grouped into seven application-level categories:

| Category | Included Labels |
|---|---|
| Joy | Joy, amusement, excitement, optimism, pride, relief, approval |
| Love | Love, caring, admiration, gratitude, desire |
| Sadness | Sadness, disappointment, grief, remorse, embarrassment |
| Anger | Anger, annoyance, disapproval, disgust |
| Fear | Fear, nervousness |
| Surprise | Surprise, confusion, curiosity, realization |
| Neutral | Neutral |

This grouping is an application-level simplification of the original model labels.

### Multi-Label Prediction

Unlike single-label classification, the model can identify multiple emotions in one text.

- Independent sigmoid scores are calculated for the original emotion labels.
- The highest-scoring application category is displayed as the primary emotion.
- Additional categories can be displayed as secondary emotions when they meet the configured threshold.
- Scores are independent and do not add up to 100%.
- Underlying GoEmotions labels are displayed to provide additional insight into the prediction.

### Offline Inference

The model and tokenizer are downloaded once during setup and stored locally under `analyzer/ml_models/emotion_model/`.

ONNX Runtime performs inference locally. Normal user requests do not require Hugging Face downloads or external API calls.

### Limitations

- **Context and Sarcasm:** The model may misunderstand sarcasm, irony, or emotions that depend heavily on conversational context.
- **English-Language Focus:** Predictions may be less reliable for languages or writing styles not adequately represented in the model's training data.
- **Grouped Categories:** The seven application categories combine multiple original labels, so some distinctions between individual emotions are lost.
- **Independent Scores:** Model scores are not calibrated probabilities and should not be interpreted as certainty.
- **Model Limitations:** Predictions depend on the original GoEmotions training data and may not represent every individual's emotional expression accurately.
- **Not a Psychological Assessment:** The detector identifies textual emotion signals; it does not determine a person's actual emotional or mental state.
## Project Folder Structure

```text
TextSage/
├── analyzer/
│   ├── migrations/
│   ├── ml_models/
│   │   ├── emotion_model/
│   │   │   ├── onnx/
│   │   │   │   ├── model_quantized.onnx       # Quantized RoBERTa emotion model (downloaded separately)
│   │   │   │   └── ort_config_quantized.json
│   │   │   ├── config.json
│   │   │   ├── tokenizer.json
│   │   │   ├── tokenizer_config.json
│   │   │   ├── special_tokens_map.json
│   │   │   ├── vocab.json
│   │   │   ├── merges.txt
│   │   │   └── README.md
│   │   ├── scam_classifier.joblib             # Saved TF-IDF + Logistic Regression pipeline
│   │   └── model_metadata.json                # Scam model evaluation metadata
│   ├── nltk_data/
│   │   └── sentiment/
│   │       └── vader_lexicon.zip               # Offline VADER sentiment lexicon
│   ├── static/
│   │   └── analyzer/
│   │       ├── script.js
│   │       └── style.css
│   ├── templates/
│   │   └── analyzer/
│   │       ├── index.html
│   │       ├── scam_detector.html
│   │       ├── sentiment_analyzer.html
│   │       └── emotion_detector.html
│   ├── __init__.py
│   ├── admin.py
│   ├── apps.py
│   ├── models.py
│   ├── nlp_processor.py
│   ├── scam_detector.py
│   ├── sentiment_analyzer.py
│   ├── emotion_detector.py
│   ├── test_scam_detector.py
│   ├── test_sentiment_analyzer.py
│   ├── test_emotion_detector.py
│   ├── tests.py
│   ├── urls.py
│   └── views.py
├── datasets/
│   ├── raw/                                    # Downloaded raw datasets (gitignored)
│   ├── combined_messages.csv                   # Generated training dataset (gitignored)
│   └── dataset_summary.json
├── textsage_project/
│   ├── __init__.py
│   ├── asgi.py
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── training/
│   ├── download_emotion_model.py
│   ├── prepare_dataset.py
│   └── train_scam_model.py
├── .gitignore
├── manage.py
├── README.md
└── requirements.txt
```

**Note:** The virtual environment, SQLite database, downloaded raw datasets, generated CSV, Hugging Face cache, and large ONNX model are excluded from Git where applicable. The ONNX model can be downloaded using `training/download_emotion_model.py`.
---

## Installation and Setup Instructions (Windows PowerShell)

Follow these steps from the `TextSage` project root directory:

1. **Verify Python and pip**
   ```powershell
   python --version
   pip --version
   ```

2. **Create the virtual environment** (if `venv` does not already exist)
   ```powershell
   python -m venv venv
   ```

3. **Activate the virtual environment in PowerShell**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   > **Note:** If PowerShell blocks `Activate.ps1` because script execution is disabled (`PSSecurityException`), either allow scripts for the current terminal session:
   > ```powershell
   > Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   > .\venv\Scripts\Activate.ps1
   > ```
   > or run commands directly using `.\venv\Scripts\python.exe` and `.\venv\Scripts\pip.exe`.

4. **Install dependencies**
   ```powershell
   .\venv\Scripts\pip.exe install -r requirements.txt
   ```
### Download the Emotion Detection Model

The Emotion Detector uses a quantized RoBERTa ONNX model from Hugging Face. The model files are not included in the Git repository because the ONNX file is approximately 120 MB.

After installing dependencies, run the following command from the project root:

```powershell
.\venv\Scripts\python.exe training/download_emotion_model.py
```

This downloads the required model, tokenizer, and configuration files into:

`analyzer/ml_models/emotion_model/`

**Note:** An internet connection is required only for the initial download. Once downloaded, emotion detection runs locally using ONNX Runtime without downloading the model during user requests.
5. **Verify the Django project configuration**
   ```powershell
   .\venv\Scripts\python.exe manage.py check
   ```
   Expected output:
   ```text
   System check identified no issues (0 silenced).
   ```

---

## How to Run the Django Development Server

Start the development server using the virtual environment's Python interpreter:

```powershell
.\venv\Scripts\python.exe manage.py runserver
```

Once the server starts, open your browser and visit:

- **NLP Text Analyzer & Spell Checker:** `http://127.0.0.1:8000/`
- **Scam & Phishing Detector:** `http://127.0.0.1:8000/scam-detector/`
- **Sentiment Analyzer:** `http://127.0.0.1:8000/sentiment-analyzer/`
- **Emotion Detector:** `http://127.0.0.1:8000/emotion-detector/`

Keep the terminal running while using the application. Press `Ctrl + C` in the terminal to stop the development server.
---

## Testing Instructions

TextSage includes automated tests for all four modules:

- **NLP Text Analyzer:** Tests text statistics, tokenization, word frequency, spell checking, Levenshtein suggestions, text cleaning, and homepage views.
- **Scam & Phishing Detector:** Tests classification logic, suspicious-pattern detection, risk assessment, and detector views.
- **Sentiment Analyzer:** Tests VADER sentiment classification, sentiment cues, input validation, and analyzer views.
- **Emotion Detector:** Tests emotion mapping, multi-label scoring, primary and secondary emotion selection, resource validation, and detector views.

### Run All Tests

From the project root, execute:

```powershell
.\venv\Scripts\python.exe manage.py test -v 2
```

The current project test suite contains **44 automated tests**.

### Run Tests for Individual Modules

```powershell
.\venv\Scripts\python.exe manage.py test analyzer.tests
.\venv\Scripts\python.exe manage.py test analyzer.test_scam_detector
.\venv\Scripts\python.exe manage.py test analyzer.test_sentiment_analyzer
.\venv\Scripts\python.exe manage.py test analyzer.test_emotion_detector
```

### Optional: Retrain the Scam Detection Model

The pre-trained scam classifier is included in the repository. Retraining is optional.

```powershell
.\venv\Scripts\python.exe training/prepare_dataset.py
.\venv\Scripts\python.exe training/train_scam_model.py
```

### Emotion Detector Model Requirement

Before using the Emotion Detector on a fresh installation, download its model files using the setup script described in the Installation and Setup Instructions section.

The automated emotion tests use mocked model outputs; actual model inference should also be checked manually through the Emotion Detector interface.

---

## Example Input and Output

### Example 1 — Full Analysis (`analyze_text`)

**Input:**

```text
I am studing natural languge processing. NLP is intersting and NLP is useful!
```

**Output Returned by `analyze_text()` and Displayed on the Dashboard:**

- **Text Statistics:**
  - Total Words: `13`
  - Total Sentences: `2`
  - Characters (with spaces): `77`
  - Characters (without spaces): `65`

- **Tokens:**
  ```text
  ['I', 'am', 'studing', 'natural', 'languge', 'processing', 'NLP', 'is', 'intersting', 'and', 'NLP', 'is', 'useful']
  ```

- **Word Frequency (descending):**
  | Word | Count |
  | :--- | :---: |
  | `is` | 2 |
  | `nlp` | 2 |
  | `am` | 1 |
  | `and` | 1 |
  | `i` | 1 |
  | `intersting` | 1 |
  | `languge` | 1 |
  | `natural` | 1 |
  | `processing` | 1 |
  | `studing` | 1 |
  | `useful` | 1 |

- **Spell Checker & Ranked Suggestions (`NLP` ignored as uppercase abbreviation):**
  - `studing` → `studying` (`d=1`), `studding` (`d=1`)
  - `languge` → `language` (`d=1`), `langue` (`d=1`)
  - `intersting` → `interesting` (`d=1`)

- **Cleaned Text:**
  ```text
  I am studing natural languge processing. NLP is intersting and NLP is useful!
  ```

### Example 2 — Regex-Based Text Cleaning (`clean_text`)

**Input:**

```text
Hello @world!!   

This   is #NLP; isn't it *great*?	
```

**Cleaned Output:**

```text
Hello world!! This is NLP; isn't it great?
```

The original input remains preserved in the input textarea while the normalized version is shown in the **Cleaned Text** card.

---

## Conclusion

**TextSage** demonstrates the practical application of Natural Language Processing and Machine Learning through four integrated tools built with Python and Django.

The project combines foundational NLP techniques such as regex-based tokenization, text cleaning, dictionary-based spell checking, and Levenshtein Minimum Edit Distance with more advanced applications including TF-IDF-based scam detection, VADER sentiment analysis, and transformer-based emotion detection.

Its modular architecture separates processing logic from the Django web interface, while locally stored models and resources enable offline inference without depending on external APIs during normal application usage.

Overall, TextSage provides a practical demonstration of how traditional NLP techniques, machine learning classifiers, and transformer models can be integrated into a single web-based text intelligence platform.
