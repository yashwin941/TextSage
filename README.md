# TextSage — NLP Text Analyzer & Spell Checker

**TextSage** is a web-based Natural Language Processing (NLP) text analysis and spell-checking application built with Django and Python. Designed as a college NLP project, it provides an interactive, clean dashboard where users can paste or type English text and immediately inspect text statistics, word tokens, case-insensitive word frequencies, spelling mistakes, ranked correction suggestions, and regex-cleaned text.

---

## Project Overview

Written text often contains spelling errors, inconsistent whitespace, and unwanted symbols that must be inspected or normalized before further processing. **TextSage** brings core NLP preprocessing and spell-checking techniques together in a single self-contained Django web application without relying on external APIs or databases for NLP inference.

The application separates responsibilities cleanly:
- **`analyzer/nlp_processor.py`** contains the standalone NLP engine (`analyze_text(text)` and its modular helper functions).
- **`analyzer/views.py`** and **`analyzer/urls.py`** handle HTTP `GET`/`POST` requests, Django CSRF protection, and empty-input validation.
- **`analyzer/templates/analyzer/index.html`**, **`analyzer/static/analyzer/style.css`**, and **`analyzer/static/analyzer/script.js`** render the responsive dashboard, live character counter, and dashboard reset behavior.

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

---

## Technologies Used

- **Python** (`3.13.2`) — Core programming language and standard library modules (`re`, `collections.Counter`).
- **Django** (`6.1.4`) — Web framework, routing, views, CSRF protection, template rendering, and test runner.
- **HTML5** — Semantic structure for the dashboard template (`index.html`).
- **CSS3** — Responsive SaaS-style card layout, grid system, and typography (`style.css`).
- **JavaScript (Vanilla)** — Live character counter and dashboard **Clear** reset behavior (`script.js`).
- **pyspellchecker** (`0.9.1`) — English dictionary lookup, unknown word detection, correction candidates, and word usage frequencies.

---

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

## Project Folder Structure

```text
TextSage/
├── analyzer/
│   ├── migrations/
│   │   └── __init__.py
│   ├── static/
│   │   └── analyzer/
│   │       ├── script.js               # Live character count & Clear button reset
│   │       └── style.css               # Responsive dashboard styling
│   ├── templates/
│   │   └── analyzer/
│   │       └── index.html              # Main TextSage dashboard template
│   ├── __init__.py
│   ├── admin.py
│   ├── apps.py
│   ├── models.py
│   ├── nlp_processor.py                # Core NLP engine (6 functionalities + analyze_text)
│   ├── tests.py                        # Unit and view integration tests (11 tests)
│   ├── urls.py                         # App URL routing ('')
│   └── views.py                        # Homepage GET/POST view logic
├── textsage_project/
│   ├── __init__.py
│   ├── asgi.py
│   ├── settings.py                     # Django configuration (includes 'analyzer')
│   ├── urls.py                         # Project URL configuration
│   └── wsgi.py
├── venv/                               # Python virtual environment
├── db.sqlite3                          # Default SQLite database file
├── manage.py                           # Django management CLI
├── README.md                           # Project documentation
└── requirements.txt                    # Python package dependencies
```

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

*(If `venv` is already activated in your terminal, `python manage.py runserver` works as well.)*

Once the server starts, open your browser and visit:

```text
http://127.0.0.1:8000/
```

---

## Testing Instructions

The test suite in `analyzer/tests.py` contains **11 automated tests** (`NLPProcessorTests` and `AnalyzerViewTests`) covering text statistics, tokenization, case-insensitive word frequency, spell checking, uppercase abbreviation filtering, manual Levenshtein edit distance, text cleaning, empty input handling, CSRF rendering, and POST view integration.

Run all tests from the project root:

```powershell
.\venv\Scripts\python.exe manage.py test -v 2
```

Expected result:

```text
Ran 11 tests in 0.083s

OK
```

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

**TextSage** demonstrates how core Natural Language Processing techniques—regex tokenization, text cleaning, frequency distribution, dictionary-based spell checking, and manual Levenshtein minimum edit distance—can be cleanly integrated into a Django web application. Its modular separation between `nlp_processor.py` and the Django web layer makes the codebase easy to read, test, and extend in future iterations.
