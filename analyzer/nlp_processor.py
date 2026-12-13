"""NLP processing engine for TextSage.

Provides text cleaning, tokenization, text statistics, word frequency analysis,
spell checking, manual Levenshtein minimum edit distance, and spelling
correction suggestions.
"""

from collections import Counter
import re

from spellchecker import SpellChecker

# Reuse a single SpellChecker instance so the English dictionary loads once.
_SPELL_CHECKER = SpellChecker()

# Matches English words (including internal apostrophes like "don't") and numbers.
_WORD_TOKEN_PATTERN = re.compile(r"\b[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?\b")

# Matches unwanted special characters while keeping letters, digits, whitespace,
# and standard punctuation marks.
_UNWANTED_CHARS_PATTERN = re.compile(r"[^A-Za-z0-9\s.,!?;:'\"()-]")


def clean_text(text: str) -> str:
    """Return a cleaned copy of the input text without altering the original.

    Removes unwanted special characters while preserving meaningful punctuation,
    and normalizes consecutive spaces and line breaks into single spaces.
    """
    if not text:
        return ""

    # Strip out symbols (e.g., @, #, $, %, *) while keeping standard punctuation.
    without_specials = _UNWANTED_CHARS_PATTERN.sub("", text)

    # Collapse multiple spaces, tabs, and line breaks into a single space.
    normalized = re.sub(r"\s+", " ", without_specials).strip()
    return normalized


def tokenize_words(text: str) -> list[str]:
    """Extract individual word tokens using regex, preserving original casing."""
    if not text:
        return []

    return _WORD_TOKEN_PATTERN.findall(text)


def compute_text_statistics(text: str, tokens: list[str] | None = None) -> dict[str, int]:
    """Calculate word, sentence, and character counts for the given text."""
    if not text:
        return {
            "total_words": 0,
            "total_sentences": 0,
            "total_characters_with_spaces": 0,
            "total_characters_without_spaces": 0,
        }

    word_tokens = tokens if tokens is not None else tokenize_words(text)

    # Split on sentence-ending punctuation (., !, ?) and ignore empty segments.
    sentences = [segment.strip() for segment in re.split(r"[.!?]+", text) if segment.strip()]

    # Remove all whitespace characters to count non-space characters.
    chars_without_spaces = len(re.sub(r"\s+", "", text))

    return {
        "total_words": len(word_tokens),
        "total_sentences": len(sentences),
        "total_characters_with_spaces": len(text),
        "total_characters_without_spaces": chars_without_spaces,
    }


def compute_word_frequency(tokens: list[str]) -> dict[str, int]:
    """Count unique words case-insensitively, sorted by descending frequency."""
    if not tokens:
        return {}

    # Convert tokens to lowercase so "NLP" and "nlp" count as the same word.
    lowered_tokens = [token.lower() for token in tokens]
    counts = Counter(lowered_tokens)

    # Sort by highest count first, then alphabetically for deterministic ties.
    sorted_counts = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return dict(sorted_counts)


def detect_misspelled_words(
    tokens: list[str],
    spell_checker: SpellChecker = _SPELL_CHECKER,
) -> list[str]:
    """Detect unique misspelled English words, preserving original spelling."""
    if not tokens:
        return []

    # Track the first original form seen for each unique lowercase alphabetic word.
    first_seen_words: dict[str, str] = {}
    for token in tokens:
        # Skip numeric tokens and all-uppercase abbreviations (e.g., NLP, HTML, AI, API).
        if not token.isalpha() or token.isupper():
            continue
        lower_word = token.lower()
        if lower_word not in first_seen_words:
            first_seen_words[lower_word] = token

    if not first_seen_words:
        return []

    unknown_words = spell_checker.unknown(first_seen_words.keys())

    # Return original spellings in the order they first appeared in the text.
    return [
        original
        for lower_word, original in first_seen_words.items()
        if lower_word in unknown_words
    ]


def levenshtein_distance(source: str, target: str) -> int:
    """Compute the Levenshtein minimum edit distance between two strings.

    Uses dynamic programming with unit cost (1) for each insertion, deletion,
    or substitution operation.
    """
    rows = len(source) + 1
    cols = len(target) + 1

    # Initialize the DP table where dp[i][j] is the edit distance between
    # source[:i] and target[:j].
    dp = [[0] * cols for _ in range(rows)]

    # Transforming a prefix to an empty string requires i deletions.
    for i in range(rows):
        dp[i][0] = i

    # Transforming an empty string to a prefix requires j insertions.
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            # Substitution cost is 0 when characters match, otherwise 1.
            substitution_cost = 0 if source[i - 1] == target[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,                  # Deletion
                dp[i][j - 1] + 1,                  # Insertion
                dp[i - 1][j - 1] + substitution_cost,  # Substitution / match
            )

    return dp[-1][-1]


def get_spelling_suggestions(
    misspelled_words: list[str],
    max_suggestions: int = 3,
    spell_checker: SpellChecker = _SPELL_CHECKER,
) -> dict[str, list[dict[str, int | str]]]:
    """Generate up to `max_suggestions` ranked corrections per misspelled word.

    Candidates are retrieved from pyspellchecker and ranked primarily by our
    manual Levenshtein minimum edit distance (ascending), using English word
    usage frequency as a tie-breaker.
    """
    if not misspelled_words:
        return {}

    suggestions_by_word: dict[str, list[dict[str, int | str]]] = {}

    for word in misspelled_words:
        lower_word = word.lower()
        candidates = spell_checker.candidates(lower_word) or set()
        candidates.discard(lower_word)

        ranked_candidates: list[tuple[int, float, str]] = []
        for candidate in candidates:
            distance = levenshtein_distance(lower_word, candidate.lower())
            usage_freq = spell_checker.word_usage_frequency(candidate)
            ranked_candidates.append((distance, -usage_freq, candidate))

        # Sort by smallest edit distance, then highest word frequency, then A-Z.
        ranked_candidates.sort()

        suggestions_by_word[word] = [
            {"word": candidate, "edit_distance": distance}
            for distance, _, candidate in ranked_candidates[:max_suggestions]
        ]

    return suggestions_by_word


def analyze_text(text: str | None) -> dict[str, object]:
    """Run the complete TextSage NLP pipeline and return structured results."""
    safe_text = text if isinstance(text, str) else ""

    cleaned = clean_text(safe_text)
    tokens = tokenize_words(safe_text)
    statistics = compute_text_statistics(safe_text, tokens=tokens)
    word_frequency = compute_word_frequency(tokens)
    misspelled_words = detect_misspelled_words(tokens)
    spelling_suggestions = get_spelling_suggestions(misspelled_words)

    return {
        "original_text": safe_text,
        "cleaned_text": cleaned,
        "statistics": statistics,
        "tokens": tokens,
        "word_frequency": word_frequency,
        "misspelled_words": misspelled_words,
        "spelling_suggestions": spelling_suggestions,
    }
