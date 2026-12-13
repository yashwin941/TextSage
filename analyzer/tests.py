from django.test import SimpleTestCase
from django.urls import reverse

from analyzer.nlp_processor import (
    analyze_text,
    clean_text,
    compute_text_statistics,
    compute_word_frequency,
    detect_misspelled_words,
    get_spelling_suggestions,
    levenshtein_distance,
    tokenize_words,
)


class NLPProcessorTests(SimpleTestCase):
    SAMPLE_TEXT = (
        "I am studing natural languge processing. "
        "NLP is intersting and NLP is useful!"
    )

    def test_analyze_sample_text(self):
        result = analyze_text(self.SAMPLE_TEXT)

        self.assertEqual(result["original_text"], self.SAMPLE_TEXT)
        self.assertEqual(result["cleaned_text"], self.SAMPLE_TEXT)

        # 1. Text statistics
        stats = result["statistics"]
        self.assertEqual(stats["total_words"], 13)
        self.assertEqual(stats["total_sentences"], 2)
        self.assertEqual(stats["total_characters_with_spaces"], len(self.SAMPLE_TEXT))
        self.assertEqual(
            stats["total_characters_without_spaces"],
            len(self.SAMPLE_TEXT.replace(" ", "")),
        )

        # 2. Tokenization preserves original casing
        expected_tokens = [
            "I",
            "am",
            "studing",
            "natural",
            "languge",
            "processing",
            "NLP",
            "is",
            "intersting",
            "and",
            "NLP",
            "is",
            "useful",
        ]
        self.assertEqual(result["tokens"], expected_tokens)

        # 3. Word frequency is case-insensitive and sorted descending
        freq = result["word_frequency"]
        freq_values = list(freq.values())
        self.assertEqual(freq_values, sorted(freq_values, reverse=True))
        self.assertEqual(freq["nlp"], 2)
        self.assertEqual(freq["is"], 2)
        self.assertEqual(freq["i"], 1)
        self.assertEqual(freq["useful"], 1)

        # 4. Spell checking detects expected mistakes without duplicates
        #    and ignores all-uppercase abbreviations like NLP
        misspelled = result["misspelled_words"]
        self.assertNotIn("NLP", misspelled)
        self.assertIn("studing", misspelled)
        self.assertIn("languge", misspelled)
        self.assertIn("intersting", misspelled)
        self.assertEqual(misspelled, ["studing", "languge", "intersting"])

        # 5. Spelling suggestions (max 3 per word, ranked by edit distance)
        suggestions = result["spelling_suggestions"]
        for word in ("studing", "languge", "intersting"):
            self.assertIn(word, suggestions)
            self.assertLessEqual(len(suggestions[word]), 3)
            self.assertGreater(len(suggestions[word]), 0)
            distances = [item["edit_distance"] for item in suggestions[word]]
            self.assertEqual(distances, sorted(distances))

        self.assertEqual(suggestions["studing"][0]["word"], "studying")
        self.assertEqual(suggestions["studing"][0]["edit_distance"], 1)
        self.assertEqual(suggestions["languge"][0]["word"], "language")
        self.assertEqual(suggestions["languge"][0]["edit_distance"], 1)
        self.assertEqual(suggestions["intersting"][0]["word"], "interesting")
        self.assertEqual(suggestions["intersting"][0]["edit_distance"], 1)

    def test_levenshtein_distance_operations(self):
        self.assertEqual(levenshtein_distance("", ""), 0)
        self.assertEqual(levenshtein_distance("word", "word"), 0)
        self.assertEqual(levenshtein_distance("studing", "studying"), 1)   # insertion
        self.assertEqual(levenshtein_distance("studying", "studing"), 1)   # deletion
        self.assertEqual(levenshtein_distance("cat", "cut"), 1)            # substitution
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)     # mixed

    def test_duplicate_misspelled_words_case_insensitive_dedup(self):
        tokens = tokenize_words("Studing is fun, and studing helps.")
        misspelled = detect_misspelled_words(tokens)
        self.assertEqual(misspelled, ["Studing"])

    def test_uppercase_abbreviations_ignored(self):
        tokens = tokenize_words("NLP, HTML, AI, and API are used while studing.")
        misspelled = detect_misspelled_words(tokens)
        self.assertEqual(misspelled, ["studing"])

    def test_text_cleaning_preserves_original_and_punctuation(self):
        raw = "Hello @world!!   \n\nThis   is #NLP; isn't it *great*?\t"
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "Hello world!! This is NLP; isn't it great?")
        self.assertEqual(raw, "Hello @world!!   \n\nThis   is #NLP; isn't it *great*?\t")

    def test_empty_and_none_input(self):
        for empty_value in ("", "   \n\t ", None):
            result = analyze_text(empty_value)
            self.assertEqual(result["cleaned_text"], "")
            self.assertEqual(result["tokens"], [])
            self.assertEqual(result["word_frequency"], {})
            self.assertEqual(result["misspelled_words"], [])
            self.assertEqual(result["spelling_suggestions"], {})
            self.assertEqual(result["statistics"]["total_words"], 0)
            self.assertEqual(result["statistics"]["total_sentences"], 0)
            self.assertEqual(result["statistics"]["total_characters_without_spaces"], 0)

    def test_individual_helper_functions(self):
        tokens = tokenize_words("One two, two!")
        self.assertEqual(tokens, ["One", "two", "two"])
        self.assertEqual(compute_word_frequency(tokens), {"two": 2, "one": 1})
        self.assertEqual(
            compute_text_statistics("One two, two!", tokens=tokens),
            {
                "total_words": 3,
                "total_sentences": 1,
                "total_characters_with_spaces": 13,
                "total_characters_without_spaces": 11,
            },
        )
        self.assertEqual(get_spelling_suggestions([]), {})


class AnalyzerViewTests(SimpleTestCase):
    def test_homepage_get_renders_initial_state_and_csrf(self):
        response = self.client.get(reverse("analyzer:index"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "TextSage")
        self.assertContains(response, "NLP Text Analyzer &amp; Spell Checker")
        self.assertContains(response, "csrfmiddlewaretoken")
        self.assertContains(response, "Ready to analyze your text")
        self.assertIsNone(response.context["analysis"])

    def test_homepage_post_empty_input_handled_gracefully(self):
        response = self.client.post(reverse("analyzer:index"), {"text": "   \n  "})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.context["is_empty_submission"])
        self.assertIsNone(response.context["analysis"])
        self.assertContains(response, "No text provided")

    def test_homepage_post_connects_all_six_nlp_features(self):
        raw_text = (
            "I am studing @natural languge processing.  \n"
            "NLP is intersting and NLP is useful!"
        )
        response = self.client.post(reverse("analyzer:index"), {"text": raw_text})
        self.assertEqual(response.status_code, 200)

        analysis = response.context["analysis"]
        self.assertIsNotNone(analysis)
        # Original text preserved in textarea
        self.assertContains(response, raw_text)
        # Statistics values rendered
        self.assertContains(response, str(analysis["statistics"]["total_words"]))
        self.assertContains(response, str(analysis["statistics"]["total_sentences"]))
        self.assertContains(response, str(analysis["statistics"]["total_characters_with_spaces"]))
        self.assertContains(response, str(analysis["statistics"]["total_characters_without_spaces"]))
        # Tokens and word frequency rendered
        self.assertContains(response, "processing")
        self.assertContains(response, "nlp")
        # Misspelled words and ranked suggestions rendered (NLP ignored)
        self.assertNotIn("NLP", analysis["misspelled_words"])
        self.assertContains(response, "studing")
        self.assertContains(response, "studying")
        self.assertContains(response, "languge")
        self.assertContains(response, "language")
        self.assertContains(response, "intersting")
        self.assertContains(response, "interesting")
        # Cleaned text rendered separately
        self.assertContains(response, analysis["cleaned_text"])

    def test_homepage_post_no_spelling_mistakes_message(self):
        response = self.client.post(
            reverse("analyzer:index"),
            {"text": "This sentence uses NLP and API correctly."},
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No spelling mistakes found.")
