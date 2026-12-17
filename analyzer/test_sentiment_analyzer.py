from unittest.mock import patch

from django.test import SimpleTestCase
from django.urls import reverse

from analyzer import sentiment_analyzer as sa
from analyzer.sentiment_analyzer import SentimentResourceError, analyze_sentiment


class SentimentAnalyzerEngineTests(SimpleTestCase):
    def test_positive_social_and_review_text(self):
        text = "Amazing service and VERY helpful support!! :)"
        result = analyze_sentiment(text, category="social")

        self.assertEqual(result["sentiment_label"], "Positive")
        self.assertGreaterEqual(result["compound_score"], 0.05)
        self.assertLessEqual(result["compound_score"], 1.0)
        self.assertGreater(result["positive_percent"], result["negative_percent"])
        self.assertTrue(result["positive_cues"])
        self.assertTrue(result["heuristics"]["has_all_caps_emphasis"])
        self.assertEqual(result["heuristics"]["exclamation_count"], 2)
        self.assertTrue(result["scoring_explanations"])

    def test_negative_feedback_classification_and_cues(self):
        text = "Terrible experience. Support was rude and the software is awful."
        result = analyze_sentiment(text, category="feedback")

        self.assertEqual(result["sentiment_label"], "Negative")
        self.assertLessEqual(result["compound_score"], -0.05)
        self.assertGreaterEqual(result["compound_score"], -1.0)
        self.assertTrue(result["negative_cues"])

    def test_neutral_factual_comment(self):
        text = "The package arrived on Tuesday at 2 PM in a cardboard box."
        result = analyze_sentiment(text, category="comment")

        self.assertEqual(result["sentiment_label"], "Neutral")
        self.assertGreater(result["compound_score"], -0.05)
        self.assertLess(result["compound_score"], 0.05)
        self.assertGreaterEqual(result["neutral_percent"], 90.0)

    def test_negation_context_prevents_misleading_positive_cue(self):
        text = "This product is not good at all!"
        result = analyze_sentiment(text, category="review")

        self.assertEqual(result["sentiment_label"], "Negative")
        self.assertEqual(result["positive_cues"], [])
        self.assertEqual(len(result["negative_cues"]), 1)
        self.assertEqual(result["negative_cues"][0]["phrase"], "not good")
        self.assertTrue(result["negative_cues"][0]["is_negated"])
        self.assertIn("not", result["heuristics"]["negations"])

    def test_contrastive_but_and_score_sum_bounds(self):
        text = "The UI is nice, but the app crashes constantly :("
        result = analyze_sentiment(text, category="review")

        self.assertEqual(result["sentiment_label"], "Negative")
        self.assertTrue(result["heuristics"]["has_contrastive_but"])
        total_raw = (
            result["positive_score"] + result["negative_score"] + result["neutral_score"]
        )
        self.assertAlmostEqual(total_raw, 1.0, delta=0.01)

    def test_empty_and_none_inputs_handled_gracefully(self):
        for empty_value in ("", "   \n\t ", None):
            result = analyze_sentiment(empty_value)
            self.assertEqual(result["sentiment_label"], "")
            self.assertEqual(result["compound_score"], 0.0)
            self.assertEqual(result["positive_cues"], [])
            self.assertEqual(result["negative_cues"], [])
            self.assertEqual(result["scoring_explanations"], [])

    def test_missing_vader_lexicon_raises_resource_error_without_downloading(self):
        sa.load_vader_analyzer.cache_clear()
        try:
            with patch("analyzer.sentiment_analyzer.nltk.data.find", side_effect=LookupError("missing")), \
                 patch("analyzer.sentiment_analyzer.nltk.download") as mock_download:
                with self.assertRaises(SentimentResourceError):
                    analyze_sentiment("Great product!")
                mock_download.assert_not_called()
        finally:
            sa.load_vader_analyzer.cache_clear()


class SentimentAnalyzerViewTests(SimpleTestCase):
    def test_sentiment_analyzer_get_renders_initial_state_and_csrf(self):
        response = self.client.get(reverse("analyzer:sentiment_analyzer"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Sentiment Analyzer")
        self.assertContains(response, "csrfmiddlewaretoken")
        self.assertContains(response, "Ready to analyze sentiment")
        self.assertIsNone(response.context["result"])

    def test_sentiment_analyzer_post_empty_input_handled_gracefully(self):
        response = self.client.post(
            reverse("analyzer:sentiment_analyzer"),
            {"text": "   \n ", "category": "review"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.context["is_empty_submission"])
        self.assertIsNone(response.context["result"])
        self.assertContains(response, "No text provided")

    def test_sentiment_analyzer_post_review_renders_scores_visuals_and_cues(self):
        review = "The delivery was fast and the support team was very helpful!"
        response = self.client.post(
            reverse("analyzer:sentiment_analyzer"),
            {"text": review, "category": "review"},
        )
        self.assertEqual(response.status_code, 200)
        result = response.context["result"]
        self.assertIsNotNone(result)
        self.assertEqual(result["sentiment_label"], "Positive")
        self.assertEqual(response.context["selected_category"], "review")
        self.assertContains(response, review)
        self.assertContains(response, "Visual Sentiment Breakdown")
        self.assertContains(response, "VADER Scoring Explanation")
        self.assertContains(response, "Detected Sentiment Words &amp; Phrases")
        self.assertContains(response, "very helpful")

    def test_sentiment_analyzer_post_missing_lexicon_handled_gracefully(self):
        with patch(
            "analyzer.views.analyze_sentiment",
            side_effect=SentimentResourceError("Offline VADER lexicon missing."),
        ):
            response = self.client.post(
                reverse("analyzer:sentiment_analyzer"),
                {"text": "Great app!", "category": "social"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Sentiment Lexicon Unavailable")
        self.assertContains(response, "Offline VADER lexicon missing.")

    def test_existing_routes_link_to_sentiment_analyzer(self):
        for route_name in ("analyzer:index", "analyzer:scam_detector"):
            response = self.client.get(reverse(route_name))
            self.assertEqual(response.status_code, 200)
            self.assertContains(response, reverse("analyzer:sentiment_analyzer"))
