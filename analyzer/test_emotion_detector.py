from unittest.mock import patch

import numpy as np
from django.test import SimpleTestCase
from django.urls import reverse

from analyzer.emotion_detector import (
    EMOTION_GROUP_MAPPING,
    RAW_LABEL_TO_CATEGORY,
    EmotionResourceError,
    detect_emotions,
)


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids
        self.attention_mask = [1] * len(ids)


class FakeTokenizer:
    def encode(self, text):
        return FakeEncoding([101, 200, 300, 102])


class FakeSession:
    def __init__(self, logits):
        self.logits = logits

    def run(self, output_names, inputs):
        return [self.logits]


class EmotionMappingTests(SimpleTestCase):

    def test_all_28_labels_are_mapped(self):
        all_labels = [
            label
            for labels in EMOTION_GROUP_MAPPING.values()
            for label in labels
        ]

        self.assertEqual(len(all_labels), 28)
        self.assertEqual(len(set(all_labels)), 28)
        self.assertEqual(set(all_labels), set(RAW_LABEL_TO_CATEGORY))

    def test_exactly_seven_emotion_categories_exist(self):
        expected = {
            "Joy",
            "Love",
            "Sadness",
            "Anger",
            "Fear",
            "Surprise",
            "Neutral",
        }

        self.assertEqual(set(EMOTION_GROUP_MAPPING.keys()), expected)


class EmotionDetectionTests(SimpleTestCase):

    def setUp(self):
        self.id2label = {
    0: "admiration",
    1: "amusement",
    2: "anger",
    3: "annoyance",
    4: "approval",
    5: "caring",
    6: "confusion",
    7: "curiosity",
    8: "desire",
    9: "disappointment",
    10: "disapproval",
    11: "disgust",
    12: "embarrassment",
    13: "excitement",
    14: "fear",
    15: "gratitude",
    16: "grief",
    17: "joy",
    18: "love",
    19: "nervousness",
    20: "optimism",
    21: "pride",
    22: "realization",
    23: "relief",
    24: "remorse",
    25: "sadness",
    26: "surprise",
    27: "neutral",
}

        self.logits = np.full((1, 28), -5.0, dtype=np.float32)

    @patch("analyzer.emotion_detector.load_emotion_runtime")
    def test_empty_input_does_not_load_model(self, mock_load):
        for value in ("", "   ", None):
            result = detect_emotions(value)

            self.assertIsNone(result["primary_emotion"])
            self.assertEqual(result["ranked_emotions"], [])
            self.assertEqual(result["secondary_emotions"], [])

        mock_load.assert_not_called()

    @patch("analyzer.emotion_detector.Tokenizer.from_file")
    @patch("analyzer.emotion_detector.load_emotion_runtime")
    def test_primary_emotion_detection(
        self,
        mock_load,
        mock_tokenizer,
    ):
        self.logits[0, 17] = 3.0  # joy

        mock_session = FakeSession(self.logits)
        mock_load.return_value = (
            mock_session,
            FakeTokenizer(),
            self.id2label,
        )
        mock_tokenizer.return_value = FakeTokenizer()

        result = detect_emotions(
            "I am extremely happy today!"
        )

        self.assertEqual(
            result["primary_emotion"]["emotion"],
            "Joy",
        )
        self.assertEqual(
            result["primary_emotion"]["driven_by"],
            "joy",
        )
        self.assertGreater(
            result["primary_emotion"]["confidence"],
            90,
        )

    @patch("analyzer.emotion_detector.Tokenizer.from_file")
    @patch("analyzer.emotion_detector.load_emotion_runtime")
    def test_secondary_emotion_detection(
        self,
        mock_load,
        mock_tokenizer,
    ):
        self.logits[0, 17] = 3.0   # joy
        self.logits[0, 19] = 1.5   # nervousness

        mock_session = FakeSession(self.logits)
        mock_load.return_value = (
            mock_session,
            FakeTokenizer(),
            self.id2label,
        )
        mock_tokenizer.return_value = FakeTokenizer()

        result = detect_emotions(
            "I am happy but also nervous."
        )

        detected_secondary = [
            item["emotion"]
            for item in result["secondary_emotions"]
        ]

        self.assertIn("Fear", detected_secondary)

    @patch("analyzer.emotion_detector.Tokenizer.from_file")
    @patch("analyzer.emotion_detector.load_emotion_runtime")
    def test_secondary_threshold_is_respected(
        self,
        mock_load,
        mock_tokenizer,
    ):
        self.logits[0, 17] = 3.0   # joy
        self.logits[0, 19] = -2.0  # nervousness below threshold

        mock_session = FakeSession(self.logits)
        mock_load.return_value = (
            mock_session,
            FakeTokenizer(),
            self.id2label,
        )
        mock_tokenizer.return_value = FakeTokenizer()

        result = detect_emotions("I am happy.")

        detected_secondary = [
            item["emotion"]
            for item in result["secondary_emotions"]
        ]

        self.assertNotIn("Fear", detected_secondary)

    @patch("analyzer.emotion_detector.Tokenizer.from_file")
    @patch("analyzer.emotion_detector.load_emotion_runtime")
    def test_seven_categories_are_ranked(
        self,
        mock_load,
        mock_tokenizer,
    ):
        mock_session = FakeSession(self.logits)
        mock_load.return_value = (
            mock_session,
            FakeTokenizer(),
            self.id2label,
        )
        mock_tokenizer.return_value = FakeTokenizer()

        result = detect_emotions("Testing emotion categories.")

        self.assertEqual(len(result["ranked_emotions"]), 7)

        scores = [
            item["confidence"]
            for item in result["ranked_emotions"]
        ]

        self.assertEqual(scores, sorted(scores, reverse=True))

    @patch("analyzer.emotion_detector.Tokenizer.from_file")
    @patch("analyzer.emotion_detector.load_emotion_runtime")
    def test_invalid_model_output_shape_raises_error(
        self,
        mock_load,
        mock_tokenizer,
    ):
        invalid_logits = np.zeros((1, 27), dtype=np.float32)

        mock_session = FakeSession(invalid_logits)
        mock_load.return_value = (
            mock_session,
            FakeTokenizer(),
            self.id2label,
        )
        mock_tokenizer.return_value = FakeTokenizer()

        with self.assertRaises(EmotionResourceError):
            detect_emotions("Test input.")


class EmotionDetectorViewTests(SimpleTestCase):

    def test_emotion_detector_get(self):
        response = self.client.get(
            reverse("analyzer:emotion_detector")
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Emotion")

    def test_empty_submission_is_handled(self):
        response = self.client.post(
            reverse("analyzer:emotion_detector"),
            {"text": "   "},
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            response.context["is_empty_submission"]
        )
        self.assertIsNone(response.context["result"])

    @patch("analyzer.views.detect_emotions")
    def test_valid_submission_calls_emotion_detector(
        self,
        mock_detect,
    ):
        mock_detect.return_value = None

        response = self.client.post(
            reverse("analyzer:emotion_detector"),
            {"text": "I am feeling happy today."},
        )

        self.assertEqual(response.status_code, 200)

        mock_detect.assert_called_once_with(
            "I am feeling happy today."
        )

    @patch("analyzer.views.detect_emotions")
    def test_model_resource_error_is_handled(
        self,
        mock_detect,
    ):
        mock_detect.side_effect = EmotionResourceError(
            "Model files unavailable."
        )

        response = self.client.post(
            reverse("analyzer:emotion_detector"),
            {"text": "Test input."},
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Model files unavailable.")