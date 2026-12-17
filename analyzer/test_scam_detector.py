from django.test import SimpleTestCase
from django.urls import reverse

from analyzer.scam_detector import (
    ESTIMATE_DISCLAIMER,
    analyze_message_safety,
    detect_suspicious_patterns,
)


class ScamDetectorEngineTests(SimpleTestCase):
    def test_phishing_sms_flagged_with_explanations_and_recommendations(self):
        message = (
            "URGENT: Your bank account has been suspended! "
            "Verify your KYC and share OTP immediately at http://bit.ly/verify-now!!"
        )
        result = analyze_message_safety(message, channel="sms")

        self.assertEqual(result["classification"], "Suspicious")
        self.assertIn(result["risk_level"], {"Moderate Risk", "High Risk"})
        self.assertGreaterEqual(result["suspicious_probability"], 50.0)
        self.assertLessEqual(result["suspicious_probability"], 100.0)
        self.assertAlmostEqual(
            result["suspicious_probability"] + result["legitimate_probability"],
            100.0,
            places=1,
        )
        self.assertTrue(result["suspicious_terms"])
        self.assertTrue(result["detected_patterns"])
        self.assertTrue(result["explanations"])
        self.assertTrue(result["recommendations"])
        self.assertEqual(result["disclaimer"], ESTIMATE_DISCLAIMER)

    def test_whatsapp_prize_scam_flagged(self):
        message = (
            "Congratulations! You have won $5000 cash reward in our WhatsApp lottery. "
            "Click here http://192.168.1.50/claim to send your bank account details now!!"
        )
        result = analyze_message_safety(message, channel="whatsapp")

        self.assertEqual(result["classification"], "Suspicious")
        self.assertGreaterEqual(result["suspicious_probability"], 50.0)
        categories = {item["category"] for item in result["detected_patterns"]}
        self.assertIn("Direct IP Address URL", categories)
        self.assertIn("Financial, Prize, or Reward Lure", categories)

    def test_legitimate_message_estimated_low_risk_and_never_guaranteed_safe(self):
        message = "Hey, are we still meeting at the library at 3 PM for the NLP project review?"
        result = analyze_message_safety(message, channel="whatsapp")

        self.assertEqual(result["classification"], "Legitimate (Estimated)")
        self.assertEqual(result["risk_level"], "Low Risk")
        self.assertLess(result["suspicious_probability"], 50.0)
        self.assertIn("estimate", result["disclaimer"].lower())
        self.assertIn("not a guarantee", result["disclaimer"].lower())
        self.assertNotIn("guaranteed safe", result["classification"].lower())
        self.assertTrue(result["recommendations"])

    def test_empty_and_none_inputs_handled_gracefully(self):
        for empty_value in ("", "   \n\t ", None):
            result = analyze_message_safety(empty_value)
            self.assertEqual(result["classification"], "")
            self.assertEqual(result["suspicious_probability"], 0.0)
            self.assertEqual(result["explanations"], [])
            self.assertEqual(result["recommendations"], [])
            self.assertEqual(result["detected_patterns"], [])

    def test_detect_suspicious_patterns_categories(self):
        text = (
            "Act now! Your account suspended. Share password and OTP via "
            "https://tinyurl.com/abc123 to claim your free gift!!"
        )
        patterns = detect_suspicious_patterns(text)
        categories = {p["category"] for p in patterns}

        self.assertIn("Embedded Links / URLs", categories)
        self.assertIn("Shortened URLs", categories)
        self.assertIn("Urgency & Account Threat Language", categories)
        self.assertIn("Credential, OTP, or Verification Request", categories)
        self.assertIn("Financial, Prize, or Reward Lure", categories)
        self.assertIn("Excessive Punctuation", categories)


class ScamDetectorViewTests(SimpleTestCase):
    def test_scam_detector_get_renders_initial_state_and_csrf(self):
        response = self.client.get(reverse("analyzer:scam_detector"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Scam &amp; Phishing Detector")
        self.assertContains(response, "csrfmiddlewaretoken")
        self.assertContains(response, "Ready to evaluate message safety")
        self.assertContains(response, "never a guarantee of safety")
        self.assertIsNone(response.context["result"])

    def test_scam_detector_post_empty_input_handled_gracefully(self):
        response = self.client.post(
            reverse("analyzer:scam_detector"),
            {"text": "   \n ", "channel": "sms"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.context["is_empty_submission"])
        self.assertIsNone(response.context["result"])
        self.assertContains(response, "No message provided")

    def test_scam_detector_post_suspicious_email_renders_full_assessment(self):
        email_text = (
            "Dear Customer, your account has been locked due to unusual sign in activity. "
            "Please verify your identity immediately at http://bit.ly/acct-verify."
        )
        response = self.client.post(
            reverse("analyzer:scam_detector"),
            {"text": email_text, "channel": "email"},
        )
        self.assertEqual(response.status_code, 200)
        result = response.context["result"]
        self.assertIsNotNone(result)
        self.assertEqual(result["classification"], "Suspicious")
        self.assertEqual(response.context["selected_channel"], "email")
        self.assertContains(response, email_text)
        self.assertContains(response, "Estimated Risk Assessment")
        self.assertContains(response, "Why This Result Was Generated")
        self.assertContains(response, "Safety Recommendations")
        self.assertContains(response, "Suspicious Patterns Detected")
        self.assertContains(response, "not a guarantee of safety")

    def test_homepage_links_to_scam_detector_without_breaking_nlp_analyzer(self):
        response = self.client.get(reverse("analyzer:index"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse("analyzer:scam_detector"))
