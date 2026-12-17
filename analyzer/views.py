from django.shortcuts import render
from analyzer.emotion_detector import EmotionResourceError, detect_emotions
from analyzer.nlp_processor import analyze_text
from analyzer.scam_detector import analyze_message_safety, load_model_metadata
from analyzer.sentiment_analyzer import SentimentResourceError, analyze_sentiment


def index(request):
    """Render the TextSage homepage and handle text analysis submissions."""
    input_text = ""
    analysis = None
    has_submitted = False
    is_empty_submission = False

    if request.method == "POST":
        has_submitted = True
        input_text = request.POST.get("text", "")

        if not input_text.strip():
            is_empty_submission = True
        else:
            analysis = analyze_text(input_text)

    context = {
        "input_text": input_text,
        "analysis": analysis,
        "has_submitted": has_submitted,
        "is_empty_submission": is_empty_submission,
    }
    return render(request, "analyzer/index.html", context)


def scam_detector(request):
    """Render the Scam & Phishing Message Detector and analyze submitted messages."""
    valid_channels = {"general", "sms", "whatsapp", "email"}
    input_text = ""
    selected_channel = "general"
    result = None
    has_submitted = False
    is_empty_submission = False

    if request.method == "POST":
        has_submitted = True
        input_text = request.POST.get("text", "")
        requested_channel = request.POST.get("channel", "general").strip().lower()
        if requested_channel in valid_channels:
            selected_channel = requested_channel

        if not input_text.strip():
            is_empty_submission = True
        else:
            result = analyze_message_safety(input_text, channel=selected_channel)

    metadata = load_model_metadata()
    selected_model = metadata.get("selected_model", "")
    selected_metrics = metadata.get("model_comparison", {}).get(selected_model, {})
    model_labels = {
        "logistic_regression": "Logistic Regression",
        "multinomial_nb": "Multinomial Naive Bayes",
    }
    model_display_name = model_labels.get(
        selected_model, selected_model.replace("_", " ").title()
    )

    context = {
        "input_text": input_text,
        "selected_channel": selected_channel,
        "result": result,
        "has_submitted": has_submitted,
        "is_empty_submission": is_empty_submission,
        "selected_model": selected_model,
        "model_display_name": model_display_name,
        "selected_metrics": selected_metrics,
    }
    return render(request, "analyzer/scam_detector.html", context)


def sentiment_analyzer(request):
    """Render the VADER Sentiment Analyzer and process submitted text."""
    valid_categories = {"general", "review", "feedback", "comment", "social"}
    input_text = ""
    selected_category = "general"
    result = None
    has_submitted = False
    is_empty_submission = False
    resource_error = ""

    if request.method == "POST":
        has_submitted = True
        input_text = request.POST.get("text", "")
        requested_category = request.POST.get("category", "general").strip().lower()
        if requested_category in valid_categories:
            selected_category = requested_category

        if not input_text.strip():
            is_empty_submission = True
        else:
            try:
                result = analyze_sentiment(input_text, category=selected_category)
            except SentimentResourceError as exc:
                resource_error = str(exc)

    context = {
        "input_text": input_text,
        "selected_category": selected_category,
        "result": result,
        "has_submitted": has_submitted,
        "is_empty_submission": is_empty_submission,
        "resource_error": resource_error,
    }
    return render(request, "analyzer/sentiment_analyzer.html", context)

def emotion_detector(request):
    """Render the Emotion Detector and process submitted text."""
    input_text = ""
    result = None
    has_submitted = False
    is_empty_submission = False
    resource_error = ""

    if request.method == "POST":
        has_submitted = True
        input_text = request.POST.get("text", "")

        if not input_text.strip():
            is_empty_submission = True
        else:
            try:
                result = detect_emotions(input_text)
            except EmotionResourceError as exc:
                resource_error = str(exc)

    context = {
        "input_text": input_text,
        "result": result,
        "has_submitted": has_submitted,
        "is_empty_submission": is_empty_submission,
        "resource_error": resource_error,
    }

    return render(request, "analyzer/emotion_detector.html", context)
