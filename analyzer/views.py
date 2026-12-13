from django.shortcuts import render

from analyzer.nlp_processor import analyze_text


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
