document.addEventListener("DOMContentLoaded", () => {
    const textInput = document.getElementById("text-input");
    const charCount = document.getElementById("char-count");
    const clearBtn = document.getElementById("clear-btn");
    const mainContent = document.querySelector(".main-content");

    if (!textInput || !charCount || !clearBtn) {
        return;
    }

    const updateCharCount = () => {
        charCount.textContent = String(textInput.value.length);
    };

    textInput.addEventListener("input", updateCharCount);
    updateCharCount();

    clearBtn.addEventListener("click", () => {
        const hasSubmitted = mainContent && mainContent.dataset.hasSubmitted === "true";
        const resetUrl = mainContent && mainContent.dataset.resetUrl;

        textInput.value = "";
        updateCharCount();

        // Reload the clean GET state when analysis results or notices are shown
        // so the entire dashboard resets back to the initial prompt.
        if (hasSubmitted && resetUrl) {
            window.location.assign(resetUrl);
            return;
        }

        textInput.focus();
    });
});
