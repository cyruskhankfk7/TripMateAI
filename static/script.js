let currentThreadId = localStorage.getItem("travel_thread_id") || null;
let latestAnswerMarkdown = "";
let waitingForApproval = false;

const AGENT_LABELS = {
  flight_agent: "✈️ Flight Agent",
  hotel_agent: "🏨 Hotel Agent",
  weather_agent: "🌦️ Weather Agent",
  budget_agent: "💰 Budget Agent",
  itinerary_agent: "🗓️ Itinerary Agent"
};

function setPrompt(text) {
  document.getElementById("userInput").value = text;
}

function setLoading(isLoading, mode = "draft") {
  const sendBtn = document.getElementById("sendBtn");
  const approveBtn = document.getElementById("approveBtn");
  const reviseBtn = document.getElementById("reviseBtn");
  const btnText = document.getElementById("btnText");
  const btnLoader = document.getElementById("btnLoader");

  sendBtn.disabled = isLoading;
  approveBtn.disabled = isLoading;
  reviseBtn.disabled = isLoading;

  if (mode === "draft") {
    btnText.classList.toggle("hidden", isLoading);
    btnLoader.classList.toggle("hidden", !isLoading);
  }
}

function showError(message) {
  const errorBox = document.getElementById("errorBox");
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  errorBox.scrollIntoView({ behavior: "smooth", block: "center" });
}

function hideError() {
  const errorBox = document.getElementById("errorBox");
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}

function renderMarkdown(element, markdown) {
  const source = markdown || "";

  if (typeof marked !== "undefined" && typeof DOMPurify !== "undefined") {
    element.innerHTML = DOMPurify.sanitize(marked.parse(source));
  } else {
    // Safe fallback: never inject untrusted model output as HTML.
    element.textContent = source;
  }
}

function showWorkflow(data) {
  const section = document.getElementById("workflowSection");
  const reasoning = document.getElementById("supervisorReasoning");
  const chips = document.getElementById("agentChips");
  const guardrailBadge = document.getElementById("guardrailBadge");

  reasoning.textContent =
    data.supervisor_reasoning || "Supervisor routing completed.";

  chips.replaceChildren();

  (data.selected_agents || []).forEach((agent) => {
    const chip = document.createElement("span");
    chip.className = "agent-chip";
    chip.textContent = AGENT_LABELS[agent] || agent;
    chips.appendChild(chip);
  });

  if (data.guardrail_allowed === false) {
    guardrailBadge.textContent = "Guardrail blocked";
    guardrailBadge.classList.add("blocked");
  } else {
    guardrailBadge.textContent = "Guardrail passed";
    guardrailBadge.classList.remove("blocked");
  }

  section.classList.remove("hidden");
}

function showResult(answer, threadId, isDraft = false) {
  latestAnswerMarkdown = answer || "";

  renderMarkdown(
    document.getElementById("resultBox"),
    latestAnswerMarkdown
  );

  document.getElementById("threadInfo").textContent =
    `Thread ID: ${threadId || "-"}`;

  document.getElementById("resultTitle").textContent = isDraft
    ? "Draft Travel Plan — Awaiting Your Review"
    : "Your Final AI Travel Plan";

  const section = document.getElementById("resultSection");
  section.classList.remove("hidden");
  section.scrollIntoView({ behavior: "smooth", block: "start" });
}

function savePendingDraft(data) {
  const pending = {
    threadId: data.thread_id,
    itinerary: data.itinerary || data.answer || "",
    approvalRequest: data.approval_request || ""
  };

  localStorage.setItem(
    "travel_pending_approval",
    JSON.stringify(pending)
  );
}

function showApproval(data) {
  waitingForApproval = true;
  currentThreadId = data.thread_id;

  localStorage.setItem("travel_thread_id", currentThreadId);

  savePendingDraft(data);

  document.getElementById("approvalRequest").textContent =
    data.approval_request ||
    "Approve the draft or provide feedback before the final plan is generated.";

  document
    .getElementById("approvalSection")
    .classList.remove("hidden");
}

function hideApproval(clearSaved = true) {
  waitingForApproval = false;

  document
    .getElementById("approvalSection")
    .classList.add("hidden");

  document.getElementById("approvalFeedback").value = "";

  if (clearSaved) {
    localStorage.removeItem("travel_pending_approval");
    localStorage.removeItem("travel_thread_id");
    currentThreadId = null;
  }
}

function restorePendingDraft() {
  const raw = localStorage.getItem("travel_pending_approval");

  if (!raw) return;

  try {
    const pending = JSON.parse(raw);

    if (!pending.threadId) return;

    currentThreadId = pending.threadId;
    waitingForApproval = true;

    showResult(
      pending.itinerary,
      pending.threadId,
      true
    );

    document.getElementById("approvalRequest").textContent =
      pending.approvalRequest ||
      "Review the saved draft and approve or request a revision.";

    document
      .getElementById("approvalSection")
      .classList.remove("hidden");

  } catch (error) {
    localStorage.removeItem("travel_pending_approval");
    localStorage.removeItem("travel_thread_id");
  }
}

async function readApiResponse(response) {
  const data = await response.json();

  if (!response.ok || !data.success) {
    throw new Error(
      data.error || `Request failed (${response.status}).`
    );
  }

  return data;
}

async function sendMessage() {
  hideError();

  if (waitingForApproval) {
    showError(
      "Please approve or revise the current draft before starting another plan."
    );
    return;
  }

  const input = document.getElementById("userInput");
  const message = input.value.trim();

  if (!message) {
    showError("Please enter your travel request first.");
    return;
  }

  setLoading(true, "draft");

  try {
    // A new planning request gets a new thread.
    // The thread ID is retained only while its draft awaits approval.
    const response = await fetch("/api/travel", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ message })
    });

    const data = await readApiResponse(response);

    showWorkflow(data);

    if (data.requires_approval) {
      showResult(
        data.itinerary || data.answer,
        data.thread_id,
        true
      );

      showApproval(data);

    } else {
      hideApproval();
      showResult(data.answer, data.thread_id, false);
    }

  } catch (error) {
    showError(error.message);

  } finally {
    setLoading(false, "draft");
  }
}

async function submitApproval(approved) {
  hideError();

  if (!currentThreadId || !waitingForApproval) {
    showError("There is no draft waiting for approval.");
    return;
  }

  const feedbackInput =
    document.getElementById("approvalFeedback");

  const feedback = feedbackInput.value.trim();

  if (!approved && !feedback) {
    showError(
      "Please enter revision feedback before requesting changes."
    );

    feedbackInput.focus();
    return;
  }

  setLoading(true, "approval");

  try {
    const response = await fetch("/api/travel/approve", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        thread_id: currentThreadId,
        approved,
        feedback
      })
    });

    const data = await readApiResponse(response);

    showWorkflow(data);

    // If the user requested a revision, the backend returns
    // another draft requiring another human review.
    if (data.requires_approval) {
      showResult(
        data.itinerary || data.answer,
        data.thread_id,
        true
      );

      showApproval(data);

    } else {
      // Approval completed and the final plan was generated.
      hideApproval(true);

      showResult(
        data.answer,
        data.thread_id,
        false
      );
    }

  } catch (error) {
    showError(error.message);

  } finally {
    setLoading(false, "approval");
  }
}

function copyResult() {
  const text = document.getElementById("resultBox").innerText;

  if (!text) return;

  navigator.clipboard.writeText(text)
    .then(() => {
      const button = document.querySelector(".copy-btn");
      const previous = button.textContent;

      button.textContent = "Copied!";

      setTimeout(() => {
        button.textContent = previous;
      }, 1400);
    })
    .catch(() => {
      showError("Could not copy result.");
    });
}

function downloadPDF() {
  const pdfContent = document.getElementById("pdfContent");

  if (!latestAnswerMarkdown || !pdfContent) {
    showError("No travel plan available to download.");
    return;
  }

  if (typeof html2pdf === "undefined") {
    showError(
      "PDF library did not load. Check your internet connection and retry."
    );
    return;
  }

  const button = document.querySelector(".download-btn");
  const previous = button.textContent;

  button.textContent = "Preparing PDF...";
  button.disabled = true;

  html2pdf()
    .set({
      margin: 0.5,
      filename: "ai-travel-plan.pdf",

      image: {
        type: "jpeg",
        quality: 0.98
      },

      html2canvas: {
        scale: 2,
        useCORS: true,
        backgroundColor: "#ffffff"
      },

      jsPDF: {
        unit: "in",
        format: "a4",
        orientation: "portrait"
      },

      pagebreak: {
        mode: ["avoid-all", "css", "legacy"]
      }
    })
    .from(pdfContent)
    .save()
    .then(() => {
      button.textContent = previous;
      button.disabled = false;
    })
    .catch(() => {
      button.textContent = previous;
      button.disabled = false;

      showError("Could not download PDF.");
    });
}

// Restore any pending human-review draft when the page loads.
document.addEventListener(
  "DOMContentLoaded",
  restorePendingDraft
);

// Ctrl + Enter submits the travel request.
document.addEventListener("keydown", (event) => {
  if (event.ctrlKey && event.key === "Enter") {
    sendMessage();
  }
});