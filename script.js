const predictForm = document.getElementById("predict-form");
const predictionResult = document.getElementById("prediction-result");

predictForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = predictForm.querySelector("button[type=submit]");
  button.disabled = true; button.textContent = "Analysing...";
  const data = Object.fromEntries(new FormData(predictForm).entries());
  Object.keys(data).forEach(key => data[key] = Number(data[key]));
  try {
    const response = await fetch("/api/predict", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Prediction failed.");
    predictionResult.innerHTML = "<h3>Top 3 suitable crop matches</h3>" + result.predictions.map((item, index) => `
      <div class="crop-row"><strong>${index + 1}. ${escapeHtml(item.crop)}</strong>
      <div class="bar"><i style="width:${Math.max(0, Math.min(100, item.confidence))}%"></i></div>
      <b>${item.confidence}%</b></div>`).join("");
    predictionResult.classList.add("show");
  } catch (error) {
    predictionResult.textContent = error.message; predictionResult.classList.add("show");
  } finally {
    button.disabled = false; button.innerHTML = 'Predict suitable crops <span>→</span>';
  }
});

let conversationHistory = [];
const chatForm = document.getElementById("chat-form");
const chatText = document.getElementById("chat-text");
const chatMessages = document.getElementById("chat-messages");

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#039;"}[char]));
}
function addMessage(text, role) {
  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.textContent = text;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}
async function sendChat(message) {
  if (!message.trim()) return;
  addMessage(message, "user");
  chatText.value = "";
  try {
    const response = await fetch("/api/chat", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message, history: conversationHistory})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Chat failed.");
    conversationHistory = result.history || conversationHistory;
    addMessage(result.answer, "bot");
  } catch (error) {
    addMessage(error.message, "bot");
  }
}
chatForm.addEventListener("submit", event => {
  event.preventDefault(); sendChat(chatText.value);
});
document.querySelectorAll("[data-question]").forEach(button => {
  button.addEventListener("click", () => sendChat(button.dataset.question));
});
