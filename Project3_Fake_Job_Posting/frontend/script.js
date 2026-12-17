// Replace this value with the active Cloudflare URL printed by the notebook.
const API_BASE_URL = "https://shops-superb-enrolled-formula.trycloudflare.com";

const form = document.getElementById("jobForm");
const button = document.getElementById("submitButton");
const resultBox = document.getElementById("result");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!API_BASE_URL.startsWith("https://")) {
    alert("Add your active HTTPS API URL to API_BASE_URL in script.js first.");
    return;
  }
  button.disabled = true;
  button.textContent = "Analyzing...";
  resultBox.style.display = "none";
  const record = {
    title: document.getElementById("title").value,
    company_profile: document.getElementById("company_profile").value,
    description: document.getElementById("description").value,
    requirements: document.getElementById("requirements").value,
    benefits: document.getElementById("benefits").value
  };
  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records: [record] })
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
    const prediction = payload.results[0];
    document.getElementById("classification").textContent = prediction.classification;
    document.getElementById("probability").textContent =
      `Estimated fraud probability: ${(prediction.fraud_probability * 100).toFixed(2)}%`;
    document.getElementById("version").textContent = `Model version: ${payload.model_version}`;
    resultBox.style.display = "block";
  } catch (error) {
    alert(`Could not get a prediction: ${error.message}. Check that the notebook API and Cloudflare tunnel are still running.`);
  } finally {
    button.disabled = false;
    button.textContent = "Analyze job posting";
  }
});