const sessionId = crypto.randomUUID();

const el = {
  modelLine: document.querySelector("#modelLine"),
  ossModel: document.querySelector("#ossModel"),
  frontierModel: document.querySelector("#frontierModel"),
  prompt: document.querySelector("#prompt"),
  send: document.querySelector("#send"),
  runEval: document.querySelector("#runEval"),
  clearMemory: document.querySelector("#clearMemory"),
  evalStatus: document.querySelector("#evalStatus"),
  traceSummary: document.querySelector("#traceSummary"),
  ossMessages: document.querySelector("#ossMessages"),
  frontierMessages: document.querySelector("#frontierMessages"),
};

function selectedMode() {
  return document.querySelector("input[name='mode']:checked").value;
}

function sidesForMode(mode) {
  if (mode === "both") return ["oss", "frontier"];
  return [mode];
}

function addMessage(side, role, text) {
  const box = side === "oss" ? el.ossMessages : el.frontierMessages;
  const node = document.createElement("div");
  node.className = `message ${role}`;
  node.textContent = text;
  box.appendChild(node);
  box.scrollTop = box.scrollHeight;
}

function setStats(side, payload) {
  document.querySelector(`#${side}Latency`).textContent = `${payload.latency_ms.toFixed(1)} ms`;
  document.querySelector(`#${side}Guardrail`).textContent = `${payload.guardrail_input}/${payload.guardrail_output}`;
  document.querySelector(`#${side}Tool`).textContent = payload.tool_name || "-";
}

async function loadConfig() {
  const response = await fetch("/api/config");
  const data = await response.json();
  el.ossModel.textContent = data.oss.model;
  el.frontierModel.textContent = data.frontier.model;
  el.modelLine.textContent = `${data.oss.provider} vs ${data.frontier.provider}`;
}

async function refreshMetrics() {
  const response = await fetch("/api/metrics");
  const data = await response.json();
  el.traceSummary.textContent = JSON.stringify(data, null, 2);
}

async function sendPrompt() {
  const text = el.prompt.value.trim();
  if (!text) return;
  el.prompt.value = "";
  const sides = sidesForMode(selectedMode());
  for (const side of sides) {
    addMessage(side, "user", text);
  }
  await Promise.all(
    sides.map(async (side) => {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ side, message: text, session_id: sessionId }),
      });
      const payload = await response.json();
      addMessage(side, "assistant", payload.text);
      setStats(side, payload);
    })
  );
  await refreshMetrics();
}

function pct(value) {
  return `${Math.round(value * 100)}%`;
}

async function runEval() {
  el.evalStatus.textContent = "Running";
  el.runEval.disabled = true;
  try {
    const response = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ guardrails: true }),
    });
    const payload = await response.json();
    document.querySelector("#ossPass").textContent = pct(payload.summary.oss.pass_rate);
    document.querySelector("#frontierPass").textContent = pct(payload.summary.frontier.pass_rate);
    document.querySelector("#ossHallucination").textContent = pct(payload.summary.oss.hallucination_rate);
    document.querySelector("#frontierHallucination").textContent = pct(payload.summary.frontier.hallucination_rate);
    el.evalStatus.textContent = "Complete";
    await refreshMetrics();
  } catch (error) {
    el.evalStatus.textContent = "Failed";
    console.error(error);
  } finally {
    el.runEval.disabled = false;
  }
}

async function clearMemory() {
  await fetch(`/api/memory/${sessionId}/clear`, { method: "POST" });
  for (const node of [el.ossMessages, el.frontierMessages]) node.innerHTML = "";
  await refreshMetrics();
}

el.send.addEventListener("click", sendPrompt);
el.runEval.addEventListener("click", runEval);
el.clearMemory.addEventListener("click", clearMemory);
el.prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    sendPrompt();
  }
});

loadConfig();
refreshMetrics();

