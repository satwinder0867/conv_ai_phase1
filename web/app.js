// CityCare web chat: talks to the API with relative URLs, so it works at "/" locally and
// under a proxy prefix such as /proxy/8000/ on Prayogshala. No framework, no build step.
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const log = $("log");
  const input = $("msg");
  const sendBtn = $("send");

  const SLOT_ORDER = ["doctor", "specialty", "service", "date", "time", "patient_name", "phone"];
  const STAGES = ["nlu", "policy", "render", "total"];

  let sessionId = newSessionId();
  let maxChars = 1000;
  let health = null;
  let busy = false;
  const turns = []; // {user, reply, trace, at} for the trace panel and the transcript

  // ---- helpers ------------------------------------------------------------------------
  function newSessionId() {
    // Pattern accepted by the API: letters, digits, _ and -, up to 64 characters.
    const rand = (window.crypto && crypto.randomUUID) ? crypto.randomUUID()
      : Date.now().toString(36) + Math.random().toString(36).slice(2);
    return "web-" + rand.replace(/[^A-Za-z0-9_-]/g, "").slice(0, 40);
  }

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // Hide all but the last four digits of anything that looks like a phone number.
  function maskPhones(text) {
    return text.replace(/(?:\+?91[\s-]?)?\d(?:[\s-]?\d){9}/g, (m) => {
      const digits = m.replace(/\D/g, "");
      return "*".repeat(Math.max(digits.length - 4, 0)) + digits.slice(-4);
    });
  }

  async function api(path, options) {
    const res = await fetch(path, options); // relative path: keeps any proxy prefix
    let body = null;
    try { body = await res.json(); } catch (e) { /* non-JSON error page */ }
    if (!res.ok) {
      const detail = body && body.detail;
      const msg = typeof detail === "string" ? detail
        : Array.isArray(detail) ? detail.map((d) => d.problem).join("; ")
        : "The server returned an error (" + res.status + ").";
      const err = new Error(msg);
      err.status = res.status;
      throw err;
    }
    return body;
  }

  function scrollToEnd() { log.scrollTop = log.scrollHeight; }

  function addMessage(role, text) {
    const li = el("li", "msg " + role, text);
    log.appendChild(li);
    scrollToEnd();
    return li;
  }

  function setBusy(on) {
    busy = on;
    sendBtn.disabled = on;
    input.disabled = on;
    if (!on) input.focus();
  }

  function updateCounter() {
    const n = input.value.length;
    $("counter").textContent = n > maxChars * 0.8 ? n + " / " + maxChars : "";
  }

  // ---- health / status line -----------------------------------------------------------
  async function loadHealth() {
    const status = $("status");
    try {
      health = await api("api/health");
      maxChars = health.max_message_chars;
      $("clinic-name").textContent = health.clinic;
      document.title = health.clinic + " Assistant";
      const llm = health.llm_available ? "LLM: " + health.nlu_model : "Offline rules mode";
      status.textContent = llm + " · NLU " + health.nlu_mode + " · today " + health.today;
      status.className = "status ok";
    } catch (e) {
      status.textContent = "Server not reachable";
      status.className = "status down";
    }
  }

  // ---- sending a message --------------------------------------------------------------
  async function send(text) {
    text = text.trim();
    if (!text || busy) return;
    if (text.length > maxChars) {
      addMessage("system", "That message is too long (" + text.length + " characters, limit " + maxChars + ").");
      return;
    }
    addMessage("user", text);
    input.value = "";
    updateCounter();
    setBusy(true);
    const typing = addMessage("bot typing", "…");
    try {
      const res = await api("api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, message: text }),
      });
      typing.remove();
      const turn = { user: text, reply: res.reply, trace: res.trace, at: new Date() };
      turns.push(turn);
      addBotMessage(turn, turns.length - 1);
      showTrace(turns.length - 1);
    } catch (e) {
      typing.remove();
      addMessage("system", e.status ? e.message : "Can't reach the server. Is scripts/serve.py running?");
    } finally {
      setBusy(false);
    }
  }

  function addBotMessage(turn, index) {
    const li = el("li", "msg bot", turn.reply);
    li.tabIndex = 0;
    li.dataset.turn = index;
    li.appendChild(el("span", "tag", turn.trace.intent + " → " + turn.trace.action));
    li.addEventListener("click", () => showTrace(index));
    li.addEventListener("keydown", (e) => { if (e.key === "Enter") showTrace(index); });
    log.appendChild(li);
    scrollToEnd();
  }

  // ---- trace panel --------------------------------------------------------------------
  function showTrace(index) {
    const t = turns[index].trace;
    document.querySelectorAll(".msg.bot.selected").forEach((n) => n.classList.remove("selected"));
    const sel = log.querySelector('.msg.bot[data-turn="' + index + '"]');
    if (sel) sel.classList.add("selected");
    $("trace-turn").textContent = "Turn " + (index + 1) + " of " + turns.length;

    const body = $("trace-body");
    body.replaceChildren();

    body.appendChild(el("h3", null, "Understanding (NLU)"));
    body.appendChild(kv([
      ["Intent", t.intent],
      ["Confidence", t.confidence.toFixed(2)],
      ["Parsed by", t.nlu_source],
    ]));

    body.appendChild(el("h3", null, "Dialogue decision"));
    body.appendChild(kv([
      ["Action", t.action],
      ["Phase", t.phase],
      ["Waiting for", t.pending_action || "nothing"],
      ["Reply", (t.used_llm_render ? "LLM" : "template") + (t.grounded ? "" : " (LLM rejected, template used)")],
    ]));

    body.appendChild(el("h3", null, "Remembered slots"));
    const table = el("table", "slots");
    const keys = SLOT_ORDER.filter((k) => k in t.slots)
      .concat(Object.keys(t.slots).filter((k) => !SLOT_ORDER.includes(k)));
    keys.forEach((k) => {
      const tr = el("tr");
      tr.appendChild(el("td", null, k.replace("_", " ")));
      const v = t.slots[k];
      tr.appendChild(el("td", v ? null : "empty", v ? String(v) : "—"));
      table.appendChild(tr);
    });
    body.appendChild(table);

    if (t.notes.length || t.nlu_warnings.length) {
      body.appendChild(el("h3", null, "Policy notes and warnings"));
      const ul = el("ul", "list");
      t.notes.forEach((n) => ul.appendChild(el("li", null, n)));
      t.nlu_warnings.forEach((w) => ul.appendChild(el("li", "pill bad", w)));
      body.appendChild(ul);
    }

    body.appendChild(el("h3", null, "Latency"));
    const bars = el("div", "bars");
    const total = Math.max(t.latency_ms.total || 0, 0.001);
    STAGES.forEach((s) => {
      const ms = t.latency_ms[s] || 0;
      const row = el("div", "bar");
      row.appendChild(el("span", null, s));
      const track = el("span", "track");
      const fill = el("span", "fill");
      fill.style.display = "block";
      fill.style.width = Math.min(100, (ms / total) * 100) + "%";
      track.appendChild(fill);
      row.appendChild(track);
      row.appendChild(el("span", "ms", ms.toFixed(2) + " ms"));
      bars.appendChild(row);
    });
    body.appendChild(bars);
  }

  function kv(pairs) {
    const dl = el("dl", "kv");
    pairs.forEach(([k, v]) => { dl.appendChild(el("dt", null, k)); dl.appendChild(el("dd", null, v)); });
    return dl;
  }

  // ---- memory, reset, transcript ------------------------------------------------------
  async function showMemory() {
    try {
      const res = await api("api/sessions/" + encodeURIComponent(sessionId) + "/state");
      $("state-json").textContent = JSON.stringify(res.state, null, 2);
    } catch (e) {
      $("state-json").textContent = "Could not load: " + e.message;
    }
    $("state-dialog").showModal();
  }

  async function resetConversation() {
    try { await api("api/sessions/" + encodeURIComponent(sessionId) + "/reset", { method: "POST" }); }
    catch (e) { /* the new session id below starts clean anyway */ }
    sessionId = newSessionId();
    turns.length = 0;
    log.replaceChildren();
    $("trace-turn").textContent = "No turns yet";
    $("trace-body").replaceChildren(el("p", "muted", "New conversation started."));
    greet();
  }

  function downloadTranscript() {
    if (!turns.length) {
      addMessage("system", "Nothing to download yet.");
      return;
    }
    const h = health || {};
    const lines = [
      "# Transcript: " + (h.clinic || "CityCare Clinic") + " assistant",
      "",
      "- Session: `" + sessionId + "`",
      "- Exported: " + new Date().toLocaleString(),
      "- Mode: NLU " + (h.nlu_mode || "?") + ", " + (h.llm_available ? "LLM " + h.nlu_model : "offline rules") +
        ", today " + (h.today || "?"),
      "",
      "| # | User | Assistant | Intent | Action | Phase |",
      "|---|---|---|---|---|---|",
    ];
    const cell = (s) => String(s).replace(/\|/g, "\\|").replace(/\n/g, " ");
    turns.forEach((t, i) => {
      lines.push("| " + (i + 1) + " | " + cell(maskPhones(t.user)) + " | " + cell(t.reply) + " | " +
        t.trace.intent + " | " + t.trace.action + " | " + t.trace.phase + " |");
    });
    lines.push("", "Phone numbers typed by the user are masked in this file.", "");
    const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
    const a = el("a");
    a.href = URL.createObjectURL(blob);
    a.download = "transcript-" + new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-") + ".md";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function greet() {
    addMessage("bot", "Hello! I can tell you about our doctors, services and opening hours, " +
      "and book or cancel an appointment. How can I help?");
  }

  // ---- wiring -------------------------------------------------------------------------
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });
  input.addEventListener("input", updateCounter);
  document.querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => send(b.dataset.say)));
  $("btn-state").addEventListener("click", showMemory);
  $("btn-reset").addEventListener("click", resetConversation);
  $("btn-download").addEventListener("click", downloadTranscript);
  $("state-close").addEventListener("click", () => $("state-dialog").close());

  loadHealth();
  greet();
  input.focus();
})();
