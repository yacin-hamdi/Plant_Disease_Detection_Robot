/* ─────────────────────────────────────────────────────────
   PlantGuard — Frontend Logic (SSE + History Rendering)
   ───────────────────────────────────────────────────────── */

(function () {
    "use strict";

    // ── State ─────────────────────────────────────────────
    let totalDetections = 0;
    let diseaseSet = new Set();
    let healthyCount = 0;

    // ── DOM Elements ──────────────────────────────────────
    const historyList = document.getElementById("history-list");
    const historyEmpty = document.getElementById("history-empty");
    const totalCountEl = document.getElementById("total-count");
    const diseaseCountEl = document.getElementById("disease-count");
    const healthScoreEl = document.getElementById("health-score");

    // ── Plant Emoji Map ───────────────────────────────────
    const plantEmojis = {
        Apple: "🍎",
        Blueberry: "🫐",
        Cherry: "🍒",
        Corn: "🌽",
        Grape: "🍇",
        Orange: "🍊",
        Peach: "🍑",
        Pepper: "🌶️",
        Potato: "🥔",
        Raspberry: "🫐",
        Soybean: "🌱",
        Squash: "🎃",
        Strawberry: "🍓",
        Tomato: "🍅",
    };

    // ── SSE Connection ────────────────────────────────────
    function connectSSE() {
        const evtSource = new EventSource("/api/detections");

        evtSource.onmessage = function (event) {
            try {
                const detection = JSON.parse(event.data);
                addDetection(detection);
            } catch (e) {
                console.error("Failed to parse detection:", e);
            }
        };

        evtSource.onerror = function () {
            console.warn("SSE connection lost. Reconnecting in 3s...");
            evtSource.close();
            setTimeout(connectSSE, 3000);
        };
    }

    // ── Add Detection to UI ───────────────────────────────
    function addDetection(det) {
        // Remove empty state
        if (historyEmpty) {
            historyEmpty.style.display = "none";
        }

        // Update stats
        totalDetections++;
        if (det.severity !== "healthy") {
            diseaseSet.add(det.disease);
        } else {
            healthyCount++;
        }

        totalCountEl.textContent = totalDetections;
        diseaseCountEl.textContent = diseaseSet.size;

        // Health score = % of healthy detections
        const healthPct = Math.round((healthyCount / totalDetections) * 100);
        healthScoreEl.textContent = healthPct + "%";

        // Color-code health score
        if (healthPct >= 70) {
            healthScoreEl.style.color = "var(--severity-healthy)";
        } else if (healthPct >= 40) {
            healthScoreEl.style.color = "var(--severity-moderate)";
        } else {
            healthScoreEl.style.color = "var(--severity-severe)";
        }

        // Build card
        const card = document.createElement("div");
        card.className = "detection-card";
        card.style.animationDelay = "0s";

        const emoji = plantEmojis[det.plant] || "🌿";
        const severityClass = det.severity || "moderate";
        const confidence = Math.round(det.confidence * 100);

        card.innerHTML = `
            <div class="detection-icon ${severityClass}">
                ${emoji}
            </div>
            <div class="detection-info">
                <div class="detection-disease">${escapeHTML(det.disease)}</div>
                <div class="detection-plant">${escapeHTML(det.plant)} · <span class="severity-badge ${severityClass}">${severityClass}</span></div>
            </div>
            <div class="detection-meta">
                <span class="detection-confidence ${severityClass}">${confidence}%</span>
                <span class="detection-time">${formatTime(det.timestamp)}</span>
            </div>
        `;

        // Prepend (newest first)
        historyList.insertBefore(card, historyList.firstChild);

        // Limit visible cards to 50
        while (historyList.children.length > 51) {
            historyList.removeChild(historyList.lastChild);
        }
    }

    // ── Helpers ───────────────────────────────────────────
    function escapeHTML(str) {
        const div = document.createElement("div");
        div.textContent = str;
        return div.innerHTML;
    }

    function formatTime(timestamp) {
        if (!timestamp) return "";
        // timestamp is "YYYY-MM-DD HH:MM:SS"
        const parts = timestamp.split(" ");
        return parts.length > 1 ? parts[1] : timestamp;
    }

    // ── Clear History ─────────────────────────────────────
    window.clearHistory = async function () {
        // Clear backend
        try {
            await fetch("/api/history/clear", { method: "POST" });
        } catch (e) {
            console.error("Failed to clear backend history", e);
        }

        // Reset state
        totalDetections = 0;
        diseaseSet = new Set();
        healthyCount = 0;
        totalCountEl.textContent = "0";
        diseaseCountEl.textContent = "0";
        healthScoreEl.textContent = "100%";
        healthScoreEl.style.color = "var(--severity-healthy)";

        // Clear DOM
        historyList.innerHTML = "";

        // Show empty state
        const emptyDiv = document.createElement("div");
        emptyDiv.className = "history-empty";
        emptyDiv.id = "history-empty";
        emptyDiv.innerHTML = `
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" opacity="0.4">
                <path d="M12 2L2 7l10 5 10-5-10-5z"/>
                <path d="M2 17l10 5 10-5"/>
                <path d="M2 12l10 5 10-5"/>
            </svg>
            <p>Waiting for detections...</p>
            <span>AI is analyzing the camera feed</span>
        `;
        historyList.appendChild(emptyDiv);
    };

    // ─────────────────────────────────────────────────────
    //  Chatbot Logic
    // ─────────────────────────────────────────────────────
    const chatbotPanel = document.getElementById("chatbot-panel");
    const chatbotToggle = document.getElementById("chatbot-toggle");
    const chatMessages = document.getElementById("chatbot-messages");
    const chatInput = document.getElementById("chatbot-input");
    const chatSendBtn = document.getElementById("chatbot-send");
    let chatOpen = false;
    let chatHistory = [];

    window.toggleChatbot = function () {
        chatOpen = !chatOpen;
        chatbotPanel.classList.toggle("open", chatOpen);
        chatbotToggle.classList.toggle("active", chatOpen);
        if (chatOpen) {
            setTimeout(() => chatInput.focus(), 400);
        }
    };

    window.sendMessage = async function (e) {
        e.preventDefault();
        const message = chatInput.value.trim();
        if (!message) return;

        // Add user message
        appendMessage("user", message);
        chatInput.value = "";
        chatSendBtn.disabled = true;

        // Show typing indicator
        const typingEl = showTypingIndicator();

        try {
            // Build context from recent detections
            const recentDetections = [];
            const cards = historyList.querySelectorAll(".detection-card");
            cards.forEach((card, i) => {
                if (i < 10) {
                    const disease = card.querySelector(".detection-disease")?.textContent || "";
                    const plant = card.querySelector(".detection-plant")?.textContent || "";
                    recentDetections.push(`${plant}: ${disease}`);
                }
            });

            const response = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    message: message,
                    history: chatHistory.slice(-10),
                    context: recentDetections,
                }),
            });

            // Remove typing indicator
            typingEl.remove();

            if (response.ok) {
                const data = await response.json();
                appendMessage("bot", data.reply);
                chatHistory.push({ role: "user", text: message });
                chatHistory.push({ role: "bot", text: data.reply });
            } else {
                const errData = await response.json().catch(() => ({}));
                appendMessage("bot", errData.error || "Sorry, something went wrong. Please try again.");
            }
        } catch (err) {
            typingEl.remove();
            appendMessage("bot", "⚠️ Could not connect to the server. Make sure Flask is running.");
            console.error("Chat error:", err);
        }

        chatSendBtn.disabled = false;
        chatInput.focus();
    };

    function appendMessage(role, text) {
        const msg = document.createElement("div");
        msg.className = `chat-message ${role}`;

        const avatarHTML = role === "bot"
            ? `<div class="chat-avatar bot-avatar">
                 <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
                   <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2z" fill="url(#g)"/>
                   <defs><linearGradient id="g" x1="2" y1="2" x2="22" y2="22">
                     <stop offset="0%" stop-color="#4285F4"/>
                     <stop offset="50%" stop-color="#9B72CB"/>
                     <stop offset="100%" stop-color="#D96570"/>
                   </linearGradient></defs>
                 </svg>
               </div>`
            : `<div class="chat-avatar user-avatar">You</div>`;

        // Convert basic markdown-like formatting
        const formattedText = text
            .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
            .replace(/\*(.*?)\*/g, "<em>$1</em>")
            .replace(/\n/g, "<br>");

        msg.innerHTML = `
            ${avatarHTML}
            <div class="chat-bubble">${formattedText}</div>
        `;

        chatMessages.appendChild(msg);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function showTypingIndicator() {
        const msg = document.createElement("div");
        msg.className = "chat-message bot";
        msg.innerHTML = `
            <div class="chat-avatar bot-avatar">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
                    <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2z" fill="url(#g)"/>
                    <defs><linearGradient id="g" x1="2" y1="2" x2="22" y2="22">
                        <stop offset="0%" stop-color="#4285F4"/>
                        <stop offset="50%" stop-color="#9B72CB"/>
                        <stop offset="100%" stop-color="#D96570"/>
                    </linearGradient></defs>
                </svg>
            </div>
            <div class="chat-bubble">
                <div class="typing-indicator">
                    <span></span><span></span><span></span>
                </div>
            </div>
        `;
        chatMessages.appendChild(msg);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return msg;
    }

    // ─────────────────────────────────────────────────────
    //  Robot Control Logic
    // ─────────────────────────────────────────────────────
    const robotPanel = document.getElementById("robot-panel");
    const robotToggle = document.getElementById("robot-toggle");
    const modeLabelManual = document.getElementById("mode-label-manual");
    const modeLabelAuto = document.getElementById("mode-label-auto");
    const dpadContainer = document.getElementById("dpad-container");
    let robotOpen = false;
    let robotMode = "manual";

    window.toggleRobotPanel = function () {
        robotOpen = !robotOpen;
        robotPanel.classList.toggle("open", robotOpen);
        robotToggle.classList.toggle("active", robotOpen);
    };

    window.changeRobotMode = async function (e) {
        const isAuto = e.target.checked;
        robotMode = isAuto ? "auto" : "manual";

        modeLabelManual.classList.toggle("active", !isAuto);
        modeLabelAuto.classList.toggle("active", isAuto);

        // Disable D-Pad when in Auto mode
        if (isAuto) {
            dpadContainer.classList.add("disabled");
        } else {
            dpadContainer.classList.remove("disabled");
        }

        try {
            await fetch("/api/robot/mode", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ mode: robotMode }),
            });
        } catch (err) {
            console.error("Failed to send mode change:", err);
        }
    };

    window.sendMove = async function (direction) {
        if (robotMode !== "manual") return;

        try {
            await fetch("/api/robot/move", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ direction: direction }),
            });
        } catch (err) {
            console.error("Failed to send move command:", err);
        }
    };

    // ── Init ──────────────────────────────────────────────
    // ── Sensor Polling ────────────────────────────────────
    const tempEl = document.getElementById("temp-value");
    const humidEl = document.getElementById("humid-value");

    async function fetchSensors() {
        try {
            const resp = await fetch("/api/sensors");
            const data = await resp.json();

            if (data.temperature !== null) {
                tempEl.textContent = data.temperature.toFixed(1) + "°C";
                humidEl.textContent = data.humidity.toFixed(1) + "%";

                // Color code temperature
                if (data.temperature > 35) {
                    tempEl.style.color = "var(--severity-severe)";
                } else if (data.temperature > 28) {
                    tempEl.style.color = "var(--severity-moderate)";
                } else {
                    tempEl.style.color = "var(--severity-healthy)";
                }

                // Color code humidity
                if (data.humidity > 80 || data.humidity < 30) {
                    humidEl.style.color = "var(--severity-moderate)";
                } else {
                    humidEl.style.color = "var(--severity-healthy)";
                }
            } else {
                tempEl.textContent = "--°C";
                humidEl.textContent = "--%";
            }
        } catch (e) {
            console.warn("Sensor fetch failed:", e);
        }
    }

    fetchSensors();
    setInterval(fetchSensors, 2000);  // update every 2 seconds

    connectSSE();
})();

