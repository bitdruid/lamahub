/**
 * Lamahub - Main Application
 * @description Initializes the application and sets up event listeners.
 * Tabs, toasts, the log view and accent theming are handled by the druids
 * framework; this only wires app behavior onto the druid elements.
 */

/**
 * Reload every model-scoped section of the dashboard (one /models fetch feeds
 * the table, rail stats and chat selector).
 */
function refreshAllData() {
    loadRunningModels();
    loadFixedModels().then(loadModelsList);
}

/**
 * Usage share as a whole percent, and its threshold class (warn 80+, danger 95+).
 * @param {number} used
 * @param {number} total
 * @returns {{pct: number, cls: string}}
 */
function usage(used, total) {
    const pct = total ? Math.round((used / total) * 100) : 0;
    return { pct, cls: pct >= 95 ? "danger" : pct >= 80 ? "warn" : "" };
}

/**
 * Poll host resources: short percentages in the navbar, bars and totals in the
 * rail tile (one /system fetch feeds both).
 */
async function loadSystem() {
    const data = await fetchAPI("/system");
    const header = document.getElementById("system-status");
    const card = document.getElementById("system-card");
    const tile = document.getElementById("system-info");
    if (!header || !tile || data.error) return;

    const rows = [];
    if (data.cpu && data.cpu.percent !== null) {
        rows.push({ label: "CPU", ...usage(data.cpu.percent, 100), text: `${data.cpu.percent}% of ${data.cpu.cores} cores` });
    }
    if (data.ram) rows.push({ label: "RAM", ...usage(data.ram.used, data.ram.total), used: data.ram.used, total: data.ram.total });
    (data.gpus || []).forEach((gpu, i) => {
        const label = data.gpus.length > 1 ? `VRAM ${i}` : "VRAM";
        rows.push({ label, title: gpu.name, ...usage(gpu.used, gpu.total), used: gpu.used, total: gpu.total });
    });
    if (data.disk) rows.push({ label: "Disk", title: "models folder", ...usage(data.disk.used, data.disk.total), used: data.disk.used, total: data.disk.total });
    for (const row of rows) row.text = row.text || `${formatBytes(row.used)} / ${formatBytes(row.total)}`;

    header.innerHTML = rows
        .map((r) => `<span class="df-badge ${r.cls}" title="${escapeAttr([r.title, r.text].filter(Boolean).join(" — "))}">${r.label} ${r.pct}%</span>`)
        .join("");
    card.hidden = !rows.length;
    tile.innerHTML = rows
        .map(
            (r) => `
        <div>
            <div class="df-row lh-system-row"><span title="${escapeAttr(r.title || "")}">${r.label}</span><span class="df-muted">${escapeHtml(r.text)}</span></div>
            <druid-progress class="${r.cls ? `df-${r.cls}` : ""}" value="${r.pct}" max="100"></druid-progress>
        </div>`,
        )
        .join("");
}

/**
 * The OpenAI-compatible base URL clients use.
 * @returns {string}
 */
function gatewayUrl() {
    return `${location.origin}${APP_BASE_PATH}/v1`;
}

/**
 * Show the gateway URL in the navbar as a copy button (model-name copy styling).
 */
function showGatewayUrl() {
    const el = document.getElementById("endpoint-url");
    if (!el) return;
    const url = gatewayUrl();
    el.innerHTML = `
        <span class="lh-endpoint-dot" aria-hidden="true"></span>
        <button type="button" class="model-name-button" data-model-name="${escapeAttr(url)}"
                title="Copy the API base URL" aria-label="Copy the API base URL ${escapeAttr(url)}">
            <span class="model-name-label">${escapeHtml(url)}</span>
        </button>
    `;
}

/**
 * Initialize page functionality on DOM load.
 */
document.addEventListener("DOMContentLoaded", function () {
    console.log("DOM loaded, initializing application");

    // Ensure markdown-it is initialized
    if (!md) {
        initializeMarkdown();
    }

    console.log("Loading dashboard data");
    initializeModelNameCopyHandlers();
    showGatewayUrl();
    refreshAllData();
    initEngineTab();

    // Set up refresh intervals
    loadSystem();
    setInterval(() => loadRunningModels(), 5000);
    setInterval(loadSystem, 5000);
    setInterval(fetchModels, 30000); // rail stats; 30s keeps log noise down

    // Set up model pull functionality
    const pullBtn = document.getElementById("pull-model-btn");
    if (pullBtn) {
        pullBtn.addEventListener("click", pullModel);
    }

    // the header's druid-search drives druid-table's filter (it reapplies
    // itself on every rebuild, so nothing to re-run after a reload)
    const modelSearchInput = document.getElementById("model-search-input");
    const modelsTable = document.getElementById("models-table");
    if (modelSearchInput && modelsTable) {
        modelSearchInput.addEventListener("search", (e) => modelsTable.setFilter(e.detail.value));
    }

    const modelInput = document.getElementById("model-name-input");
    if (modelInput) {
        modelInput.addEventListener("keypress", (e) => {
            if (e.key === "Enter") {
                pullModel();
            }
        });
    }

    // Set up reset sort button
    const resetSortBtn = document.getElementById("reset-sort-btn");
    if (resetSortBtn) {
        resetSortBtn.addEventListener("click", resetTableSort);
    }

    // Options panel visibility follows the toggle button's active state
    const optionsBtn = document.getElementById("prompt-options-btn");
    const optionsPanel = document.getElementById("prompt-options");
    if (optionsBtn && optionsPanel) {
        optionsBtn.addEventListener("toggle-change", (e) => {
            optionsPanel.hidden = !e.detail.active;
        });
    }

    // Set up chat functionality
    const sendChatBtn = document.getElementById("send-chat-btn");
    if (sendChatBtn) {
        sendChatBtn.addEventListener("click", sendChatMessage);
    }

    const chatInput = document.getElementById("chat-input");
    if (chatInput) {
        chatInput.addEventListener("keypress", (e) => {
            if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                sendChatMessage();
            }
        });
    }

    const clearChatBtn = document.getElementById("clear-chat-btn");
    if (clearChatBtn) {
        clearChatBtn.addEventListener("click", clearChat);
    }

    initSystemPrompt();
    initThinking();
    initChatAttachments();
    initDeployTab();
});

// code highlight theme follows the resolved druids theme (<html data-theme>)
function syncCodeTheme() {
    const light = document.documentElement.dataset.theme === "light";
    document.getElementById("hljs-light").disabled = !light;
    document.getElementById("hljs-dark").disabled = light;
}
syncCodeTheme();
new MutationObserver(syncCodeTheme).observe(document.documentElement, { attributeFilter: ["data-theme"] });

// Socket.io event handlers
if (typeof socket !== "undefined") {
    socket.on("connect", function () {
        console.log("Connected to server");
    });

    socket.on("model_update", function (data) {
        console.log("Model update received:", data);
        refreshAllData();
    });
}
