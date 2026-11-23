/**
 * Lamahub - Engine Tab
 * @description Installs prebuilt engines (llama.cpp, ollama — GitHub releases),
 * switches the active build per engine, edits the runtime settings (default args, idle timeout, max
 * models) and the /v1 API key, and shows the gateway URLs clients point at.
 */

// build -> [{variant, size}] from the releases listing
let engineReleases = {};
let enginePoll = null;

/**
 * Render the installed engines table.
 * @param {Array<Object>} installed - Installed engines from /engines.
 */
function renderEngines(installed) {
    const list = document.getElementById("engines-list");
    if (!installed.length) {
        list.innerHTML = placeholderRow("No engine installed — pick an engine, build and variant, then Install", "", 7);
        return;
    }
    list.innerHTML = installed
        .map((engine) => {
            const id = escapeAttr(engine.id);
            const kind = escapeAttr(engine.kind);
            const actions = engine.active
                ? '<span class="df-badge ok">active</span>'
                : `<druid-icon-button circle small icon="check" onclick="activateEngine('${kind}', '${id}')"
                        label="Use ${id} for ${kind}"></druid-icon-button>
                   <druid-icon-button circle small class="df-danger" icon="x" onclick="removeEngine('${kind}', '${id}')"
                        label="Remove ${id}"></druid-icon-button>`;
            return `
        <tr>
            <td data-value="${kind}">${escapeHtml(engine.kind)}</td>
            <td data-value="${escapeAttr(engine.build)}">${escapeHtml(engine.build)}</td>
            <td>${escapeHtml(engine.variant)}</td>
            <td class="df-muted">${escapeHtml(engine.version || "")}</td>
            <td class="num" data-value="${engine.size || 0}">${formatBytes(engine.size || 0)}</td>
            <td data-value="${engine.installed || 0}">${formatDate(new Date(engine.installed * 1000).toISOString())}</td>
            <td><div class="df-row gap-sm lh-row-actions">${actions}</div></td>
        </tr>`;
        })
        .join("");
}

/**
 * Mirror the running install onto the progress strip; true while it runs.
 * @param {Object} install - The /engines install record.
 * @returns {boolean}
 */
function renderInstall(install) {
    const strip = document.getElementById("engine-install-status");
    const btn = document.getElementById("engine-install-btn");
    strip.hidden = !install.active;
    if (install.active) {
        btn.setAttribute("loading", "");
        const file = install.stage === "download" ? ` ${install.file}` : "";
        document.getElementById("engine-install-text").textContent = `${install.kind} ${install.id}: ${install.stage}${file}`;
        renderProgress(
            document.getElementById("engine-install-progress"),
            document.getElementById("engine-install-percent"),
            install.completed,
            install.total || 1,
        );
    } else {
        btn.removeAttribute("loading");
    }
    return install.active;
}

/**
 * Reload installed engines and the install state; polls while an install runs.
 */
async function loadEngines() {
    const data = await fetchAPI("/engines");
    if (data.error) {
        document.getElementById("engines-list").innerHTML = placeholderRow(`Error: ${escapeHtml(data.error)}`, "df-danger", 7);
        return;
    }
    renderEngines(data.installed || []);
    const running = renderInstall(data.install || {});
    if (running && !enginePoll) {
        enginePoll = setInterval(loadEngines, 1000);
    } else if (!running && enginePoll) {
        clearInterval(enginePoll);
        enginePoll = null;
        const install = data.install || {};
        if (install.error) showNotification(`Engine install failed: ${install.error}`, "danger");
        else if (install.stage === "done") showNotification(`${install.kind} ${install.id} installed`, "success");
    }
}

/**
 * Fill the variant picker for the chosen build (newest CUDA first).
 * @param {string} build - Release tag, e.g. b12633.
 */
function fillVariants(build) {
    const select = document.getElementById("engine-variant-select");
    const variants = engineReleases[build] || [];
    select.innerHTML = variants
        .map((v) => `<option value="${escapeAttr(v.variant)}">${escapeHtml(v.variant)} (${formatBytes(v.size)})</option>`)
        .join("");
    select.value = variants.length ? variants[0].variant : "";
}

/**
 * The engine kind picked for installing ("llama.cpp" or "ollama").
 * @returns {string}
 */
function engineKind() {
    return document.getElementById("engine-kind-select").value || "llama.cpp";
}

/**
 * Load the picked engine's release listing into the build/variant pickers.
 */
async function loadEngineReleases() {
    const select = document.getElementById("engine-build-select");
    const kind = engineKind();
    select.innerHTML = "";
    document.getElementById("engine-variant-select").innerHTML = "";
    const data = await fetchAPI(`/engines/${encodeURIComponent(kind)}/releases`);
    if (data.error && !(data.releases || []).length) {
        showNotification(`Could not list ${kind} releases: ${data.error}`, "danger");
        return;
    }
    engineReleases = Object.fromEntries(data.releases.map((r) => [r.build, r.variants]));
    select.innerHTML = data.releases
        .map((r, i) => `<option value="${escapeAttr(r.build)}">${escapeHtml(r.build)}${i === 0 ? " (latest)" : ""}</option>`)
        .join("");
    if (data.releases.length) {
        select.value = data.releases[0].build;
        fillVariants(select.value);
    }
}

async function installEngine() {
    const build = document.getElementById("engine-build-select").value;
    const variant = document.getElementById("engine-variant-select").value;
    if (!build || !variant) {
        showNotification("Pick a build and a variant first", "warning");
        return;
    }
    const result = await fetchAPI(`/engines/${encodeURIComponent(engineKind())}/install`, {
        method: "POST",
        body: JSON.stringify({ build, variant }),
    });
    if (result.status === "error") {
        showNotification(result.message, "danger");
        return;
    }
    loadEngines();
}

async function activateEngine(kind, engineId) {
    const path = `/engines/${encodeURIComponent(kind)}/${encodeURIComponent(engineId)}`;
    const result = await fetchAPI(`${path}/activate`, { method: "POST" });
    if (result.status === "success") {
        showNotification(`${kind} ${engineId} is active — models started from now on use it`, "success");
        loadEngines();
    } else {
        showNotification(result.message, "danger");
    }
}

async function removeEngine(kind, engineId) {
    const ok = await druids.confirm(`Remove ${kind} "${engineId}"?`, {
        title: "Remove engine",
        confirmLabel: "Remove",
        danger: true,
    });
    if (!ok) return;
    const result = await fetchAPI(`/engines/${encodeURIComponent(kind)}/${encodeURIComponent(engineId)}`, {
        method: "DELETE",
    });
    if (result.status === "success") loadEngines();
    else showNotification(result.message, "danger");
}

/**
 * Show the /v1 key state (the key itself, the badge, the revoke button).
 * @param {string} key - Current key, "" when the API is open.
 */
function renderApiKey(key) {
    document.getElementById("api-key").value = key;
    const badge = document.getElementById("api-auth-badge");
    badge.textContent = key ? "key required" : "open";
    badge.classList.toggle("ok", Boolean(key));
    badge.classList.toggle("warn", !key);
    document.getElementById("api-key-revoke-btn").hidden = !key;
}

/**
 * Load the runtime settings into the Settings card.
 */
async function loadSettings() {
    const data = await fetchAPI("/settings");
    if (data.error) return;
    document.getElementById("settings-default-args").value = (data.default_args || []).join("\n");
    document.getElementById("settings-idle-timeout").value = data.idle_timeout;
    document.getElementById("settings-max-models").value = data.max_models;
    document.getElementById("settings-load-on-request").checked = data.load_on_request !== false;
    renderApiKey(data.api_key || "");
}

async function saveSettings() {
    const body = {
        default_args: document.getElementById("settings-default-args").value.split("\n"),
        idle_timeout: Number(document.getElementById("settings-idle-timeout").value || 0),
        max_models: Number(document.getElementById("settings-max-models").value || 0),
        load_on_request: document.getElementById("settings-load-on-request").checked,
    };
    const result = await fetchAPI("/settings", { method: "PUT", body: JSON.stringify(body) });
    if (result.status === "success") showNotification("Settings saved — default args apply to the next model start", "success");
    else showNotification(`Error saving settings: ${result.message}`, "danger");
}

async function generateApiKey() {
    if (document.getElementById("api-key").value) {
        const ok = await druids.confirm("Replace the API key? Clients using the old one stop working.", {
            title: "New API key",
            confirmLabel: "Replace",
            danger: true,
        });
        if (!ok) return;
    }
    const result = await fetchAPI("/settings/api-key", { method: "POST" });
    if (result.status === "success") renderApiKey(result.api_key);
}

async function revokeApiKey() {
    const ok = await druids.confirm("Revoke the API key? The API is open to anyone who can reach it.", {
        title: "Revoke API key",
        confirmLabel: "Revoke",
        danger: true,
    });
    if (!ok) return;
    const result = await fetchAPI("/settings/api-key", { method: "DELETE" });
    if (result.status === "success") renderApiKey("");
}

/**
 * Wire the Engine tab: engines, settings, API key and the gateway URLs.
 */
function initEngineTab() {
    document.getElementById("api-openai-url").value = gatewayUrl();
    document.getElementById("api-anthropic-url").value = `${location.origin}${APP_BASE_PATH}`;

    document.getElementById("engine-kind-select").addEventListener("change", loadEngineReleases);
    document.getElementById("engine-build-select").addEventListener("change", (e) => fillVariants(e.detail.value));
    document.getElementById("engine-install-btn").addEventListener("click", installEngine);
    document.getElementById("settings-save-btn").addEventListener("click", saveSettings);
    document.getElementById("api-key-generate-btn").addEventListener("click", generateApiKey);
    document.getElementById("api-key-revoke-btn").addEventListener("click", revokeApiKey);
    loadEngines();
    loadEngineReleases();
    loadSettings();
}
