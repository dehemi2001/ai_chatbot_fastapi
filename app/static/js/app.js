(() => {
    "use strict";

    const state = {
        config: null,
        personasMap: {},
        conversations: [],
        activeConvId: null,
        activePersona: "assistant",
        isStreaming: false,
        abortController: null,
        maxChars: 1500,
    };

    const el = {
        sidebar: document.getElementById("sidebar"),
        sidebarBackdrop: document.getElementById("sidebarBackdrop"),
        openSidebarBtn: document.getElementById("openSidebarBtn"),
        closeSidebarBtn: document.getElementById("closeSidebarBtn"),
        newChatBtn: document.getElementById("newChatBtn"),
        personaSelect: document.getElementById("personaSelect"),
        personaDesc: document.getElementById("personaDesc"),
        activePersonaBadge: document.getElementById("activePersonaBadge"),
        conversationList: document.getElementById("conversationList"),
        chatTitle: document.getElementById("chatTitle"),
        statusCard: document.getElementById("statusCard"),
        statusText: document.getElementById("statusText"),
        statusModel: document.getElementById("statusModel"),
        setupBanner: document.getElementById("setupBanner"),
        setupBannerText: document.getElementById("setupBannerText"),
        messagesViewport: document.getElementById("messagesViewport"),
        welcomeState: document.getElementById("welcomeState"),
        messagesList: document.getElementById("messagesList"),
        chatForm: document.getElementById("chatForm"),
        messageInput: document.getElementById("messageInput"),
        charCounter: document.getElementById("charCounter"),
        sendBtn: document.getElementById("sendBtn"),
        stopBtn: document.getElementById("stopBtn"),
        themeToggleBtn: document.getElementById("themeToggleBtn"),
        sunIcon: document.getElementById("sunIcon"),
        moonIcon: document.getElementById("moonIcon"),
        hljsTheme: document.getElementById("hljs-theme"),
        toast: document.getElementById("toast"),
    };

    let toastTimer = null;

    function showToast(message) {
        el.toast.textContent = message;
        el.toast.classList.remove("hidden");
        clearTimeout(toastTimer);
        toastTimer = setTimeout(() => el.toast.classList.add("hidden"), 3000);
    }

    function escapeHtml(str) {
        return str
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function renderMarkdown(rawText) {
        if (!rawText) return "";
        if (window.marked && window.DOMPurify) {
            const html = window.marked.parse(rawText, {
                breaks: true,
                gfm: true,
            });
            return window.DOMPurify.sanitize(html);
        }
        return `<p>${escapeHtml(rawText).replace(/\n/g, "<br>")}</p>`;
    }

    function enhanceCodeBlocks(container) {
        const pres = container.querySelectorAll("pre");
        pres.forEach((pre) => {
            if (pre.parentElement && pre.parentElement.classList.contains("code-block-wrap")) {
                return;
            }
            const codeEl = pre.querySelector("code");
            const langMatch = codeEl ? codeEl.className.match(/language-([\w-]+)/) : null;
            const lang = langMatch ? langMatch[1] : "code";

            if (codeEl && window.hljs) {
                try {
                    window.hljs.highlightElement(codeEl);
                } catch (_) {
                    // ignore unknown language errors
                }
            }

            const wrapper = document.createElement("div");
            wrapper.className = "code-block-wrap";

            const header = document.createElement("div");
            header.className = "code-block-header";
            header.innerHTML = `<span>${escapeHtml(lang)}</span>`;

            const copyBtn = document.createElement("button");
            copyBtn.type = "button";
            copyBtn.className = "copy-code-btn";
            copyBtn.textContent = "Copy";
            copyBtn.addEventListener("click", async () => {
                const text = codeEl ? codeEl.textContent : pre.textContent;
                await copyToClipboard(text || "");
                copyBtn.textContent = "Copied!";
                setTimeout(() => (copyBtn.textContent = "Copy"), 1600);
            });

            header.appendChild(copyBtn);
            pre.parentNode.insertBefore(wrapper, pre);
            wrapper.appendChild(header);
            wrapper.appendChild(pre);
        });
    }

    async function copyToClipboard(text) {
        try {
            await navigator.clipboard.writeText(text);
            return true;
        } catch (_) {
            const ta = document.createElement("textarea");
            ta.value = text;
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            ta.remove();
            return true;
        }
    }

    function scrollToBottom(force = false) {
        const vp = el.messagesViewport;
        const nearBottom = vp.scrollHeight - vp.scrollTop - vp.clientHeight < 140;
        if (force || nearBottom) {
            vp.scrollTop = vp.scrollHeight;
        }
    }

    /* ==================== Theme ==================== */
    function applyTheme(theme) {
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem("localai_theme", theme);
        const isDark = theme === "dark";
        el.sunIcon.classList.toggle("hidden", !isDark);
        el.moonIcon.classList.toggle("hidden", isDark);
        if (el.hljsTheme) {
            el.hljsTheme.href = isDark
                ? "https://cdn.jsdelivr.net/npm/highlight.js@11.11.1/styles/github-dark.min.css"
                : "https://cdn.jsdelivr.net/npm/highlight.js@11.11.1/styles/github.min.css";
        }
    }

    function initTheme() {
        const saved = localStorage.getItem("localai_theme") || "dark";
        applyTheme(saved);
    }

    /* ==================== Sidebar ==================== */
    function isMobile() {
        return window.innerWidth <= 820;
    }

    function toggleSidebar() {
        if (isMobile()) {
            const open = el.sidebar.classList.toggle("open");
            el.sidebarBackdrop.classList.toggle("open", open);
        } else {
            el.sidebar.classList.toggle("collapsed");
        }
    }

    function closeMobileSidebar() {
        el.sidebar.classList.remove("open");
        el.sidebarBackdrop.classList.remove("open");
    }

    /* ==================== API Helpers ==================== */
    async function apiJson(url, options = {}) {
        const res = await fetch(url, {
            headers: { "Content-Type": "application/json", ...(options.headers || {}) },
            ...options,
        });
        if (!res.ok) {
            let detail = `HTTP ${res.status}`;
            try {
                const err = await res.json();
                detail = err.detail || detail;
            } catch (_) {}
            throw new Error(detail);
        }
        if (res.status === 204) return null;
        return res.json();
    }

    async function loadConfig() {
        try {
            const cfg = await apiJson("/api/config");
            state.config = cfg;
            state.maxChars = cfg.max_user_message_chars || 1500;
            el.messageInput.maxLength = state.maxChars;
            updateCharCounter();

            el.personaSelect.innerHTML = "";
            cfg.personas.forEach((p) => {
                state.personasMap[p.id] = p;
                const opt = document.createElement("option");
                opt.value = p.id;
                opt.textContent = p.name;
                el.personaSelect.appendChild(opt);
            });
            syncPersonaUI(state.activePersona);
        } catch (err) {
            console.error("Failed to load config:", err);
        }
    }

    async function pollHealth() {
        try {
            const h = await apiJson("/api/health");
            el.statusModel.textContent = h.model_name;
            el.statusCard.className = "status-card";

            if (h.llm_ready) {
                el.statusCard.classList.add("status-ok");
                el.statusText.textContent =
                    h.active_generations > 0
                        ? `Generating (${h.queued_generations} queued)`
                        : "Local LLM Ready";
                el.setupBanner.classList.add("hidden");
            } else if (h.llm_status === "loading") {
                el.statusCard.classList.add("status-loading");
                el.statusText.textContent = "Loading model into RAM...";
                el.setupBannerText.textContent = h.llm_detail;
                el.setupBanner.classList.remove("hidden");
            } else {
                el.statusCard.classList.add("status-offline");
                el.statusText.textContent =
                    h.llm_status === "setup_required" ? "Runtime Setup Needed" : "LLM Engine Offline";
                el.setupBannerText.textContent = h.llm_detail;
                el.setupBanner.classList.remove("hidden");
            }
        } catch (_) {
            el.statusCard.className = "status-card status-offline";
            el.statusText.textContent = "Backend unreachable";
        }
    }

    function syncPersonaUI(personaId) {
        state.activePersona = personaId;
        el.personaSelect.value = personaId;
        const p = state.personasMap[personaId];
        if (p) {
            el.personaDesc.textContent = p.description;
            el.activePersonaBadge.textContent = p.name;
        }
    }

    /* ==================== Conversations ==================== */
    async function loadConversations() {
        try {
            state.conversations = await apiJson("/api/conversations");
            renderConversationList();
        } catch (err) {
            console.error("Failed to load conversations:", err);
        }
    }

    function renderConversationList() {
        el.conversationList.innerHTML = "";
        if (!state.conversations.length) {
            const empty = document.createElement("li");
            empty.className = "empty-conv";
            empty.textContent = "No chats yet. Start typing below!";
            el.conversationList.appendChild(empty);
            return;
        }

        state.conversations.forEach((conv) => {
            const li = document.createElement("li");
            li.className = `conv-item${conv.id === state.activeConvId ? " active" : ""}`;
            li.dataset.id = conv.id;

            const titleSpan = document.createElement("span");
            titleSpan.className = "conv-title";
            titleSpan.textContent = conv.title;
            titleSpan.title = conv.title;

            const actions = document.createElement("div");
            actions.className = "conv-actions";

            const renameBtn = document.createElement("button");
            renameBtn.type = "button";
            renameBtn.className = "conv-action-btn";
            renameBtn.title = "Rename chat";
            renameBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>`;
            renameBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                renameConversation(conv);
            });

            const deleteBtn = document.createElement("button");
            deleteBtn.type = "button";
            deleteBtn.className = "conv-action-btn delete";
            deleteBtn.title = "Delete chat";
            deleteBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg>`;
            deleteBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                deleteConversation(conv.id);
            });

            actions.appendChild(renameBtn);
            actions.appendChild(deleteBtn);
            li.appendChild(titleSpan);
            li.appendChild(actions);

            li.addEventListener("click", () => {
                if (!state.isStreaming) {
                    openConversation(conv.id);
                    closeMobileSidebar();
                }
            });

            el.conversationList.appendChild(li);
        });
    }

    async function openConversation(convId) {
        try {
            const detail = await apiJson(`/api/conversations/${convId}`);
            state.activeConvId = detail.id;
            el.chatTitle.textContent = detail.title;
            syncPersonaUI(detail.persona);
            renderConversationList();
            renderMessages(detail.messages);
        } catch (err) {
            showToast(err.message);
        }
    }

    function startNewDraftChat() {
        if (state.isStreaming) return;
        state.activeConvId = null;
        el.chatTitle.textContent = "New Chat";
        el.messagesList.innerHTML = "";
        el.messagesList.classList.add("hidden");
        el.welcomeState.classList.remove("hidden");
        renderConversationList();
        closeMobileSidebar();
        el.messageInput.focus();
    }

    async function renameConversation(conv) {
        const nextTitle = window.prompt("Rename chat:", conv.title);
        if (!nextTitle || !nextTitle.trim() || nextTitle.trim() === conv.title) return;
        try {
            const updated = await apiJson(`/api/conversations/${conv.id}`, {
                method: "PATCH",
                body: JSON.stringify({ title: nextTitle.trim() }),
            });
            conv.title = updated.title;
            if (state.activeConvId === conv.id) {
                el.chatTitle.textContent = updated.title;
            }
            renderConversationList();
        } catch (err) {
            showToast(err.message);
        }
    }

    async function deleteConversation(convId) {
        try {
            await apiJson(`/api/conversations/${convId}`, { method: "DELETE" });
            state.conversations = state.conversations.filter((c) => c.id !== convId);
            if (state.activeConvId === convId) {
                startNewDraftChat();
            } else {
                renderConversationList();
            }
            showToast("Conversation deleted");
        } catch (err) {
            showToast(err.message);
        }
    }

    /* ==================== Rendering Messages ==================== */
    function renderMessages(messages) {
        el.messagesList.innerHTML = "";
        if (!messages.length) {
            el.messagesList.classList.add("hidden");
            el.welcomeState.classList.remove("hidden");
            return;
        }
        el.welcomeState.classList.add("hidden");
        el.messagesList.classList.remove("hidden");

        messages.forEach((msg, idx) => {
            const isLastAssistant = msg.role === "assistant" && idx === messages.length - 1;
            appendMessageRow(msg.role, msg.content, {
                tokensPerSec: msg.tokens_per_sec,
                durationSec: msg.duration_sec,
                showRegenerate: isLastAssistant,
            });
        });
        scrollToBottom(true);
    }

    function appendMessageRow(role, content, opts = {}) {
        el.welcomeState.classList.add("hidden");
        el.messagesList.classList.remove("hidden");

        const row = document.createElement("div");
        row.className = `message-row ${role}`;

        if (role === "assistant") {
            const avatar = document.createElement("div");
            avatar.className = "avatar";
            avatar.textContent = "AI";
            row.appendChild(avatar);
        }

        const bubble = document.createElement("div");
        bubble.className = "message-bubble";

        if (role === "user") {
            bubble.textContent = content;
        } else {
            const contentDiv = document.createElement("div");
            contentDiv.className = "markdown-body";
            if (opts.streaming) {
                contentDiv.innerHTML = `<div class="streaming-status"><span class="typing-dots"><span></span><span></span><span></span></span><span class="status-msg">Connecting to local model...</span></div>`;
            } else {
                contentDiv.innerHTML = renderMarkdown(content);
                enhanceCodeBlocks(contentDiv);
            }
            bubble.appendChild(contentDiv);

            const metaDiv = document.createElement("div");
            metaDiv.className = "message-meta";
            if (!opts.streaming && content) {
                populateAssistantMeta(metaDiv, content, opts);
            }
            bubble.appendChild(metaDiv);
        }

        row.appendChild(bubble);
        el.messagesList.appendChild(row);
        scrollToBottom(true);
        return row;
    }

    function populateAssistantMeta(metaDiv, rawContent, opts = {}) {
        metaDiv.innerHTML = "";

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "meta-btn";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", async () => {
            await copyToClipboard(rawContent);
            copyBtn.textContent = "Copied!";
            setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
        });
        metaDiv.appendChild(copyBtn);

        if (opts.showRegenerate) {
            const regenBtn = document.createElement("button");
            regenBtn.type = "button";
            regenBtn.className = "meta-btn regen-btn";
            regenBtn.textContent = "Regenerate";
            regenBtn.addEventListener("click", () => {
                if (!state.isStreaming && state.activeConvId) {
                    triggerRegenerate();
                }
            });
            metaDiv.appendChild(regenBtn);
        }

        if (opts.tokensPerSec || opts.durationSec) {
            const stats = document.createElement("span");
            stats.className = "meta-stats";
            const parts = [];
            if (opts.tokensPerSec) parts.push(`${opts.tokensPerSec} tok/s`);
            if (opts.durationSec) parts.push(`${opts.durationSec}s`);
            stats.textContent = parts.join(" · ");
            metaDiv.appendChild(stats);
        }
    }

    function removeExistingRegenButtons() {
        el.messagesList.querySelectorAll(".regen-btn").forEach((btn) => btn.remove());
    }

    /* ==================== SSE Streaming ==================== */
    function setStreamingUI(streaming) {
        state.isStreaming = streaming;
        el.stopBtn.classList.toggle("hidden", !streaming);
        el.sendBtn.classList.toggle("hidden", streaming);
        el.personaSelect.disabled = streaming;
        updateSendDisabled();
    }

    async function consumeSseStream(url, bodyObj, assistantRow) {
        const contentDiv = assistantRow.querySelector(".markdown-body");
        const metaDiv = assistantRow.querySelector(".message-meta");
        const controller = new AbortController();
        state.abortController = controller;
        setStreamingUI(true);

        let fullText = "";
        let lastRenderAt = 0;

        try {
            const response = await fetch(url, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: bodyObj ? JSON.stringify(bodyObj) : null,
                signal: controller.signal,
            });

            if (!response.ok) {
                let errMsg = `Request failed (${response.status})`;
                try {
                    const errJson = await response.json();
                    errMsg = errJson.detail || errMsg;
                } catch (_) {}
                throw new Error(errMsg);
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder("utf-8");
            let buffer = "";
            let doneStats = {};

            while (true) {
                const { value, done } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const blocks = buffer.split("\n\n");
                buffer = blocks.pop() || "";

                for (const block of blocks) {
                    let eventName = "message";
                    const dataLines = [];
                    for (const line of block.split("\n")) {
                        if (line.startsWith("event:")) {
                            eventName = line.slice(6).trim();
                        } else if (line.startsWith("data:")) {
                            dataLines.push(line.slice(5).trim());
                        }
                    }
                    if (!dataLines.length) continue;

                    let payload;
                    try {
                        payload = JSON.parse(dataLines.join("\n"));
                    } catch (_) {
                        continue;
                    }

                    if (eventName === "meta" && payload.title) {
                        el.chatTitle.textContent = payload.title;
                        loadConversations();
                    } else if (eventName === "status") {
                        const statusMsgEl = contentDiv.querySelector(".status-msg");
                        if (statusMsgEl && payload.message) {
                            statusMsgEl.textContent = payload.message;
                        }
                    } else if (eventName === "token" && payload.content) {
                        fullText += payload.content;
                        const now = performance.now();
                        if (now - lastRenderAt > 40) {
                            contentDiv.classList.add("streaming-cursor");
                            contentDiv.innerHTML = renderMarkdown(fullText);
                            lastRenderAt = now;
                            scrollToBottom(false);
                        }
                    } else if (eventName === "done") {
                        doneStats = payload;
                    } else if (eventName === "error") {
                        throw new Error(payload.message || "Generation failed.");
                    }
                }
            }

            contentDiv.classList.remove("streaming-cursor");
            if (fullText.trim()) {
                contentDiv.innerHTML = renderMarkdown(fullText);
                enhanceCodeBlocks(contentDiv);
                populateAssistantMeta(metaDiv, fullText, {
                    tokensPerSec: doneStats.tokens_per_sec,
                    durationSec: doneStats.duration_sec,
                    showRegenerate: true,
                });
            } else {
                contentDiv.innerHTML = `<div class="error-inline">No response was generated.</div>`;
            }
            scrollToBottom(false);
        } catch (err) {
            contentDiv.classList.remove("streaming-cursor");
            if (err.name === "AbortError") {
                if (fullText.trim()) {
                    contentDiv.innerHTML = renderMarkdown(fullText);
                    enhanceCodeBlocks(contentDiv);
                    populateAssistantMeta(metaDiv, fullText, { showRegenerate: true });
                } else {
                    contentDiv.innerHTML = `<div class="meta-stats">Generation stopped.</div>`;
                }
                showToast("Generation stopped");
            } else {
                contentDiv.innerHTML = `<div class="error-inline">${escapeHtml(err.message)}</div>`;
                showToast(err.message);
            }
        } finally {
            state.abortController = null;
            setStreamingUI(false);
            loadConversations();
            pollHealth();
            el.messageInput.focus();
        }
    }

    async function sendMessage(rawText) {
        const text = rawText.trim();
        if (!text || state.isStreaming) return;

        try {
            if (!state.activeConvId) {
                const created = await apiJson("/api/conversations", {
                    method: "POST",
                    body: JSON.stringify({ persona: state.activePersona }),
                });
                state.activeConvId = created.id;
                state.conversations.unshift(created);
                renderConversationList();
            }

            removeExistingRegenButtons();
            appendMessageRow("user", text);
            const assistantRow = appendMessageRow("assistant", "", { streaming: true });

            el.messageInput.value = "";
            autoResizeTextarea();
            updateCharCounter();

            await consumeSseStream(
                `/api/conversations/${state.activeConvId}/chat`,
                { message: text },
                assistantRow
            );
        } catch (err) {
            showToast(err.message);
            setStreamingUI(false);
        }
    }

    async function triggerRegenerate() {
        if (!state.activeConvId || state.isStreaming) return;
        const rows = el.messagesList.querySelectorAll(".message-row");
        const lastRow = rows[rows.length - 1];
        if (lastRow && lastRow.classList.contains("assistant")) {
            lastRow.remove();
        }
        removeExistingRegenButtons();
        const assistantRow = appendMessageRow("assistant", "", { streaming: true });
        await consumeSseStream(
            `/api/conversations/${state.activeConvId}/regenerate`,
            null,
            assistantRow
        );
    }

    /* ==================== Input Helpers ==================== */
    function autoResizeTextarea() {
        el.messageInput.style.height = "auto";
        el.messageInput.style.height = `${Math.min(el.messageInput.scrollHeight, 180)}px`;
    }

    function updateCharCounter() {
        const len = el.messageInput.value.length;
        el.charCounter.textContent = `${len} / ${state.maxChars}`;
        updateSendDisabled();
    }

    function updateSendDisabled() {
        el.sendBtn.disabled = state.isStreaming || !el.messageInput.value.trim();
    }

    /* ==================== Event Listeners ==================== */
    el.openSidebarBtn.addEventListener("click", toggleSidebar);
    el.closeSidebarBtn.addEventListener("click", closeMobileSidebar);
    el.sidebarBackdrop.addEventListener("click", closeMobileSidebar);
    el.newChatBtn.addEventListener("click", startNewDraftChat);

    el.themeToggleBtn.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme") || "dark";
        applyTheme(current === "dark" ? "light" : "dark");
    });

    el.personaSelect.addEventListener("change", async () => {
        const nextPersona = el.personaSelect.value;
        syncPersonaUI(nextPersona);
        if (state.activeConvId) {
            try {
                await apiJson(`/api/conversations/${state.activeConvId}`, {
                    method: "PATCH",
                    body: JSON.stringify({ persona: nextPersona }),
                });
                showToast(`Switched mode to ${state.personasMap[nextPersona]?.name || nextPersona}`);
            } catch (err) {
                showToast(err.message);
            }
        }
    });

    el.messageInput.addEventListener("input", () => {
        autoResizeTextarea();
        updateCharCounter();
    });

    el.messageInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            if (!el.sendBtn.disabled) {
                sendMessage(el.messageInput.value);
            }
        }
    });

    el.chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        sendMessage(el.messageInput.value);
    });

    el.stopBtn.addEventListener("click", () => {
        if (state.abortController) {
            state.abortController.abort();
        }
    });

    document.querySelectorAll(".starter-card").forEach((card) => {
        card.addEventListener("click", () => {
            const prompt = card.dataset.prompt;
            if (prompt) sendMessage(prompt);
        });
    });

    /* ==================== Boot ==================== */
    async function boot() {
        initTheme();
        await Promise.all([loadConfig(), loadConversations(), pollHealth()]);
        setInterval(pollHealth, 15000);
        el.messageInput.focus();
    }

    boot();
})();
