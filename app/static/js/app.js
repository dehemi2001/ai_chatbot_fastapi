(() => {
    "use strict";

    const STORAGE_KEY = "localai_conversations_v1";
    const THEME_KEY = "localai_theme";
    const THINK_KEY = "localai_thinking_mode";
    const WEB_KEY = "localai_web_search_mode";
    const MAX_STORED_CONVS = 40;

    const state = {
        config: null,
        personasMap: {},
        conversations: [],
        activeConvId: null,
        activePersona: "assistant",
        thinkingEnabled: false,
        supportsThinking: false,
        webSearchEnabled: false,
        supportsWebSearch: false,
        isStreaming: false,
        abortController: null,
        maxChars: 1500,
        maxHistoryMessages: 12,
    };

    const el = {
        sidebar: document.getElementById("sidebar"),
        sidebarBackdrop: document.getElementById("sidebarBackdrop"),
        openSidebarBtn: document.getElementById("openSidebarBtn"),
        closeSidebarBtn: document.getElementById("closeSidebarBtn"),
        newChatBtn: document.getElementById("newChatBtn"),
        clearAllBtn: document.getElementById("clearAllBtn"),
        exportChatBtn: document.getElementById("exportChatBtn"),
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
        webSearchToggleBtn: document.getElementById("webSearchToggleBtn"),
        thinkToggleBtn: document.getElementById("thinkToggleBtn"),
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

    function generateId() {
        if (window.crypto && typeof window.crypto.randomUUID === "function") {
            return window.crypto.randomUUID().replace(/-/g, "");
        }
        return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
    }

    function makeTitleFromMessage(text) {
        const cleaned = text.replace(/[`*_#>~\[\]\(\)]/g, "").replace(/\s+/g, " ").trim();
        if (!cleaned) return "New Chat";
        if (cleaned.length <= 48) return cleaned;
        const cut = cleaned.slice(0, 48);
        const lastSpace = cut.lastIndexOf(" ");
        const trimmed = (lastSpace > 16 ? cut.slice(0, lastSpace) : cut).replace(/[.,;:!?]+$/, "");
        return `${trimmed}...`;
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
                } catch (_) {}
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

    /* ==================== LocalStorage Persistence ==================== */
    function loadStoredConversations() {
        try {
            const raw = localStorage.getItem(STORAGE_KEY);
            if (!raw) return [];
            const parsed = JSON.parse(raw);
            if (!Array.isArray(parsed)) return [];
            return parsed.filter((c) => c && typeof c.id === "string" && Array.isArray(c.messages));
        } catch (_) {
            return [];
        }
    }

    function saveStoredConversations() {
        state.conversations.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
        if (state.conversations.length > MAX_STORED_CONVS) {
            state.conversations = state.conversations.slice(0, MAX_STORED_CONVS);
        }
        try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(state.conversations));
        } catch (_) {
            // If localStorage is full, prune oldest conversation and retry once
            if (state.conversations.length > 1) {
                state.conversations.pop();
                try {
                    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.conversations));
                } catch (__) {
                    showToast("Browser storage is full. Consider clearing old chats.");
                }
            }
        }
    }

    function getActiveConversation() {
        return state.conversations.find((c) => c.id === state.activeConvId) || null;
    }

    /* ==================== Theme & Thinking Mode ==================== */
    function applyTheme(theme) {
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem(THEME_KEY, theme);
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
        applyTheme(localStorage.getItem(THEME_KEY) || "dark");
    }

    function syncToolTogglesUI() {
        el.thinkToggleBtn.classList.toggle("hidden", !state.supportsThinking);
        el.thinkToggleBtn.classList.toggle("active", state.thinkingEnabled);
        el.thinkToggleBtn.setAttribute("aria-pressed", String(state.thinkingEnabled));

        el.webSearchToggleBtn.classList.toggle("hidden", !state.supportsWebSearch);
        el.webSearchToggleBtn.classList.toggle("active", state.webSearchEnabled);
        el.webSearchToggleBtn.setAttribute("aria-pressed", String(state.webSearchEnabled));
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
    async function apiJson(url) {
        const res = await fetch(url);
        if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
        }
        return res.json();
    }

    async function loadConfig() {
        try {
            const cfg = await apiJson("/api/config");
            state.config = cfg;
            state.maxChars = cfg.max_user_message_chars || 1500;
            state.maxHistoryMessages = cfg.max_history_messages || 12;
            state.supportsThinking = Boolean(cfg.supports_thinking);
            state.thinkingEnabled = state.supportsThinking && localStorage.getItem(THINK_KEY) === "true";
            state.supportsWebSearch = Boolean(cfg.web_search_enabled);
            state.webSearchEnabled = state.supportsWebSearch && localStorage.getItem(WEB_KEY) === "true";

            el.messageInput.maxLength = state.maxChars;
            updateCharCounter();
            syncToolTogglesUI();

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
                el.statusCard.className = "status-card status-offline";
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
    function renderConversationList() {
        el.conversationList.innerHTML = "";
        el.clearAllBtn.classList.toggle("hidden", state.conversations.length === 0);

        if (!state.conversations.length) {
            const empty = document.createElement("li");
            empty.className = "empty-conv";
            empty.textContent = "No saved chats yet. Start typing below!";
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

    function openConversation(convId) {
        const conv = state.conversations.find((c) => c.id === convId);
        if (!conv) return;
        state.activeConvId = conv.id;
        el.chatTitle.textContent = conv.title;
        syncPersonaUI(conv.persona || "assistant");
        renderConversationList();
        renderMessages(conv.messages);
        el.exportChatBtn.classList.toggle("hidden", conv.messages.length === 0);
    }

    function startNewDraftChat() {
        if (state.isStreaming) return;
        state.activeConvId = null;
        el.chatTitle.textContent = "New Chat";
        el.messagesList.innerHTML = "";
        el.messagesList.classList.add("hidden");
        el.welcomeState.classList.remove("hidden");
        el.exportChatBtn.classList.add("hidden");
        renderConversationList();
        closeMobileSidebar();
        el.messageInput.focus();
    }

    function renameConversation(conv) {
        const nextTitle = window.prompt("Rename chat:", conv.title);
        if (!nextTitle || !nextTitle.trim() || nextTitle.trim() === conv.title) return;
        conv.title = nextTitle.trim().slice(0, 120);
        conv.updatedAt = Date.now();
        saveStoredConversations();
        if (state.activeConvId === conv.id) {
            el.chatTitle.textContent = conv.title;
        }
        renderConversationList();
    }

    function deleteConversation(convId) {
        state.conversations = state.conversations.filter((c) => c.id !== convId);
        saveStoredConversations();
        if (state.activeConvId === convId) {
            startNewDraftChat();
        } else {
            renderConversationList();
        }
        showToast("Chat deleted from browser");
    }

    function clearAllConversations() {
        if (state.isStreaming) return;
        if (!window.confirm("Delete all saved chats from this browser?")) return;
        state.conversations = [];
        saveStoredConversations();
        startNewDraftChat();
        showToast("All browser chats cleared");
    }

    function exportActiveChatMarkdown() {
        const conv = getActiveConversation();
        if (!conv || !conv.messages.length) return;
        const lines = [`# ${conv.title}\n`];
        conv.messages.forEach((m) => {
            lines.push(`## ${m.role === "user" ? "User" : "LocalAI"}\n`);
            if (m.thinking) {
                lines.push(`<details><summary>Thought Process</summary>\n\n${m.thinking}\n\n</details>\n`);
            }
            lines.push(`${m.content}\n`);
        });
        const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${conv.title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "chat"}.md`;
        a.click();
        URL.revokeObjectURL(url);
    }

    /* ==================== Rendering Messages ==================== */
    function renderMessages(messages) {
        el.messagesList.innerHTML = "";
        if (!messages.length) {
            el.messagesList.classList.add("hidden");
            el.welcomeState.classList.remove("hidden");
            el.exportChatBtn.classList.add("hidden");
            return;
        }
        el.welcomeState.classList.add("hidden");
        el.messagesList.classList.remove("hidden");
        el.exportChatBtn.classList.remove("hidden");

        messages.forEach((msg, idx) => {
            const isLastAssistant = msg.role === "assistant" && idx === messages.length - 1;
            appendMessageRow(msg.role, msg.content, {
                thinking: msg.thinking || "",
                sources: msg.sources || [],
                tokensPerSec: msg.tokensPerSec,
                durationSec: msg.durationSec,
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
            const sourcesDiv = document.createElement("div");
            sourcesDiv.className = "sources-row hidden";
            if (opts.sources && opts.sources.length) {
                renderSourcesRow(sourcesDiv, opts.sources);
            }
            bubble.appendChild(sourcesDiv);

            const thinkDetails = document.createElement("details");
            thinkDetails.className = "thinking-box hidden";
            const thinkSummary = document.createElement("summary");
            thinkSummary.textContent = "Thought Process";
            const thinkBody = document.createElement("div");
            thinkBody.className = "thinking-content";
            thinkDetails.appendChild(thinkSummary);
            thinkDetails.appendChild(thinkBody);

            if (opts.thinking) {
                thinkDetails.classList.remove("hidden");
                thinkBody.textContent = opts.thinking;
            }
            bubble.appendChild(thinkDetails);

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

    function renderSourcesRow(container, sources) {
        container.innerHTML = "";
        if (!sources || !sources.length) {
            container.classList.add("hidden");
            return;
        }
        sources.forEach((src, idx) => {
            const hasUrl = typeof src.url === "string" && /^https?:\/\//i.test(src.url);
            const chip = document.createElement(hasUrl ? "a" : "span");
            chip.className = "source-chip";
            if (hasUrl) {
                chip.href = src.url;
                chip.target = "_blank";
                chip.rel = "noopener noreferrer";
            }
            chip.title = `${src.title}\n${src.snippet || ""}`;
            chip.innerHTML = `<span class="source-index">[${idx + 1}]</span><span class="source-label">${escapeHtml(src.domain || src.title)}</span>`;
            container.appendChild(chip);
        });
        container.classList.remove("hidden");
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
        el.thinkToggleBtn.disabled = streaming;
        el.webSearchToggleBtn.disabled = streaming;
        updateSendDisabled();
    }

    async function streamAssistantResponse(conv, assistantRow) {
        const sourcesDiv = assistantRow.querySelector(".sources-row");
        const thinkDetails = assistantRow.querySelector(".thinking-box");
        const thinkSummary = thinkDetails.querySelector("summary");
        const thinkBody = thinkDetails.querySelector(".thinking-content");
        const contentDiv = assistantRow.querySelector(".markdown-body");
        const metaDiv = assistantRow.querySelector(".message-meta");

        const controller = new AbortController();
        state.abortController = controller;
        setStreamingUI(true);

        let fullThinking = "";
        let fullText = "";
        let collectedSources = [];
        let lastRenderAt = 0;

        const payloadMessages = conv.messages
            .slice(-state.maxHistoryMessages)
            .map((m) => ({ role: m.role, content: m.content }));

        try {
            const response = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    messages: payloadMessages,
                    persona: conv.persona || state.activePersona,
                    thinking: state.thinkingEnabled && state.supportsThinking,
                    web_search: state.webSearchEnabled && state.supportsWebSearch,
                }),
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

                    if (eventName === "status") {
                        const statusMsgEl = contentDiv.querySelector(".status-msg");
                        if (statusMsgEl && payload.message) {
                            statusMsgEl.textContent = payload.message;
                        }
                    } else if (eventName === "sources" && Array.isArray(payload.sources)) {
                        collectedSources = payload.sources;
                        renderSourcesRow(sourcesDiv, collectedSources);
                        scrollToBottom(false);
                    } else if (eventName === "thinking" && payload.content) {
                        fullThinking += payload.content;
                        thinkDetails.classList.remove("hidden");
                        thinkDetails.open = true;
                        thinkSummary.textContent = "Thinking...";
                        thinkBody.textContent = fullThinking;
                        thinkBody.scrollTop = thinkBody.scrollHeight;
                        scrollToBottom(false);
                    } else if (eventName === "token" && payload.content) {
                        if (fullThinking && thinkDetails.open) {
                            thinkDetails.open = false;
                            thinkSummary.textContent = "Thought Process";
                        }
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
            if (fullThinking) {
                thinkDetails.open = false;
                thinkSummary.textContent = "Thought Process";
            }

            if (fullText.trim()) {
                contentDiv.innerHTML = renderMarkdown(fullText);
                enhanceCodeBlocks(contentDiv);
                populateAssistantMeta(metaDiv, fullText, {
                    tokensPerSec: doneStats.tokens_per_sec,
                    durationSec: doneStats.duration_sec,
                    showRegenerate: true,
                });

                conv.messages.push({
                    role: "assistant",
                    content: fullText.trim(),
                    thinking: fullThinking.trim() || undefined,
                    sources: collectedSources.length ? collectedSources : undefined,
                    tokensPerSec: doneStats.tokens_per_sec || null,
                    durationSec: doneStats.duration_sec || null,
                });
                conv.updatedAt = Date.now();
                saveStoredConversations();
                el.exportChatBtn.classList.remove("hidden");
            } else if (fullThinking.trim()) {
                thinkDetails.open = true;
                contentDiv.innerHTML = `<div class="meta-stats">Reached the token limit while reasoning. Expand <strong>Thought Process</strong> above or retry in Fast Mode.</div>`;
            } else {
                contentDiv.innerHTML = `<div class="error-inline">No response was generated.</div>`;
            }
            scrollToBottom(false);
        } catch (err) {
            contentDiv.classList.remove("streaming-cursor");
            if (fullThinking) {
                thinkSummary.textContent = "Thought Process";
            }
            if (err.name === "AbortError") {
                if (fullText.trim()) {
                    contentDiv.innerHTML = renderMarkdown(fullText);
                    enhanceCodeBlocks(contentDiv);
                    populateAssistantMeta(metaDiv, fullText, { showRegenerate: true });
                    conv.messages.push({
                        role: "assistant",
                        content: fullText.trim(),
                        thinking: fullThinking.trim() || undefined,
                    });
                    conv.updatedAt = Date.now();
                    saveStoredConversations();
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
            renderConversationList();
            pollHealth();
            el.messageInput.focus();
        }
    }

    async function sendMessage(rawText) {
        const text = rawText.trim();
        if (!text || state.isStreaming) return;

        let conv = getActiveConversation();
        if (!conv) {
            conv = {
                id: generateId(),
                title: makeTitleFromMessage(text),
                persona: state.activePersona,
                createdAt: Date.now(),
                updatedAt: Date.now(),
                messages: [],
            };
            state.conversations.unshift(conv);
            state.activeConvId = conv.id;
            el.chatTitle.textContent = conv.title;
        } else if (conv.title === "New Chat" && conv.messages.length === 0) {
            conv.title = makeTitleFromMessage(text);
            el.chatTitle.textContent = conv.title;
        }

        conv.messages.push({ role: "user", content: text });
        conv.updatedAt = Date.now();
        saveStoredConversations();
        renderConversationList();

        removeExistingRegenButtons();
        appendMessageRow("user", text);
        const assistantRow = appendMessageRow("assistant", "", { streaming: true });

        el.messageInput.value = "";
        autoResizeTextarea();
        updateCharCounter();

        await streamAssistantResponse(conv, assistantRow);
    }

    async function triggerRegenerate() {
        const conv = getActiveConversation();
        if (!conv || state.isStreaming || !conv.messages.length) return;

        if (conv.messages[conv.messages.length - 1].role === "assistant") {
            conv.messages.pop();
            saveStoredConversations();
        }
        if (!conv.messages.length || conv.messages[conv.messages.length - 1].role !== "user") {
            return;
        }

        const rows = el.messagesList.querySelectorAll(".message-row");
        const lastRow = rows[rows.length - 1];
        if (lastRow && lastRow.classList.contains("assistant")) {
            lastRow.remove();
        }
        removeExistingRegenButtons();
        const assistantRow = appendMessageRow("assistant", "", { streaming: true });
        await streamAssistantResponse(conv, assistantRow);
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
    el.clearAllBtn.addEventListener("click", clearAllConversations);
    el.exportChatBtn.addEventListener("click", exportActiveChatMarkdown);

    el.themeToggleBtn.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme") || "dark";
        applyTheme(current === "dark" ? "light" : "dark");
    });

    el.webSearchToggleBtn.addEventListener("click", () => {
        if (!state.supportsWebSearch || state.isStreaming) return;
        state.webSearchEnabled = !state.webSearchEnabled;
        localStorage.setItem(WEB_KEY, String(state.webSearchEnabled));
        syncToolTogglesUI();
        showToast(state.webSearchEnabled ? "Web Search enabled (live web + Wikipedia grounding)" : "Web Search off (offline local model)");
    });

    el.thinkToggleBtn.addEventListener("click", () => {
        if (!state.supportsThinking || state.isStreaming) return;
        state.thinkingEnabled = !state.thinkingEnabled;
        localStorage.setItem(THINK_KEY, String(state.thinkingEnabled));
        syncToolTogglesUI();
        showToast(state.thinkingEnabled ? "Deep Think enabled (step-by-step reasoning)" : "Fast Mode enabled");
    });

    el.personaSelect.addEventListener("change", () => {
        const nextPersona = el.personaSelect.value;
        syncPersonaUI(nextPersona);
        const conv = getActiveConversation();
        if (conv) {
            conv.persona = nextPersona;
            saveStoredConversations();
        }
        showToast(`Switched mode to ${state.personasMap[nextPersona]?.name || nextPersona}`);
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
            if (card.dataset.web === "true" && state.supportsWebSearch) {
                state.webSearchEnabled = true;
                localStorage.setItem(WEB_KEY, "true");
                syncToolTogglesUI();
            }
            if (card.dataset.think === "true" && state.supportsThinking) {
                state.thinkingEnabled = true;
                localStorage.setItem(THINK_KEY, "true");
                syncToolTogglesUI();
            }
            const prompt = card.dataset.prompt;
            if (prompt) sendMessage(prompt);
        });
    });

    /* ==================== Boot ==================== */
    async function boot() {
        initTheme();
        state.conversations = loadStoredConversations();
        renderConversationList();
        await Promise.all([loadConfig(), pollHealth()]);
        setInterval(pollHealth, 15000);
        el.messageInput.focus();
    }

    boot();
})();
