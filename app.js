(() => {
  "use strict";

  const colorSchemeMedia = window.matchMedia ? window.matchMedia("(prefers-color-scheme: light)") : null;
  const emptyState = { documents: [], conversations: [], activeConversationId: null, favoriteLibrary: false, theme: "system", compact: false };

  function resolvedTheme(preference = state.theme) {
    if (preference === "light" || preference === "dark") return preference;
    return colorSchemeMedia && colorSchemeMedia.matches ? "light" : "dark";
  }

  function applyTheme(preference = state.theme) {
    const active = resolvedTheme(preference);
    document.documentElement.dataset.theme = active;
    document.body.classList.toggle("light-theme", active === "light");
    document.body.classList.toggle("dark-theme", active === "dark");
    const button = $("#themeToggle");
    if (button) button.setAttribute("aria-label", `Switch to ${active === "dark" ? "light" : "dark"} mode`);
    return active;
  }
  const MAX_ACCOUNT_DOCUMENTS = 50;
  const MAX_ACCOUNT_DOCUMENT_TEXT_BYTES = 512 * 1024;
  let state = structuredCopy(emptyState);
  let persistenceQueue = Promise.resolve();
  let sqliteAvailable = false;
  let authGeneration = 0;
  let workspaceEventsBound = false;
  let currentUser = null;
  let activeFilter = "all";
  let searchSelection = 0;
  let holdTimer = null;
  let holdActive = false;
  let pendingAction = null;
  let pdfPasswordDialogResolve = null;
  let decodeTimer = null;
  let swipeStart = null;

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const esc = (value) => String(value).replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
  const makeId = () => `sp-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

  function normalizeState(saved) {
    if (!saved || typeof saved !== "object") return structuredCopy(emptyState);
    return {
      ...structuredCopy(emptyState),
      ...saved,
      documents: Array.isArray(saved.documents) ? saved.documents : [],
      conversations: Array.isArray(saved.conversations) ? saved.conversations : [],
    };
  }

  async function loadState() {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error(`Could not load your account library (HTTP ${response.status}).`);
    sqliteAvailable = true;
    return normalizeState(await response.json());
  }

  function structuredCopy(value) {
    return JSON.parse(JSON.stringify(value));
  }

  function saveState() {
    const snapshot = JSON.stringify(state);
    if (!sqliteAvailable || !currentUser) {
      toast("Your account is not connected. Sign in again before making changes.", "error");
      return false;
    }
    const generation = authGeneration;
    persistenceQueue = persistenceQueue
      .catch(() => {})
      .then(async () => {
        if (generation !== authGeneration) return;
        const response = await fetch("/api/state", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: snapshot,
        });
        if (response.status === 401) {
          requireSignIn();
          return;
        }
        if (!response.ok) throw new Error(`Account database returned HTTP ${response.status}`);
        if (generation !== authGeneration) return;
      })
      .catch((error) => {
        console.error("Could not save Stillpoint data to the account database.", error);
        toast(error.message || "Could not save your library. Please retry.", "error");
      });
    updateStorageMeter();
    return true;
  }

  function formatDate(timestamp) {
    const date = new Date(timestamp);
    if (Number.isNaN(date.getTime())) return "Just now";
    const elapsed = Date.now() - date.getTime();
    if (elapsed < 60_000) return "Just now";
    if (elapsed < 3_600_000) return `${Math.floor(elapsed / 60_000)}m ago`;
    if (elapsed < 86_400_000) return `${Math.floor(elapsed / 3_600_000)}h ago`;
    return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  }

  function fileType(name) {
    const ext = name.split(".").pop().toLowerCase();
    return ext === "pdf" ? "PDF" : ext === "csv" ? "CSV" : ext === "md" || ext === "markdown" ? "MD" : "TXT";
  }

  function excerpt(text, max = 115) {
    const normalized = text.replace(/\s+/g, " ").trim();
    return normalized.length > max ? `${normalized.slice(0, max).trimEnd()}…` : normalized;
  }

  function toast(message, type = "success") {
    const item = document.createElement("div");
    item.className = `toast ${type}`;
    item.innerHTML = `<span class="toast-mark">${type === "error" ? "!" : "✓"}</span><span class="toast-text">${esc(message)}</span><button class="toast-close" aria-label="Dismiss notification">×</button>`;
    $("#toastStack").append(item);
    const dismiss = () => {
      if (!item.isConnected) return;
      item.classList.add("out");
      window.setTimeout(() => item.remove(), 320);
    };
    $(".toast-close", item).addEventListener("click", dismiss);
    window.setTimeout(dismiss, 4200);
  }

  function updateStorageMeter() {
    const approximateBytes = new Blob([JSON.stringify(state)]).size;
    const percent = Math.max(3, Math.min(100, approximateBytes / (4 * 1024 * 1024) * 100));
    $("#storageMeter").style.width = `${percent}%`;
    const size = approximateBytes < 1024 ? `${approximateBytes} B` : `${(approximateBytes / 1024).toFixed(1)} KB`;
    $("#storageSummary").textContent = `${state.documents.length} ${state.documents.length === 1 ? "document" : "documents"} · ${size}`;
  }

  function addCheckmark() {
    return `<span class="source-check checked" aria-label="Stored in your account"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="m4 10 4 4 8-8" /></svg></span>`;
  }

  function renderSources() {
    const docs = state.documents.slice().sort((a, b) => b.addedAt - a.addedAt);
    const sourceScope = $("#sourceScope");
    const previousSource = sourceScope.value;
    sourceScope.replaceChildren(new Option("All sources", ""));
    docs.forEach((doc) => sourceScope.add(new Option(doc.name, doc.id || doc.name)));
    sourceScope.value = docs.some((doc) => (doc.id || doc.name) === previousSource)
      ? previousSource
      : "";
    $("#navDocCount").textContent = docs.length;
    $("#allFilterCount").textContent = docs.length;
    $("#odometer").dataset.value = docs.length;
    $("#recentSourceCount").textContent = docs.length ? `${docs.length} ${docs.length === 1 ? "source" : "sources"} in your space` : "Nothing added yet";
    $("#sourceMeta").textContent = docs.length ? `${docs.length} ${docs.length === 1 ? "source" : "sources"} ready to search` : "Your library is ready when you are";
    $("#librarySummary").textContent = `${docs.length} ${docs.length === 1 ? "source" : "sources"} in your private library`;
    const odometer = $("#odometer");
    odometer.classList.add("turn");
    window.setTimeout(() => {
      odometer.textContent = docs.length;
      odometer.classList.remove("turn");
    }, 140);

    const recent = docs.slice(0, 3);
    $("#sourceList").innerHTML = recent.length ? recent.map((doc) => sourceRow(doc)).join("") : `<div class="empty-sources"><div class="empty-file-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3.5h8l4 4v13H6zM14 4v4h4M9 13h6m-6 3h4" /></svg></div><strong>Your library is a blank page</strong><span>Add a text or Markdown file to get started.</span><button class="subtle-button" id="emptyAddButton">Choose a file <span>↗</span></button></div>`;
    renderLibrary();
    renderThreads();
    renderActivity();
    updateStorageMeter();
    updateSourceScopeMeta();
    bindSourceActions();
    bindEmptyAdd();
  }

  function updateSourceScopeMeta() {
    const sourceId = $("#sourceScope").value;
    const selected = state.documents.find(
      (doc) => (doc.id || doc.name) === sourceId,
    );
    $("#sourceMeta").textContent = selected
      ? `Searching in ${selected.name}`
      : state.documents.length
        ? `${state.documents.length} ${state.documents.length === 1 ? "source" : "sources"} ready to search`
        : "Your library is ready when you are";
  }

  function sourceRow(doc) {
    return `<div class="source-row" data-id="${esc(doc.id)}" tabindex="0" draggable="true">
      <span class="file-type-icon">${esc(fileType(doc.name))}</span>
      <span class="source-info"><strong title="${esc(doc.name)}">${esc(doc.name)}</strong><small>${formatBytes(doc.size)} · ${formatDate(doc.addedAt)}</small></span>
      ${addCheckmark()}
      <span class="source-actions"><button data-action="favorite" aria-label="${doc.favorite ? "Remove favorite" : "Add favorite"}">${doc.favorite ? "♥" : "♡"}</button><button data-action="delete" aria-label="Delete source">×</button></span>
    </div>`;
  }

  function formatBytes(bytes) {
    if (!bytes) return "Text note";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  }

  function renderLibrary() {
    const query = $("#librarySearch").value.trim().toLowerCase();
    const cards = state.documents.filter((doc) => {
      const matchesQuery = !query || `${doc.name} ${doc.text}`.toLowerCase().includes(query);
      const matchesFilter = activeFilter === "all" || (activeFilter === "favorite" && doc.favorite) || (activeFilter === "recent" && Date.now() - doc.addedAt < 7 * 86400_000);
      return matchesQuery && matchesFilter;
    }).sort((a, b) => b.addedAt - a.addedAt);
    const grid = $("#libraryGrid");
    grid.classList.toggle("compact", state.compact);
    if (!cards.length) {
      const message = state.documents.length ? "No sources match that view." : "Your library is a blank page.";
      const detail = state.documents.length ? "Try another search or filter." : "Add a TXT, CSV, Markdown, or PDF file to your private account library.";
      grid.innerHTML = `<div class="library-empty"><div class="empty-file-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3.5h8l4 4v13H6zM14 4v4h4M9 13h6" /></svg></div><strong>${message}</strong><span>${detail}</span>${state.documents.length ? "" : `<button class="subtle-button" id="libraryEmptyAdd">Choose a file <span>↗</span></button>`}</div>`;
      $("#libraryEmptyAdd")?.addEventListener("click", chooseFiles);
      return;
    }
    grid.innerHTML = cards.map((doc) => `<article class="document-card${state.compact ? " compact" : ""}" data-id="${esc(doc.id)}" draggable="true" tabindex="0">
      <div class="document-card-head"><span class="doc-icon-large ${fileType(doc.name).toLowerCase()}">${esc(fileType(doc.name))}</span><span class="doc-actions">
        <button class="doc-action favorite${doc.favorite ? " active" : ""}" data-action="favorite" title="${doc.favorite ? "Unfavorite" : "Favorite"}" aria-label="${doc.favorite ? "Unfavorite" : "Favorite"}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20.8 8.7c0 5-8.8 10-8.8 10s-8.8-5-8.8-10a4.7 4.7 0 0 1 8.8-2.2 4.7 4.7 0 0 1 8.8 2.2Z" /></svg></button>
        <button class="doc-action" data-action="menu" title="More actions" aria-label="More source actions"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="5" cy="12" r="1" /><circle cx="12" cy="12" r="1" /><circle cx="19" cy="12" r="1" /></svg></button>
      </span></div>
      <h3 class="doc-title" title="${esc(doc.name)}">${esc(doc.name)}</h3>
      <p class="doc-description">${esc(excerpt(doc.text, 84) || "No readable text in this source.")}</p>
      <div class="doc-meta"><span>${formatBytes(doc.size)} · ${formatDate(doc.addedAt)}</span><span class="doc-check">${addCheckmark()} Local</span></div>
    </article>`).join("");
    bindDocumentActions();
  }

  function updateFilterIndicator() {
    const container = $("#filterPills");
    const active = $(".filter-pill.active", container);
    if (!active) return;
    const containerRect = container.getBoundingClientRect();
    const activeRect = active.getBoundingClientRect();
    container.style.setProperty("--pill-left", `${activeRect.left - containerRect.left - container.clientLeft}px`);
    container.style.setProperty("--pill-width", `${activeRect.width}px`);
  }

  function bindDocumentActions() {
    $$(".document-card").forEach((card) => {
      card.addEventListener("pointermove", (event) => {
        if (event.pointerType === "touch" || card.classList.contains("dragging")) return;
        const rect = card.getBoundingClientRect();
        const x = (event.clientX - rect.left) / rect.width - .5;
        const y = (event.clientY - rect.top) / rect.height - .5;
        card.style.transform = `perspective(850px) rotateY(${x * 4}deg) rotateX(${-y * 3.5}deg) translateY(-2px)`;
      });
      card.addEventListener("pointerleave", () => { card.style.transform = ""; });
      card.addEventListener("dragstart", (event) => { card.classList.add("dragging"); event.dataTransfer.setData("text/plain", card.dataset.id); });
      card.addEventListener("dragend", () => card.classList.remove("dragging"));
      card.addEventListener("click", (event) => {
        const action = event.target.closest("[data-action]");
        if (!action) return;
        const doc = state.documents.find((item) => item.id === card.dataset.id);
        if (!doc) return;
        if (action.dataset.action === "favorite") toggleFavorite(doc);
        else openContextMenu(event, doc);
      });
      card.addEventListener("contextmenu", (event) => {
        event.preventDefault();
        const doc = state.documents.find((item) => item.id === card.dataset.id);
        if (doc) openContextMenu(event, doc);
      });
    });
  }

  function bindSourceActions() {
    $$(".source-row").forEach((row) => {
      row.addEventListener("click", (event) => {
        const action = event.target.closest("[data-action]");
        if (!action) return;
        const doc = state.documents.find((item) => item.id === row.dataset.id);
        if (!doc) return;
        if (action.dataset.action === "favorite") toggleFavorite(doc);
        if (action.dataset.action === "delete") deleteDocument(doc.id);
      });
      row.addEventListener("pointerdown", (event) => { if (event.pointerType === "touch") swipeStart = { x: event.clientX, y: event.clientY, id: row.dataset.id }; });
      row.addEventListener("pointerup", (event) => {
        if (!swipeStart || swipeStart.id !== row.dataset.id || event.pointerType !== "touch") return;
        const dx = event.clientX - swipeStart.x;
        const dy = event.clientY - swipeStart.y;
        if (Math.abs(dx) > 40 && Math.abs(dx) > Math.abs(dy)) row.classList.toggle("swiped", dx < 0);
        swipeStart = null;
      });
      row.addEventListener("dragstart", (event) => { event.dataTransfer.setData("text/plain", row.dataset.id); });
    });
  }

  function bindEmptyAdd() {
    $("#emptyAddButton")?.addEventListener("click", chooseFiles);
  }

  function renderThreads() {
    const list = $("#threadList");
    const conversations = state.conversations.slice().sort((a, b) => b.updatedAt - a.updatedAt).slice(0, 5);
    list.innerHTML = conversations.length ? conversations.map((conversation) => `<button class="thread-item" data-conversation="${esc(conversation.id)}" title="${esc(conversation.title)}"><span class="thread-glyph">◌</span><span>${esc(conversation.title)}</span></button>`).join("") : `<div class="thread-empty">Your conversations will appear here.</div>`;
    $$(".thread-item", list).forEach((button) => button.addEventListener("click", () => openConversation(button.dataset.conversation)));
  }

  function renderActivity() {
    const activity = $("#activityList");
    const rows = state.conversations.flatMap((conversation) => conversation.messages.map((message) => ({ ...message, conversationTitle: conversation.title }))).sort((a, b) => b.timestamp - a.timestamp);
    activity.innerHTML = rows.length ? rows.map((row) => `<div class="activity-row"><span class="activity-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3h11A2.5 2.5 0 0 1 20 5.5v9a2.5 2.5 0 0 1-2.5 2.5H10l-5 4v-4.5a2.5 2.5 0 0 1-1-2Z" /></svg></span><div><p>${esc(row.role === "user" ? row.text : `Answer · ${row.conversationTitle}`)}</p><small>${esc(row.conversationTitle)}</small></div><time>${formatDate(row.timestamp)}</time></div>`).join("") : `<div class="activity-empty"><div class="welcome-symbol"><span>✳</span></div><strong>Nothing to look back on yet</strong><span>Your saved conversations will show up here.</span></div>`;
  }

  function showView(name) {
    const views = { ask: "#askView", library: "#libraryView", activity: "#activityView" };
    Object.entries(views).forEach(([key, selector]) => $(selector).classList.toggle("active", key === name));
    $$(".nav-item").forEach((item) => item.classList.toggle("active", item.dataset.view === name));
    const titles = { ask: "Ask your library", library: "Knowledge library", activity: "Activity" };
    $("#breadcrumbCurrent").textContent = titles[name] || titles.ask;
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function chooseFiles() {
    $("#fileInput").click();
  }

  function closePdfPasswordDialog(password) {
    const resolve = pdfPasswordDialogResolve;
    if (!resolve) return;
    pdfPasswordDialogResolve = null;
    $("#pdfPasswordLayer").classList.remove("open");
    $("#pdfPasswordLayer").setAttribute("aria-hidden", "true");
    $("#pdfPasswordInput").value = "";
    resolve(password);
  }

  function requestPdfPassword(fileName, incorrect = false) {
    const layer = $("#pdfPasswordLayer");
    $("#pdfPasswordTitle").textContent = incorrect
      ? "That password didn't work."
      : "Unlock this PDF.";
    $("#pdfPasswordCopy").textContent = `Enter the password for ${fileName}. It will only be used for this import.`;
    $("#pdfPasswordInput").value = "";
    layer.classList.add("open");
    layer.setAttribute("aria-hidden", "false");
    $("#pdfPasswordInput").focus();
    return new Promise((resolve) => {
      pdfPasswordDialogResolve = resolve;
    });
  }

  async function extractPdfFile(file) {
    let password = null;
    let passwordAttempts = 0;
    while (true) {
      const headers = { "Content-Type": "application/pdf" };
      if (password !== null) {
        headers["X-PDF-Password"] = encodeURIComponent(password);
        headers["X-PDF-Password-Encoding"] = "uri";
      }
      const response = await fetch(`/api/pdf-text?filename=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers,
        body: file,
      });
      const result = await response.json();
      if (
        result.code === "pdf_password_required"
        || result.code === "pdf_password_incorrect"
      ) {
        if (passwordAttempts >= 3) {
          throw new Error("Too many incorrect password attempts for this PDF.");
        }
        password = await requestPdfPassword(
          file.name,
          result.code === "pdf_password_incorrect",
        );
        if (password === null) return null;
        passwordAttempts += 1;
        continue;
      }
      if (!response.ok) {
        throw new Error(result.error || `PDF extraction failed with HTTP ${response.status}.`);
      }
      return result.text;
    }
  }

  async function importFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const supported = files.filter((file) => /\.(txt|md|markdown|csv|pdf)$/i.test(file.name));
    const unsupportedCount = files.length - supported.length;
    if (unsupportedCount) toast(`${unsupportedCount} file${unsupportedCount === 1 ? "" : "s"} skipped. Supported files: TXT, Markdown, CSV, and PDF.`, "error");
    if (!supported.length) return;

    toast(`Reading ${supported.length} ${supported.length === 1 ? "file" : "files"}…`);
    const imported = [];
    for (const file of supported) {
      try {
        let text;
        if (/\.pdf$/i.test(file.name)) {
          if (file.size > 20 * 1024 * 1024) throw new Error("PDFs must be smaller than 20 MB.");
          text = await extractPdfFile(file);
          if (text === null) {
            toast(`${file.name} import canceled.`);
            continue;
          }
        } else {
          text = await file.text();
        }
        if (!text.trim()) {
          toast(`${file.name} is empty, so it was skipped.`, "error");
          continue;
        }
        imported.push({ id: makeId(), name: file.name, size: file.size, text, addedAt: Date.now(), favorite: false });
      } catch (error) {
        console.error(`Could not read ${file.name}.`, error);
        toast(`Could not read ${file.name}: ${error.message}`, "error");
      }
    }
    if (!imported.length) {
      $("#fileInput").value = "";
      return;
    }
    const encoder = new TextEncoder();
    const storedTextBytes = state.documents.reduce(
      (total, doc) => total + encoder.encode(doc.text || "").length,
      0,
    );
    const incomingTextBytes = imported.reduce(
      (total, doc) => total + encoder.encode(doc.text).length,
      0,
    );
    if (state.documents.length + imported.length > MAX_ACCOUNT_DOCUMENTS) {
      toast(`Each account can store up to ${MAX_ACCOUNT_DOCUMENTS} documents.`, "error");
      $("#fileInput").value = "";
      return;
    }
    if (storedTextBytes + incomingTextBytes > MAX_ACCOUNT_DOCUMENT_TEXT_BYTES) {
      toast("Your account has reached its 512 KB document-text indexing limit.", "error");
      $("#fileInput").value = "";
      return;
    }
    state.documents = imported.concat(state.documents);
    if (!saveState()) {
      state.documents = state.documents.filter((doc) => !imported.some((added) => added.id === doc.id));
      return;
    }
    renderSources();
    imported.forEach((doc) => {
      const row = $(`.source-row[data-id="${CSS.escape(doc.id)}"]`);
      row?.animate([{ transform: "translateY(8px)", opacity: .25 }, { transform: "translateY(0)", opacity: 1 }], { duration: 360, easing: "cubic-bezier(.2,.8,.2,1)" });
    });
    toast(`${imported.length} ${imported.length === 1 ? "source added" : "sources added"} to your private library.`);
    $("#fileInput").value = "";
  }

  function toggleFavorite(doc) {
    doc.favorite = !doc.favorite;
    saveState();
    renderSources();
    toast(doc.favorite ? "Added to favorites." : "Removed from favorites.");
  }

  function deleteDocument(id) {
    const row = $(`.source-row[data-id="${CSS.escape(id)}"]`);
    const card = $(`.document-card[data-id="${CSS.escape(id)}"]`);
    row?.classList.add("deleting");
    card?.classList.add("collapsing");
    window.setTimeout(() => {
      const doc = state.documents.find((item) => item.id === id);
      state.documents = state.documents.filter((item) => item.id !== id);
      if (!saveState()) {
        if (doc) state.documents.push(doc);
      }
      renderSources();
      toast("Source removed from your library.");
    }, 320);
  }

  function createConversation(title) {
    const conversation = { id: makeId(), title: excerpt(title, 48) || "New conversation", createdAt: Date.now(), updatedAt: Date.now(), messages: [] };
    state.conversations.push(conversation);
    state.activeConversationId = conversation.id;
    saveState();
    renderThreads();
    return conversation;
  }

  function getActiveConversation() {
    return state.conversations.find((conversation) => conversation.id === state.activeConversationId) || null;
  }

  function openConversation(id) {
    const conversation = state.conversations.find((item) => item.id === id);
    if (!conversation) return;
    state.activeConversationId = id;
    saveState();
    showView("ask");
    renderConversation(conversation);
  }

  function renderConversation(conversation) {
    const lastUserMessage = conversation.messages
      .filter((message) => message.role === "user")
      .pop();
    const sourceId = lastUserMessage?.sourceId || "";
    $("#sourceScope").value = state.documents.some(
      (doc) => (doc.id || doc.name) === sourceId,
    ) ? sourceId : "";
    updateSourceScopeMeta();
    const area = $("#messageArea");
    area.innerHTML = "";
    for (const message of conversation.messages) {
      if (message.role === "user") {
        area.insertAdjacentHTML("beforeend", userMessageHtml(message));
      } else {
        area.insertAdjacentHTML("beforeend", assistantMessageHtml(message));
      }
    }
    area.scrollTop = area.scrollHeight;
  }

  function userMessageHtml(message) {
    const source = message.sourceName
      ? `<small>Source: ${esc(message.sourceName)}</small>`
      : "";
    return `<div class="user-message"><span>${esc(message.text)}</span>${source}</div>`;
  }

  function publicErrorText(message) {
    const detail = String(message || "").toLowerCase();
    if (detail.includes("503") || detail.includes("high demand") || detail.includes("temporarily busy")) {
      return "The assistant is temporarily busy. Please wait a moment and try again.";
    }
    if (detail.includes("429") || detail.includes("usage limit") || detail.includes("free-tier")) {
      return "The assistant has reached its current usage limit. Please try again later.";
    }
    if (detail.includes("timed out") || detail.includes("timeout")) {
      return "The assistant took too long to respond. Please try again.";
    }
    if (detail.includes("couldn't reach the stillpoint server")) {
      return "Couldn't reach the Stillpoint server. Start it with `python server.py`.";
    }
    if (detail.includes("could not reach") || detail.includes("network")) {
      return "Couldn't reach the assistant service. Check your connection and try again.";
    }
    if (detail.includes("not configured") || detail.includes("not available yet")) {
      return "The assistant isn't available yet. Please try again later.";
    }
    return "The assistant couldn't answer right now. Please try again later.";
  }

  function assistantMessageHtml(message) {
    const citations = (message.citations || []).map((doc) => `<button class="answer-citation" data-open-source="${esc(doc.id)}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3.5h8l4 4v13H6zM14 4v4h4" /></svg>${esc(doc.name)}</button>`).join("");
    const note = message.error
      ? "Your library is unchanged. Please try again later."
      : message.noAnswer
        ? "No supporting information was found in the passages used for this answer."
      : message.fallback
        ? citations.length
          ? "AI summary unavailable; showing relevant passages from your documents."
          : "AI answer unavailable; no unverified passages were shown."
      : "Grounded in the source passages shown below.";
    const text = message.error
      ? publicErrorText(message.text)
      : message.text || "The assistant couldn't complete this request. Please try again.";
    return `<div class="assistant-message"><div class="answer-label"><span class="assistant-orb"><span></span></span> Stillpoint assistant</div><p>${esc(text).replace(/\n/g, "<br>")}</p>${citations ? `<div>${citations}</div>` : ""}<span class="answer-caution">${note}</span></div>`;
  }

  async function submitQuestion(text) {
    const query = text.trim();
    if (!query) return;
    let conversation = getActiveConversation();
    const isNew = !conversation;
    if (!conversation) conversation = createConversation(query);
    const sourceId = $("#sourceScope").value || null;
    const selectedSource = state.documents.find(
      (doc) => (doc.id || doc.name) === sourceId,
    );
    const userMessage = {
      id: makeId(),
      role: "user",
      text: query,
      sourceId,
      sourceName: selectedSource?.name || null,
      timestamp: Date.now(),
    };
    conversation.messages.push(userMessage);
    conversation.updatedAt = Date.now();
    saveState();
    renderThreads();

    const area = $("#messageArea");
    if (isNew) area.innerHTML = "";
    area.insertAdjacentHTML("beforeend", `${userMessageHtml(userMessage)}<div class="skeleton-handoff" aria-label="Searching your library"><span></span><span></span><span></span></div>`);
    area.scrollTop = area.scrollHeight;
    const sendButton = $("#sendButton");
    sendButton.classList.add("loading");
    sendButton.disabled = true;
    $("#chatInput").value = "";
    resizeInput();

    await new Promise((resolve) => window.setTimeout(resolve, 300));
    await persistenceQueue;
    let answer;
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: query,
          conversationId: conversation.id,
          sourceId,
        }),
      });
      const result = await response.json();
      if (response.status === 401) {
        requireSignIn();
        return;
      }
      if (!response.ok) throw new Error(result.error || `Chat failed with HTTP ${response.status}.`);
      answer = result;
    } catch (error) {
      answer = {
        text: error instanceof TypeError
          ? "Couldn't reach the Stillpoint server. Start it with `python server.py`."
          : error.message,
        citations: [],
        engine: "Stillpoint assistant",
        error: true,
      };
      toast(answer.text, "error");
    }
    const assistant = {
      id: makeId(),
      role: "assistant",
      text: answer.text,
      citations: (answer.citations || []).map(({ id, name }) => ({ id, name })),
      engine: "Stillpoint assistant",
      error: !!answer.error,
      fallback: !!answer.fallback,
      noAnswer: !!answer.noAnswer,
      timestamp: Date.now(),
    };
    conversation.messages.push(assistant);
    conversation.updatedAt = Date.now();
    saveState();
    $(".skeleton-handoff", area)?.remove();
    area.insertAdjacentHTML("beforeend", assistantMessageHtml(assistant));
    area.scrollTop = area.scrollHeight;
    sendButton.classList.remove("loading");
    sendButton.disabled = false;
    renderThreads();
    renderActivity();
  }

  function resizeInput() {
    const input = $("#chatInput");
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 110)}px`;
  }

  function openSearch() {
    $("#searchOverlay").classList.add("open");
    $("#searchOverlay").setAttribute("aria-hidden", "false");
    $("#globalSearch").value = "";
    renderSearchResults("");
    window.setTimeout(() => $("#globalSearch").focus(), 30);
  }

  function closeSearch() {
    $("#searchOverlay").classList.remove("open");
    $("#searchOverlay").setAttribute("aria-hidden", "true");
    $("#searchTrigger").focus();
  }

  function renderSearchResults(query) {
    const container = $("#searchResults");
    const normalized = query.trim().toLowerCase();
    if (!normalized) {
      container.innerHTML = `<div class="search-hint"><span class="hint-key">↵</span> Search your private sources and conversations</div>`;
      return;
    }
    const sources = state.documents.filter((doc) => `${doc.name} ${doc.text}`.toLowerCase().includes(normalized)).slice(0, 5);
    const conversations = state.conversations.filter((conversation) => `${conversation.title} ${conversation.messages.map((message) => message.text).join(" ")}`.toLowerCase().includes(normalized)).slice(0, 5);
    const results = [
      ...sources.map((doc) => `<button class="search-result" data-result-type="source" data-result-id="${esc(doc.id)}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3.5h8l4 4v13H6zM14 4v4h4" /></svg><span>${esc(doc.name)}</span><small>Source</small></button>`),
      ...conversations.map((conversation) => `<button class="search-result" data-result-type="conversation" data-result-id="${esc(conversation.id)}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3h11A2.5 2.5 0 0 1 20 5.5v9a2.5 2.5 0 0 1-2.5 2.5H10l-5 4v-4.5a2.5 2.5 0 0 1-1-2Z" /></svg><span>${esc(conversation.title)}</span><small>Conversation</small></button>`),
    ];
    container.innerHTML = results.length ? results.join("") : `<div class="search-hint">No results in your library for “${esc(query)}”.</div>`;
    searchSelection = 0;
    $$(".search-result", container).forEach((button) => button.addEventListener("click", () => chooseSearchResult(button)));
  }

  function chooseSearchResult(button) {
    if (button.dataset.resultType === "conversation") {
      closeSearch();
      openConversation(button.dataset.resultId);
      return;
    }
    closeSearch();
    showView("library");
    $("#librarySearch").value = state.documents.find((doc) => doc.id === button.dataset.resultId)?.name || "";
    renderLibrary();
  }

  function openContextMenu(event, doc) {
    event.preventDefault();
    const menu = $("#contextMenu");
    menu.innerHTML = `<button data-menu-action="open"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3.5h8l4 4v13H6zM14 4v4h4" /></svg>View in library</button><button data-menu-action="favorite"><span>${doc.favorite ? "♥" : "♡"}</span>${doc.favorite ? "Remove favorite" : "Add to favorites"}</button><div class="menu-divider"></div><button class="danger" data-menu-action="delete"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16m-10 4v6m4-6v6M6 7l1 14h10l1-14M9 7V4h6v3" /></svg>Delete source</button>`;
    const x = Math.min(event.clientX, window.innerWidth - 195);
    const y = Math.min(event.clientY, window.innerHeight - 150);
    menu.style.left = `${Math.max(8, x)}px`;
    menu.style.top = `${Math.max(8, y)}px`;
    menu.style.setProperty("--origin-x", event.clientX > x + 90 ? "100%" : "0%");
    menu.style.setProperty("--origin-y", event.clientY > y + 70 ? "100%" : "0%");
    menu.classList.add("open");
    menu.dataset.docId = doc.id;
  }

  function closeContextMenu() {
    $("#contextMenu").classList.remove("open");
  }

  function showConfirm(action) {
    pendingAction = action;
    $("#modalLayer").classList.add("open");
    $("#modalLayer").setAttribute("aria-hidden", "false");
    resetHold();
  }

  function closeConfirm() {
    $("#modalLayer").classList.remove("open");
    $("#modalLayer").setAttribute("aria-hidden", "true");
    pendingAction = null;
    resetHold();
  }

  function resetHold() {
    clearTimeout(holdTimer);
    holdActive = false;
    $("#holdButton").classList.remove("confirmed");
    $("#holdButton").disabled = false;
    $(".hold-fill").style.width = "0";
    $(".hold-label").textContent = "Press and hold to confirm";
  }

  function beginHold(event) {
    event.preventDefault();
    if (holdActive || !pendingAction) return;
    holdActive = true;
    const start = Date.now();
    const tick = () => {
      if (!holdActive) return;
      const ratio = Math.min(1, (Date.now() - start) / 1150);
      $(".hold-fill").style.width = `${ratio * 100}%`;
      if (ratio >= 1) {
        holdActive = false;
        $("#holdButton").classList.add("confirmed");
        $(".hold-label").textContent = "Confirmed";
        $("#holdButton").disabled = true;
        window.setTimeout(() => {
          const action = pendingAction;
          closeConfirm();
          action?.();
        }, 320);
      } else holdTimer = window.setTimeout(tick, 16);
    };
    tick();
  }

  function stopHold() {
    if (!holdActive) return;
    holdActive = false;
    clearTimeout(holdTimer);
    $(".hold-fill").style.width = "0";
  }

  function toggleTheme(event) {
    const button = $("#themeToggle");
    if (button.disabled) return;
    const rect = button.getBoundingClientRect();
    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;
    const current = resolvedTheme(state.theme);
    const next = current === "dark" ? "light" : "dark";
    const wipe = document.createElement("div");
    wipe.className = `theme-wipe${next === "dark" ? " reverse" : ""}`;
    wipe.style.setProperty("--wipe-x", `${(x / window.innerWidth) * 100}%`);
    wipe.style.setProperty("--wipe-y", `${(y / window.innerHeight) * 100}%`);
    wipe.style.setProperty("--wipe-color", next === "light" ? "#f6f4ef" : "#0d0f12");
    document.body.append(wipe);
    button.disabled = true;
    window.setTimeout(() => {
      state.theme = next;
      applyTheme(next);
      saveState();
    }, 260);
    window.setTimeout(() => {
      wipe.remove();
      button.disabled = false;
    }, 720);
  }

  function runMagneticEffect(event) {
    const button = event.currentTarget;
    if (event.pointerType === "touch") return;
    const rect = button.getBoundingClientRect();
    const dx = event.clientX - rect.left - rect.width / 2;
    const dy = event.clientY - rect.top - rect.height / 2;
    button.style.transform = `translate(${dx * .08}px,${dy * .12}px)`;
  }

  function resetMagnetic(event) {
    event.currentTarget.style.transform = "";
  }

  function bindEvents() {
    $$(".nav-item").forEach((button) => button.addEventListener("click", () => showView(button.dataset.view)));
    $$("[data-view-link]").forEach((button) => button.addEventListener("click", () => showView(button.dataset.viewLink)));
    $("#sidebarToggle").addEventListener("click", () => {
      const sidebar = $("#sidebar");
      sidebar.classList.toggle("collapsed");
      $("#sidebarToggle").setAttribute("aria-label", sidebar.classList.contains("collapsed") ? "Expand sidebar" : "Collapse sidebar");
    });
    $("#newChat").addEventListener("click", () => {
      state.activeConversationId = null;
      saveState();
      $("#messageArea").innerHTML = initialWelcome();
      showView("ask");
      $("#chatInput").focus();
      toast("A fresh conversation, just for you.");
    });
    $("#chatForm").addEventListener("submit", (event) => {
      event.preventDefault();
      submitQuestion($("#chatInput").value);
    });
    $("#chatInput").addEventListener("input", resizeInput);
    $("#chatInput").addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        submitQuestion($("#chatInput").value);
      }
    });
    $("#attachButton").addEventListener("click", chooseFiles);
    $("#emptyAddButton")?.addEventListener("click", chooseFiles);
    $("#fileInput").addEventListener("change", (event) => importFiles(event.target.files));
    $("#libraryAddButton").addEventListener("click", chooseFiles);
    $("#librarySearch").addEventListener("input", renderLibrary);
    $("#filterPills").addEventListener("click", (event) => {
      const pill = event.target.closest(".filter-pill");
      if (!pill) return;
      activeFilter = pill.dataset.filter;
      $$(".filter-pill").forEach((item) => item.classList.toggle("active", item === pill));
      updateFilterIndicator();
      renderLibrary();
    });
    $("#viewModeButton").addEventListener("click", () => {
      state.compact = !state.compact;
      saveState();
      $("#viewModeButton").innerHTML = `<span class="view-dots">⠿</span> ${state.compact ? "Compact" : "Comfortable"}`;
      renderLibrary();
      toast(`${state.compact ? "Compact" : "Comfortable"} library view.`);
    });
    $("#libraryDropzone").addEventListener("dragover", (event) => { event.preventDefault(); event.currentTarget.classList.add("drag-over"); });
    $("#libraryDropzone").addEventListener("dragleave", (event) => { event.currentTarget.classList.remove("drag-over"); });
    $("#libraryDropzone").addEventListener("drop", (event) => {
      event.preventDefault();
      event.currentTarget.classList.remove("drag-over");
      importFiles(event.dataTransfer.files);
    });
    $("#heartButton").addEventListener("click", (event) => {
      state.favoriteLibrary = !state.favoriteLibrary;
      event.currentTarget.classList.toggle("liked", state.favoriteLibrary);
      saveState();
      toast(state.favoriteLibrary ? "Your library is close to heart." : "Removed from favorites.");
    });
    $("#themeToggle").addEventListener("click", toggleTheme);
    $("#searchTrigger").addEventListener("click", openSearch);
    $("#globalSearch").addEventListener("input", (event) => renderSearchResults(event.target.value));
    $("#globalSearch").addEventListener("keydown", (event) => {
      const results = $$(".search-result");
      if (event.key === "ArrowDown" && results.length) {
        event.preventDefault();
        searchSelection = (searchSelection + 1) % results.length;
        results.forEach((result, index) => result.classList.toggle("selected", index === searchSelection));
      } else if (event.key === "ArrowUp" && results.length) {
        event.preventDefault();
        searchSelection = (searchSelection - 1 + results.length) % results.length;
        results.forEach((result, index) => result.classList.toggle("selected", index === searchSelection));
      } else if (event.key === "Enter" && results.length) {
        event.preventDefault();
        chooseSearchResult(results[searchSelection] || results[0]);
      }
    });
    $("#searchResults").addEventListener("click", (event) => {
      const citation = event.target.closest("[data-open-source]");
      if (!citation) return;
      closeSearch();
      showView("library");
      $("#librarySearch").value = state.documents.find((doc) => doc.id === citation.dataset.openSource)?.name || "";
      renderLibrary();
    });
    $("#searchOverlay").addEventListener("click", (event) => { if (event.target.classList.contains("search-backdrop")) closeSearch(); });
    $("#sourceScope").addEventListener("change", updateSourceScopeMeta);
    $("#expandConversation").addEventListener("click", (event) => {
      const expanded = $("#conversationCard").classList.toggle("expanded");
      event.currentTarget.setAttribute("aria-label", expanded ? "Exit expanded conversation" : "Expand conversation");
      event.currentTarget.title = expanded ? "Exit expanded conversation" : "Expand conversation";
    });
    $("#conversationMenuButton").addEventListener("click", (event) => {
      const rect = event.currentTarget.getBoundingClientRect();
      const fakeEvent = { preventDefault() {}, clientX: rect.right - 8, clientY: rect.bottom + 5 };
      openGenericMenu(fakeEvent);
    });
    $("#insightsMenu").addEventListener("click", (event) => openGenericMenu(event));
    $("#clearHistoryButton").addEventListener("click", () => showConfirm(() => {
      state.conversations = [];
      state.activeConversationId = null;
      saveState();
      renderSources();
      $("#messageArea").innerHTML = initialWelcome();
      toast("History cleared from your account.");
    }));
    $("#pdfPasswordForm").addEventListener("submit", (event) => {
      event.preventDefault();
      closePdfPasswordDialog($("#pdfPasswordInput").value);
    });
    $("#pdfPasswordClose").addEventListener("click", () => closePdfPasswordDialog(null));
    $("#pdfPasswordCancel").addEventListener("click", () => closePdfPasswordDialog(null));
    $("#pdfPasswordLayer").addEventListener("click", (event) => {
      if (event.target === $("#pdfPasswordLayer")) closePdfPasswordDialog(null);
    });
    $("#modalClose").addEventListener("click", closeConfirm);
    $("#modalCancel").addEventListener("click", closeConfirm);
    $("#modalLayer").addEventListener("click", (event) => { if (event.target === $("#modalLayer")) closeConfirm(); });
    $("#holdButton").addEventListener("pointerdown", beginHold);
    $("#holdButton").addEventListener("pointerup", stopHold);
    $("#holdButton").addEventListener("pointerleave", stopHold);
    $("#holdButton").addEventListener("pointercancel", stopHold);
    $("#contextMenu").addEventListener("click", (event) => {
      const action = event.target.closest("[data-menu-action]")?.dataset.menuAction;
      closeContextMenu();
      if (action === "new") {
        state.activeConversationId = null;
        saveState();
        renderThreads();
        $("#messageArea").innerHTML = initialWelcome();
        showView("ask");
        return;
      }
      if (action === "clear") {
        showConfirm(() => {
          state.conversations = [];
          state.activeConversationId = null;
          saveState();
          renderSources();
          $("#messageArea").innerHTML = initialWelcome();
          toast("History cleared from your account.");
        });
        return;
      }
      if (action === "library") {
        showView("library");
        return;
      }

      const id = $("#contextMenu").dataset.docId;
      const doc = state.documents.find((item) => item.id === id);
      if (!doc) return;
      if (action === "favorite") toggleFavorite(doc);
      if (action === "delete") showConfirm(() => deleteDocument(doc.id));
      if (action === "open") {
        showView("library");
        $("#librarySearch").value = doc.name;
        renderLibrary();
      }
    });
    $("#messageArea").addEventListener("click", (event) => {
      const button = event.target.closest("[data-open-source]");
      if (!button) return;
      const doc = state.documents.find((item) => item.id === button.dataset.openSource);
      if (!doc) return;
      showView("library");
      $("#librarySearch").value = doc.name;
      renderLibrary();
    });
    document.addEventListener("click", (event) => {
      if (!event.target.closest("#contextMenu") && !event.target.closest("[data-action='menu']") && !event.target.closest("#conversationMenuButton") && !event.target.closest("#insightsMenu")) closeContextMenu();
    });
    document.addEventListener("keydown", (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") { event.preventDefault(); openSearch(); }
      if ((event.metaKey || event.ctrlKey) && event.key === "/") { event.preventDefault(); openSearch(); }
      if (event.key === "Escape") {
        if (pdfPasswordDialogResolve) closePdfPasswordDialog(null);
        else if ($("#searchOverlay").classList.contains("open")) closeSearch();
        else if ($("#modalLayer").classList.contains("open")) closeConfirm();
        else closeContextMenu();
        $("#conversationCard").classList.remove("expanded");
      }
    });
    window.addEventListener("resize", updateFilterIndicator);
    $$(".magnetic").forEach((button) => {
      button.addEventListener("pointermove", runMagneticEffect);
      button.addEventListener("pointerleave", resetMagnetic);
    });
    $("#messageArea").addEventListener("click", (event) => {
      const button = event.target.closest(".prompt-card");
      if (!button) return;
      $("#chatInput").value = button.dataset.prompt;
      resizeInput();
      $("#chatInput").focus();
      const index = $$(".prompt-card", $("#messageArea")).indexOf(button);
      $$(".carousel-dots span", $("#messageArea")).forEach((dot, dotIndex) => dot.classList.toggle("active", dotIndex === index));
    });
  }

  function openGenericMenu(event) {
    const menu = $("#contextMenu");
    menu.innerHTML = `<button data-menu-action="new"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14m-7-7h14" /></svg>New conversation</button><button data-menu-action="library"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5A1.5 1.5 0 0 1 5.5 4H20v15H5.5A1.5 1.5 0 0 1 4 17.5z" /></svg>Open knowledge library</button><div class="menu-divider"></div><button class="danger" data-menu-action="clear"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16m-10 4v6m4-6v6M6 7l1 14h10l1-14M9 7V4h6v3" /></svg>Clear conversation history…</button>`;
    const x = Math.min(event.clientX, window.innerWidth - 200);
    const y = Math.min(event.clientY, window.innerHeight - 160);
    menu.style.left = `${Math.max(8, x)}px`;
    menu.style.top = `${Math.max(8, y)}px`;
    menu.style.setProperty("--origin-x", event.clientX > x + 100 ? "100%" : "0%");
    menu.style.setProperty("--origin-y", event.clientY > y + 70 ? "100%" : "0%");
    menu.dataset.docId = "";
    menu.classList.add("open");
  }

  function initialWelcome() {
    return `<div class="welcome-message"><div class="welcome-symbol"><span>✳</span></div><div class="welcome-copy"><div class="message-kicker">A THOUGHTFUL PLACE TO BEGIN</div><h2>What would you like<br />to understand?</h2><p>Your library and history are private to your account. Questions, recent chat, and relevant excerpts may be sent to configured AI providers to answer.</p></div></div><div class="prompt-carousel-wrap"><div class="prompt-carousel" id="promptCarousel"><button class="prompt-card" data-prompt="What are the key ideas in my notes?"><span class="prompt-icon lavender">✳</span><span>Find key ideas<span class="prompt-caption">Bring related notes together</span></span><span class="prompt-arrow">↗</span></button><button class="prompt-card" data-prompt="What should I remember from my documents?"><span class="prompt-icon peach">⌁</span><span>Recall the important bits<span class="prompt-caption">A quick, grounded refresher</span></span><span class="prompt-arrow">↗</span></button><button class="prompt-card" data-prompt="Show me the most useful things in my library."><span class="prompt-icon mint">◌</span><span>Explore my library<span class="prompt-caption">See what you’ve collected</span></span><span class="prompt-arrow">↗</span></button></div><div class="carousel-dots"><span class="active"></span><span></span><span></span></div></div>`;
  }

  function showAuthGate(mode = "login", message = "") {
    const registering = mode === "register";
    $("#appShell").hidden = true;
    $("#authGate").hidden = false;
    $("#loginForm").hidden = registering;
    $("#registerForm").hidden = !registering;
    $("#loginTab").classList.toggle("active", !registering);
    $("#registerTab").classList.toggle("active", registering);
    $("#loginTab").setAttribute("aria-selected", String(!registering));
    $("#registerTab").setAttribute("aria-selected", String(registering));
    $("#authTitle").innerHTML = registering
      ? "Create your library<span class=\"heading-accent\">.</span>"
      : "Welcome back<span class=\"heading-accent\">.</span>";
    $("#authDescription").textContent = registering
      ? "Create an account to start your private library."
      : "Sign in to your private library.";
    $("#authError").textContent = message;
    $("#authError").hidden = !message;
  }

  function requireSignIn(message = "Your session expired. Sign in to continue.") {
    authGeneration += 1;
    currentUser = null;
    sqliteAvailable = false;
    state = structuredCopy(emptyState);
    if (decodeTimer) {
      window.clearTimeout(decodeTimer);
      decodeTimer = null;
    }
    $("#decodeHeading").textContent = "there.";
    $("#accountName").textContent = "";
    $("#sendButton").disabled = false;
    $("#sendButton").classList.remove("loading");
    showAuthGate("login", message);
  }

  async function submitAuth(mode, form) {
    const error = $("#authError");
    error.hidden = true;
    const submit = $("button[type='submit']", form);
    submit.disabled = true;
    try {
      const response = await fetch(`/api/auth/${mode}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: form.elements.username.value,
          password: form.elements.password.value,
        }),
      });
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.error || result.detail || "Could not sign in.");
      }
      form.reset();
      await startWorkspace(result.user);
    } catch (requestError) {
      error.textContent = requestError.message || "Could not reach Stillpoint. Please try again.";
      error.hidden = false;
    } finally {
      submit.disabled = false;
    }
  }

  function bindAuthEvents() {
    $("#loginTab").addEventListener("click", () => showAuthGate("login"));
    $("#registerTab").addEventListener("click", () => showAuthGate("register"));
    $("#loginForm").addEventListener("submit", (event) => {
      event.preventDefault();
      submitAuth("login", event.currentTarget);
    });
    $("#registerForm").addEventListener("submit", (event) => {
      event.preventDefault();
      submitAuth("register", event.currentTarget);
    });
    $("#logoutButton").addEventListener("click", async () => {
      try {
        const response = await fetch("/api/auth/logout", { method: "POST" });
        if (!response.ok) throw new Error(`Sign-out failed with HTTP ${response.status}.`);
        requireSignIn("You have signed out.");
      } catch (error) {
        console.error("Could not revoke the current sign-in session.", error);
        toast("Could not sign out. Please try again.", "error");
      }
    });
  }

  async function startWorkspace(user) {
    authGeneration += 1;
    state = await loadState();
    currentUser = user;
    $("#accountName").textContent = user.username;
    const greetingName = user.username ? `${user.username}.` : "there.";
    $("#decodeHeading").textContent = greetingName;
    $("#appShell").hidden = false;
    $("#authGate").hidden = true;
    $("#messageArea").innerHTML = initialWelcome();
    if (!workspaceEventsBound) {
      bindEvents();
      workspaceEventsBound = true;
    }
    applyTheme(state.theme);
    $("#heartButton").classList.toggle("liked", !!state.favoriteLibrary);
    $("#viewModeButton").innerHTML = `<span class="view-dots">⠿</span> ${state.compact ? "Compact" : "Comfortable"}`;
    renderThreads();
    renderActivity();
    renderSources();
    renderLibrary();
    updateFilterIndicator();
    decodeHeading(greetingName);
    showView("ask");
    const conversation = getActiveConversation();
    if (conversation) renderConversation(conversation);
  }

  async function init() {
    applyTheme("system");
    if (colorSchemeMedia) {
      const handleSchemeChange = () => {
        if (!currentUser || state.theme === "system") applyTheme(currentUser ? state.theme : "system");
      };
      if (colorSchemeMedia.addEventListener) colorSchemeMedia.addEventListener("change", handleSchemeChange);
      else if (colorSchemeMedia.addListener) colorSchemeMedia.addListener(handleSchemeChange);
    }
    bindAuthEvents();
    try {
      const response = await fetch("/api/auth/me", { cache: "no-store" });
      if (response.status === 401) {
        showAuthGate("login");
        return;
      }
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "Could not verify your account.");
      await startWorkspace(result.user);
    } catch (error) {
      console.error("Could not initialize the Stillpoint account.", error);
      showAuthGate("login", error.message || "Could not reach Stillpoint. Please retry.");
    }
  }

  function decodeHeading(targetText) {
    const heading = $("#decodeHeading");
    const finalText = typeof targetText === "string" && targetText ? targetText : heading.textContent;
    if (decodeTimer) {
      window.clearTimeout(decodeTimer);
      decodeTimer = null;
    }
    heading.textContent = finalText;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    let frame = 0;
    const totalFrames = 16;
    const step = () => {
      const resolved = Math.floor((frame / totalFrames) * finalText.length);
      heading.textContent = Array.from(finalText, (char, index) => {
        if (char === " " || char === "." || index < resolved) return char;
        return alphabet[Math.floor(Math.random() * alphabet.length)];
      }).join("");
      frame += 1;
      if (frame <= totalFrames) decodeTimer = window.setTimeout(step, 28);
      else {
        heading.textContent = finalText;
        decodeTimer = null;
      }
    };
    decodeTimer = window.setTimeout(step, 220);
  }

  init().catch((error) => {
    console.error("Could not start Stillpoint.", error);
    toast("Your private workspace could not start.", "error");
  });
})();
