(() => {
  const state = {
    history: [],
    messages: [],
    activeResponse: null,
    devRoleSwitcher: false,
    feedbackContext: null,
    relayContext: null,
  };

  const el = {
    statusBackend: document.getElementById("statusBackend"),
    statusChunks: document.getElementById("statusChunks"),
    statusRole: document.getElementById("statusRole"),
    editionBanner: document.getElementById("editionBanner"),
    editionBannerText: document.getElementById("editionBannerText"),
    roleSelect: document.getElementById("roleSelect"),
    roleModeHint: document.getElementById("roleModeHint"),
    tokenBox: document.getElementById("tokenBox"),
    roleTokenInput: document.getElementById("roleTokenInput"),
    offlineToggle: document.getElementById("offlineToggle"),
    editionSelect: document.getElementById("editionSelect"),
    topKSelect: document.getElementById("topKSelect"),
    namespaceList: document.getElementById("namespaceList"),
    welcomeHero: document.getElementById("welcomeHero"),
    messageList: document.getElementById("messageList"),
    chatScroll: document.getElementById("chatScroll"),
    queryForm: document.getElementById("queryForm"),
    queryInput: document.getElementById("queryInput"),
    btnSend: document.getElementById("btnSend"),
    composerStatus: document.getElementById("composerStatus"),
    tabCountCitations: document.getElementById("tabCountCitations"),
    tabCitations: document.getElementById("tabCitations"),
    tabTrace: document.getElementById("tabTrace"),
    tabCorpus: document.getElementById("tabCorpus"),
    corpusTableWrap: document.getElementById("corpusTableWrap"),
    btnClearChat: document.getElementById("btnClearChat"),
    btnRefreshCorpus: document.getElementById("btnRefreshCorpus"),
    btnAuditLog: document.getElementById("btnAuditLog"),
    feedbackModal: document.getElementById("feedbackModal"),
    feedbackForm: document.getElementById("feedbackForm"),
    feedbackCategory: document.getElementById("feedbackCategory"),
    feedbackComment: document.getElementById("feedbackComment"),
    relayModal: document.getElementById("relayModal"),
    relayForm: document.getElementById("relayForm"),
    relayTargetLabel: document.getElementById("relayTargetLabel"),
    relayIdLabel: document.getElementById("relayIdLabel"),
    relayTopic: document.getElementById("relayTopic"),
    relayMessage: document.getElementById("relayMessage"),
    auditModal: document.getElementById("auditModal"),
    auditModalBody: document.getElementById("auditModalBody"),
    toast: document.getElementById("toast"),
  };

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.toast.classList.add("hidden"), 3200);
  }

  function requestHeaders() {
    const headers = {
      "Content-Type": "application/json",
      "X-FSAI-Role": el.roleSelect.value,
    };
    const tok = el.roleTokenInput.value.trim();
    if (tok) {
      headers["Authorization"] = `Bearer ${tok}`;
    }
    return headers;
  }

  function renderMarkdownSafe(text, msgIdx) {
    const raw = String(text ?? "");
    const lines = raw.split(/\r?\n/);
    let html = "";
    let inCode = false;
    let codeBuf = [];
    let inList = false;

    const closeList = () => {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
    };

    const formatInline = (line) => {
      let safe = escapeHtml(line);
      safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
      safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      safe = safe.replace(
        /\[(\d+)\]/g,
        `<button type="button" class="cite-pill" data-msg="${msgIdx}" data-cite="$1">[$1]</button>`
      );
      return safe;
    };

    for (const line of lines) {
      if (line.trim().startsWith("```")) {
        closeList();
        if (!inCode) {
          inCode = true;
          codeBuf = [];
        } else {
          inCode = false;
          html += `<pre><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>`;
        }
        continue;
      }
      if (inCode) {
        codeBuf.push(line);
        continue;
      }
      const trimmed = line.trim();
      if (!trimmed) {
        closeList();
        continue;
      }
      if (trimmed.startsWith("### ")) {
        closeList();
        html += `<h4>${formatInline(trimmed.slice(4))}</h4>`;
      } else if (trimmed.startsWith("## ") || trimmed.startsWith("# ")) {
        closeList();
        const heading = trimmed.replace(/^#{1,3}\s+/, "");
        html += `<h3>${formatInline(heading)}</h3>`;
      } else if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
        if (!inList) {
          html += "<ul>";
          inList = true;
        }
        html += `<li>${formatInline(trimmed.slice(2))}</li>`;
      } else {
        closeList();
        html += `<p>${formatInline(trimmed)}</p>`;
      }
    }
    closeList();
    if (inCode) {
      html += `<pre><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>`;
    }
    return html;
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    el.tabCitations.classList.toggle("active", tabName === "citations");
    el.tabTrace.classList.toggle("active", tabName === "trace");
    el.tabCorpus.classList.toggle("active", tabName === "corpus");
  }

  function renderCitations(resp, highlightIndex = null) {
    const citations = resp?.citations || [];
    el.tabCountCitations.textContent = String(citations.length);
    if (!citations.length) {
      el.tabCitations.innerHTML = `<div class="empty-state">${
        resp?.refused
          ? "No citations emitted (structured abstention / refusal active)."
          : "No verified citations for this response."
      }</div>`;
      return;
    }

    el.tabCitations.innerHTML = citations
      .map((c, idx) => {
        const num = idx + 1;
        const clause = c.clause_id ? `<span class="pill pill-accent">${escapeHtml(c.clause_id)}</span>` : "";
        const page = c.page_number ? ` &middot; p.${escapeHtml(c.page_number)}` : "";
        const ns = c.namespace ? `<span class="pill pill-muted">${escapeHtml(c.namespace)}</span>` : "";
        const hi = highlightIndex === num ? " highlighted" : "";
        return `
          <article class="citation-card${hi}" data-cite-card="${num}">
            <div class="cite-head">
              <span class="cite-idx">[${num}] ${escapeHtml(c.source_id)}</span>
              <div>${clause} ${ns}</div>
            </div>
            <div class="cite-meta">
              ${escapeHtml(c.file_path)}${page}<br/>
              edition: ${escapeHtml(c.edition)} &middot; updated: ${escapeHtml(c.updated_at)}
              ${c.heading_path ? `<br/>section: ${escapeHtml(c.heading_path)}` : ""}
            </div>
            <blockquote class="cite-span">${escapeHtml(c.quoted_span)}</blockquote>
          </article>
        `;
      })
      .join("");

    if (highlightIndex !== null) {
      const target = el.tabCitations.querySelector(`[data-cite-card="${highlightIndex}"]`);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
  }

  function renderTrace(resp) {
    if (!resp) {
      el.tabTrace.innerHTML = `<div class="empty-state">No trace available yet.</div>`;
      return;
    }
    const summaryHtml = `
      <div class="trace-step">
        <div class="trace-step-head">
          <span>Summary</span>
          <span>${escapeHtml(resp.latency_ms)} ms</span>
        </div>
        <div class="trace-kv">
          intent: ${escapeHtml(resp.query_intent)}<br/>
          primary_ns: ${escapeHtml(resp.routing_decision?.primary_namespace)}<br/>
          sub_queries: ${escapeHtml((resp.sub_queries || []).join(" | "))}<br/>
          refinements: ${escapeHtml(resp.refinement_iterations)} &middot; mode: ${escapeHtml(resp.generation_mode)}<br/>
          egress: ${escapeHtml(resp.egress_route)} &middot; quarantined: ${escapeHtml((resp.quarantined_chunks || []).length)}<br/>
          claim_check: ${escapeHtml(resp.claim_verification?.passed ? "PASS" : "FAIL")} (${escapeHtml(resp.claim_verification?.reason || "-")})
        </div>
      </div>
    `;
    const stepsHtml = (resp.pipeline_trace || [])
      .map((step) => {
        const kvPairs = Object.entries(step)
          .filter(([k]) => k !== "node" && k !== "ms")
          .map(([k, v]) => `${escapeHtml(k)}: ${escapeHtml(JSON.stringify(v))}`)
          .join("<br/>");
        return `
          <div class="trace-step">
            <div class="trace-step-head">
              <span>${escapeHtml(step.node)}</span>
              <span>${escapeHtml(step.ms)} ms</span>
            </div>
            <div class="trace-kv">${kvPairs}</div>
          </div>
        `;
      })
      .join("");
    el.tabTrace.innerHTML = summaryHtml + stepsHtml;
  }

  function renderMessages() {
    if (!state.messages.length) {
      el.welcomeHero.classList.remove("hidden");
      el.messageList.innerHTML = "";
      return;
    }
    el.welcomeHero.classList.add("hidden");

    el.messageList.innerHTML = state.messages
      .map((item, idx) => {
        if (item.role === "user") {
          return `
            <div class="msg-card msg-user">
              <div class="msg-header">
                <span class="msg-role-label">Engineer</span>
                <span>role=${escapeHtml(item.acl)}</span>
              </div>
              <div class="msg-body">${escapeHtml(item.content)}</div>
            </div>
          `;
        }
        const r = item.response;
        const statusBadge = r.refused
          ? `<span class="pill pill-warn">REFUSED / ABSTAIN</span>`
          : `<span class="pill pill-ok">VERIFIED (${(r.citations || []).length} cites)</span>`;
        const egressBadge =
          r.egress_route === "local"
            ? `<span class="pill pill-warn">LOCAL-ONLY</span>`
            : `<span class="pill pill-muted">${escapeHtml(r.egress_route)}</span>`;
        const nsBadge = `<span class="pill pill-role">${escapeHtml(r.routing_decision?.primary_namespace || "-")}</span>`;
        const relayBtn = r.contact_relay_profile
          ? `<button type="button" class="btn btn-ghost btn-sm" data-relay-msg="${idx}">Contact Relay</button>`
          : "";
        return `
          <div class="msg-card msg-assistant${r.refused ? " msg-refused" : ""}" data-assistant-idx="${idx}">
            <div class="msg-header">
              <span class="msg-role-label">ASURT RAG v2</span>
              <div class="msg-badges">${statusBadge} ${nsBadge} ${egressBadge}</div>
            </div>
            <div class="msg-body">${renderMarkdownSafe(r.answer, idx)}</div>
            <div class="msg-footer">
              <span>
                intent=${escapeHtml(r.query_intent)} &middot;
                mode=${escapeHtml(r.generation_mode)} &middot;
                refinements=${escapeHtml(r.refinement_iterations)} &middot;
                ${escapeHtml(r.latency_ms)} ms
              </span>
              <div class="msg-actions">
                <button type="button" class="btn btn-ghost btn-sm" data-inspect-msg="${idx}">Inspect</button>
                ${relayBtn}
                <button type="button" class="btn btn-ghost btn-sm" data-feedback-msg="${idx}">Feedback</button>
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
  }

  async function refreshStatusAndCorpus() {
    try {
      const [hRes, cRes] = await Promise.all([
        fetch("/api/health", { headers: requestHeaders() }),
        fetch("/api/corpus", { headers: requestHeaders() }),
      ]);
      const health = await hRes.json();
      const corpus = await cRes.json();

      state.devRoleSwitcher = Boolean(health.dev_role_switcher);
      el.statusBackend.textContent = `BACKEND: ${String(health.backend || "sqlite").toUpperCase()}`;
      el.statusChunks.textContent = `CHUNKS: ${corpus.total_chunks ?? 0}`;
      el.statusRole.textContent = `ROLE: ${String(corpus.requester_acl || "public").toUpperCase()}`;

      if (state.devRoleSwitcher) {
        el.roleModeHint.textContent = "Dev role switcher enabled (--dev-role-switcher).";
        el.tokenBox.classList.add("hidden");
      } else {
        el.roleModeHint.textContent = "Fail-closed mode: elevated roles require Bearer token.";
        el.tokenBox.classList.remove("hidden");
      }

      const nsCounts = corpus.namespaces || {};
      el.namespaceList.innerHTML = (health.namespaces || [])
        .map((ns) => {
          const count = nsCounts[ns] || 0;
          return `
            <div class="ns-item${count > 0 ? " has-data" : ""}">
              <span>${escapeHtml(ns)}</span>
              <span class="ns-count">${count}</span>
            </div>
          `;
        })
        .join("");

      const sources = corpus.sources || [];
      if (!sources.length) {
        el.corpusTableWrap.innerHTML = `<div class="empty-state">No chunks visible for role <code>${escapeHtml(corpus.requester_acl)}</code>.</div>`;
      } else {
        el.corpusTableWrap.innerHTML = sources
          .map(
            (s) => `
              <div class="corpus-card">
                <div class="corpus-title">${escapeHtml(s.title)}</div>
                <div class="corpus-meta">
                  <span class="pill pill-muted">${escapeHtml(s.source_id)}</span>
                  <span class="pill ${s.sensitivity === "local-only" ? "pill-warn" : "pill-ok"}">${escapeHtml(s.sensitivity)}</span>
                  <span class="pill pill-role">${escapeHtml(s.acl)}</span>
                  <span class="pill pill-muted">${s.chunk_count} chunks</span>
                </div>
              </div>
            `
          )
          .join("");
      }
    } catch (err) {
      showToast(`Failed to load status: ${err.message}`);
    }
  }

  async function submitQuery(rawQuery) {
    const query = rawQuery.trim();
    if (!query) return;

    el.btnSend.disabled = true;
    el.composerStatus.textContent = "Running 6-node agentic RAG pipeline...";
    state.messages.push({ role: "user", content: query, acl: el.roleSelect.value });
    renderMessages();

    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: requestHeaders(),
        body: JSON.stringify({
          query,
          role: el.roleSelect.value,
          offline: el.offlineToggle.checked,
          edition: el.editionSelect.value || null,
          top_k: Number(el.topKSelect.value || 5),
          history: state.history.slice(-6),
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }

      state.history.push({ role: "user", content: query });
      state.history.push({ role: "assistant", content: data.answer });
      state.messages.push({ role: "assistant", response: data });
      state.activeResponse = data;

      if (data.edition_warning) {
        el.editionBannerText.textContent = data.edition_warning;
        el.editionBanner.classList.remove("hidden");
      } else {
        el.editionBanner.classList.add("hidden");
      }

      renderMessages();
      renderCitations(data);
      renderTrace(data);
      el.composerStatus.textContent = `Completed in ${data.latency_ms} ms (${data.generation_mode})`;
    } catch (err) {
      showToast(`Query failed: ${err.message}`);
      el.composerStatus.textContent = `Error: ${err.message}`;
    } finally {
      el.btnSend.disabled = false;
      el.queryInput.focus();
    }
  }

  // Event Listeners
  el.queryForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = el.queryInput.value;
    el.queryInput.value = "";
    submitQuery(q);
  });

  el.queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      const q = el.queryInput.value;
      el.queryInput.value = "";
      submitQuery(q);
    }
  });

  document.querySelectorAll(".starter-card").forEach((card) => {
    card.addEventListener("click", () => submitQuery(card.dataset.query || ""));
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  el.messageList.addEventListener("click", (e) => {
    const citeBtn = e.target.closest(".cite-pill");
    if (citeBtn) {
      const msg = state.messages[Number(citeBtn.dataset.msg)];
      if (msg?.response) {
        state.activeResponse = msg.response;
        switchTab("citations");
        renderCitations(msg.response, Number(citeBtn.dataset.cite));
        renderTrace(msg.response);
      }
      return;
    }

    const inspectBtn = e.target.closest("[data-inspect-msg]");
    if (inspectBtn) {
      const msg = state.messages[Number(inspectBtn.dataset.inspectMsg)];
      if (msg?.response) {
        state.activeResponse = msg.response;
        renderCitations(msg.response);
        renderTrace(msg.response);
        switchTab("trace");
      }
      return;
    }

    const fbBtn = e.target.closest("[data-feedback-msg]");
    if (fbBtn) {
      const msg = state.messages[Number(fbBtn.dataset.feedbackMsg)];
      if (msg?.response) {
        state.feedbackContext = msg.response;
        el.feedbackComment.value = "";
        el.feedbackModal.classList.remove("hidden");
      }
      return;
    }

    const relayBtn = e.target.closest("[data-relay-msg]");
    if (relayBtn) {
      const msg = state.messages[Number(relayBtn.dataset.relayMsg)];
      if (msg?.response?.contact_relay_profile) {
        const p = msg.response.contact_relay_profile;
        state.relayContext = p;
        el.relayTargetLabel.textContent = p.display_label;
        el.relayIdLabel.textContent = p.relay_id;
        el.relayTopic.value = msg.response.query.slice(0, 120);
        el.relayMessage.value = "";
        el.relayModal.classList.remove("hidden");
      }
    }
  });

  el.feedbackForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const r = state.feedbackContext;
    if (!r) return;
    const helpful = el.feedbackForm.querySelector('input[name="helpful"]:checked')?.value === "true";
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: requestHeaders(),
        body: JSON.stringify({
          query: r.query,
          response_id: r.response_id,
          helpful,
          role: el.roleSelect.value,
          primary_namespace: r.routing_decision?.primary_namespace || "ns_rules_ops",
          refused: r.refused,
          cited_sources: (r.citations || []).map((c) => c.source_id),
          category: el.feedbackCategory.value,
          comment: el.feedbackComment.value,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      el.feedbackModal.classList.add("hidden");
      showToast("Feedback saved (PII/secrets scrubbed).");
    } catch (err) {
      showToast(`Feedback error: ${err.message}`);
    }
  });

  el.relayForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const p = state.relayContext;
    if (!p) return;
    try {
      const res = await fetch("/api/contact-relay", {
        method: "POST",
        headers: requestHeaders(),
        body: JSON.stringify({
          relay_id: p.relay_id,
          subteam: p.subteam,
          topic: el.relayTopic.value,
          message: el.relayMessage.value,
          role: el.roleSelect.value,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      el.relayModal.classList.add("hidden");
      showToast(`Contact relay queued (${data.relay_request.request_id}).`);
    } catch (err) {
      showToast(`Relay error: ${err.message}`);
    }
  });

  el.btnAuditLog.addEventListener("click", async () => {
    el.auditModal.classList.remove("hidden");
    el.auditModalBody.innerHTML = "Loading audit log...";
    try {
      const res = await fetch("/api/audit", { headers: requestHeaders() });
      const data = await res.json();
      if (!res.ok) {
        el.auditModalBody.innerHTML = `<div class="empty-state">${escapeHtml(data.error || "Forbidden")}</div>`;
        return;
      }
      const events = data.events || [];
      if (!events.length) {
        el.auditModalBody.innerHTML = `<div class="empty-state">No audit events recorded yet.</div>`;
        return;
      }
      el.auditModalBody.innerHTML = events
        .map(
          (ev) => `
            <div class="trace-step">
              <div class="trace-step-head">
                <span>${escapeHtml(ev.action)} &middot; role=${escapeHtml(ev.requester_acl)}</span>
                <span>${escapeHtml(ev.timestamp)}</span>
              </div>
              <div class="trace-kv">
                event=${escapeHtml(ev.event_id)} &middot; hash=${escapeHtml(ev.query_hash)} &middot;
                egress=${escapeHtml(ev.egress_route)} &middot; refused=${escapeHtml(ev.refused)} &middot;
                injections=${escapeHtml(ev.injection_flags)} &middot; ns=${escapeHtml((ev.namespaces || []).join(","))}
              </div>
            </div>
          `
        )
        .join("");
    } catch (err) {
      el.auditModalBody.innerHTML = `<div class="empty-state">Failed: ${escapeHtml(err.message)}</div>`;
    }
  });

  document.querySelectorAll(".modal-close").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById(btn.dataset.close)?.classList.add("hidden");
    });
  });

  el.btnClearChat.addEventListener("click", () => {
    state.history = [];
    state.messages = [];
    state.activeResponse = null;
    el.editionBanner.classList.add("hidden");
    renderMessages();
    renderCitations(null);
    renderTrace(null);
    showToast("Session cleared.");
  });

  el.roleSelect.addEventListener("change", refreshStatusAndCorpus);
  el.roleTokenInput.addEventListener("change", refreshStatusAndCorpus);
  el.btnRefreshCorpus.addEventListener("click", refreshStatusAndCorpus);

  refreshStatusAndCorpus();
})();
