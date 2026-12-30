/**
 * CopyShield AI — Client Application
 * Handles hash routing, document submission, explainable diff rendering,
 * isolated private references, opt-in SQLite history, PDF downloads,
 * and live provenance/evaluation display.
 */

(function () {
  "use strict";

  const ROUTES = ["overview", "checker", "results", "history", "legal", "about"];

  const state = {
    inputMode: "paste",
    selectedFile: null,
    currentReport: null,
    currentSubmittedText: null,
    pendingDeleteId: null,
  };

  function esc(str) {
    const div = document.createElement("div");
    div.textContent = str == null ? "" : String(str);
    return div.innerHTML;
  }

  function formatDate(isoStr) {
    try {
      const dt = new Date(isoStr);
      return dt.toISOString().replace("T", " ").slice(0, 16);
    } catch (_err) {
      return isoStr || "";
    }
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function parseRoute() {
    const raw = (window.location.hash || "#/").replace(/^#\/?/, "").split("?")[0].trim();
    if (!raw || raw === "overview") return "overview";
    return ROUTES.includes(raw) ? raw : "overview";
  }

  function navigate(route) {
    window.location.hash = route === "overview" ? "#/" : `#/${route}`;
  }

  function setActiveRoute(route) {
    document.querySelectorAll(".view").forEach((el) => {
      el.classList.toggle("active", el.id === `view-${route}`);
    });
    document.querySelectorAll(".nav-link").forEach((link) => {
      link.classList.toggle("active", link.dataset.route === route);
    });

    const nav = document.querySelector(".main-nav");
    const menuBtn = document.getElementById("mobile-menu-btn");
    if (nav && nav.classList.contains("open")) {
      nav.classList.remove("open");
      if (menuBtn) menuBtn.setAttribute("aria-expanded", "false");
    }

    if (route === "history") loadHistory();
    if (route === "checker") loadPrivateReferences();
    if (route === "about") loadAboutData();

    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function initRouter() {
    window.addEventListener("hashchange", () => setActiveRoute(parseRoute()));
    setActiveRoute(parseRoute());
  }

  function initMobileMenu() {
    const btn = document.getElementById("mobile-menu-btn");
    const nav = document.querySelector(".main-nav");
    if (!btn || !nav) return;
    btn.addEventListener("click", () => {
      const open = nav.classList.toggle("open");
      btn.setAttribute("aria-expanded", String(open));
    });
  }

  /* ---------- Health & Config ---------- */
  async function hydrateBackendState() {
    const dot = document.querySelector(".status-dot");
    const statusText = document.getElementById("status-text");
    const summaryEl = document.getElementById("overview-index-summary");
    const disclaimerEl = document.getElementById("footer-disclaimer");
    const versionEl = document.getElementById("footer-version");

    try {
      const [healthRes, cfgRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/config"),
      ]);
      if (!healthRes.ok || !cfgRes.ok) throw new Error("API error");

      const health = await healthRes.json();
      const cfg = await cfgRes.json();

      if (dot) {
        dot.classList.remove("online", "warn", "offline");
        dot.classList.add(health.index_ready ? "online" : "warn");
      }
      if (statusText) {
        statusText.textContent = health.index_ready ? "Local index ready" : "Index not built";
      }
      if (summaryEl) {
        summaryEl.textContent = health.index_ready
          ? `${health.indexed_documents} documents · ${health.indexed_passages} passages (${health.dataset_version})`
          : "No FAISS index yet — run scripts/build_index.py";
      }
      if (disclaimerEl && cfg.app && cfg.app.disclaimer) {
        disclaimerEl.textContent = cfg.app.disclaimer;
      }
      if (versionEl && cfg.app && cfg.app.version) {
        versionEl.textContent = `v${cfg.app.version}`;
      }
    } catch (_err) {
      if (dot) dot.classList.add("offline");
      if (statusText) statusText.textContent = "Offline";
      if (summaryEl) summaryEl.textContent = "Local server unreachable";
    }
  }

  /* ---------- Checker ---------- */
  function setCheckerError(msg) {
    const el = document.getElementById("checker-error");
    if (!el) return;
    if (!msg) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.hidden = false;
  }

  function updateSelectedFile(file) {
    state.selectedFile = file;
    const chip = document.getElementById("selected-file-chip");
    const nameEl = document.getElementById("selected-file-name");
    const sizeEl = document.getElementById("selected-file-size");
    if (!chip || !nameEl || !sizeEl) return;

    if (!file) {
      chip.hidden = true;
      const input = document.getElementById("file-input");
      if (input) input.value = "";
      return;
    }
    nameEl.textContent = file.name;
    sizeEl.textContent = formatBytes(file.size);
    chip.hidden = false;
    setCheckerError("");
  }

  function initChecker() {
    const textarea = document.getElementById("input-text");
    const counter = document.getElementById("word-count");
    const tabs = document.querySelectorAll(".mode-tab");
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file-input");
    const clearFileBtn = document.getElementById("clear-file-btn");
    const saveConsent = document.getElementById("save-report-consent");
    const fullTextRow = document.getElementById("save-fulltext-row");
    const fullTextChk = document.getElementById("include-full-text-save");
    const analyzeBtn = document.getElementById("analyze-btn");
    const clearBtn = document.getElementById("clear-checker-btn");

    function updateCounter() {
      if (!textarea || !counter) return;
      const trimmed = textarea.value.trim();
      const words = trimmed ? trimmed.split(/\s+/).length : 0;
      counter.textContent = `${words} words · ${textarea.value.length} chars`;
    }

    if (textarea) textarea.addEventListener("input", updateCounter);

    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const mode = tab.dataset.mode;
        state.inputMode = mode;
        tabs.forEach((t) => {
          const active = t.dataset.mode === mode;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", String(active));
        });
        document.getElementById("mode-paste-panel").classList.toggle("active", mode === "paste");
        document.getElementById("mode-upload-panel").classList.toggle("active", mode === "upload");
        setCheckerError("");
      });
    });

    document.querySelectorAll("[data-sample]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          const res = await fetch(`/api/samples/${btn.dataset.sample}`);
          if (!res.ok) return;
          const data = await res.json();
          if (textarea) {
            textarea.value = data.text;
            updateCounter();
            setCheckerError("");
          }
        } catch (_err) {
          setCheckerError("Could not load sample text.");
        }
      });
    });

    if (dropzone && fileInput) {
      dropzone.addEventListener("click", () => fileInput.click());
      dropzone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          fileInput.click();
        }
      });
      dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
      dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer && e.dataTransfer.files.length > 0) {
          updateSelectedFile(e.dataTransfer.files[0]);
        }
      });
      fileInput.addEventListener("change", () => {
        if (fileInput.files && fileInput.files.length > 0) {
          updateSelectedFile(fileInput.files[0]);
        }
      });
    }

    if (clearFileBtn) clearFileBtn.addEventListener("click", () => updateSelectedFile(null));

    if (saveConsent && fullTextRow && fullTextChk) {
      saveConsent.addEventListener("change", () => {
        fullTextRow.hidden = !saveConsent.checked;
        if (!saveConsent.checked) fullTextChk.checked = false;
      });
    }

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        if (textarea) textarea.value = "";
        updateCounter();
        updateSelectedFile(null);
        setCheckerError("");
      });
    }

    if (analyzeBtn) {
      analyzeBtn.addEventListener("click", runAnalysis);
    }

    // Private reference upload
    const privFileInput = document.getElementById("private-ref-file");
    if (privFileInput) {
      privFileInput.addEventListener("change", async () => {
        const msgEl = document.getElementById("private-refs-msg");
        if (!privFileInput.files || !privFileInput.files.length) return;
        const file = privFileInput.files[0];
        const titleInput = document.getElementById("private-ref-title");

        const fd = new FormData();
        fd.append("file", file);
        if (titleInput && titleInput.value.trim()) {
          fd.append("title", titleInput.value.trim());
        }

        if (msgEl) msgEl.textContent = "Adding isolated private reference...";
        try {
          const res = await fetch("/api/references/private", { method: "POST", body: fd });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || "Upload failed");
          if (titleInput) titleInput.value = "";
          if (msgEl) msgEl.textContent = `Added "${data.title}" (${data.chunk_count} chunks).`;
          await loadPrivateReferences();
        } catch (err) {
          if (msgEl) msgEl.textContent = err.message || "Could not add private reference.";
        } finally {
          privFileInput.value = "";
        }
      });
    }
  }

  async function runAnalysis() {
    setCheckerError("");
    const textarea = document.getElementById("input-text");
    const topK = document.getElementById("top-k-select").value;
    const enableLive = document.getElementById("enable-live-discovery").checked;
    const saveReport = document.getElementById("save-report-consent").checked;
    const includeFull = document.getElementById("include-full-text-save").checked;
    const btn = document.getElementById("analyze-btn");
    const label = document.getElementById("analyze-btn-label");
    const spinner = document.getElementById("analyze-spinner");

    const fd = new FormData();
    fd.append("top_k", topK);
    fd.append("enable_live_discovery", String(enableLive));
    fd.append("save_report", String(saveReport));
    fd.append("include_full_text_in_save", String(saveReport && includeFull));

    let localTextForPdf = null;
    if (state.inputMode === "upload") {
      if (!state.selectedFile) {
        setCheckerError("Please choose a TXT, DOCX, or selectable-text PDF file.");
        return;
      }
      fd.append("file", state.selectedFile);
    } else {
      const val = (textarea.value || "").trim();
      if (val.length < 20) {
        setCheckerError("Please paste at least 20 characters of text to analyze.");
        return;
      }
      fd.append("text", val);
      localTextForPdf = val;
    }

    btn.disabled = true;
    spinner.hidden = false;
    label.textContent = "Analyzing locally...";

    try {
      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Analysis failed.");
      }
      state.currentReport = data;
      state.currentSubmittedText = localTextForPdf;
      renderResults(data);
      navigate("results");
    } catch (err) {
      setCheckerError(err.message || "Could not complete analysis.");
    } finally {
      btn.disabled = false;
      spinner.hidden = true;
      label.textContent = "Analyze Similarity";
    }
  }

  /* ---------- Private References ---------- */
  async function loadPrivateReferences() {
    const countEl = document.getElementById("private-refs-count");
    const listEl = document.getElementById("private-refs-list");
    if (!countEl || !listEl) return;

    try {
      const res = await fetch("/api/references");
      if (!res.ok) return;
      const data = await res.json();
      const priv = data.private_documents || [];
      countEl.textContent = `${priv.length} stored`;

      if (!priv.length) {
        listEl.innerHTML = `<li class="hint-text">No private references uploaded yet.</li>`;
        return;
      }
      listEl.innerHTML = priv
        .map(
          (doc) => `
          <li>
            <span><strong>${esc(doc.title)}</strong> <span class="muted-note mono">(${doc.chunk_count} chunks)</span></span>
            <button type="button" class="btn btn-xs btn-danger-ghost" data-del-priv="${esc(doc.doc_id)}">Remove</button>
          </li>`
        )
        .join("");

      listEl.querySelectorAll("[data-del-priv]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          await fetch(`/api/references/private/${encodeURIComponent(btn.dataset.delPriv)}`, {
            method: "DELETE",
          });
          await loadPrivateReferences();
        });
      });
    } catch (_err) {
      // Ignore silently when offline
    }
  }

  /* ---------- Results Rendering ---------- */
  function sourceScopeLabel(match) {
    if (match.source_type === "live_snippet") return `<span class="badge badge-accent">Live Snippet</span>`;
    if (match.source_scope === "private") return `<span class="badge badge-neutral">Private Ref</span>`;
    return `<span class="badge badge-neutral">Shared Library</span>`;
  }

  function cleanCitationTitle(raw) {
    return String(raw || "Untitled source")
      .replace(/\s*\(Wikipedia Snippet\)\s*$/i, "")
      .trim();
  }

  function formatCitationDate(style) {
    const now = new Date();
    const monthsLong = [
      "January", "February", "March", "April", "May", "June",
      "July", "August", "September", "October", "November", "December",
    ];
    const monthsShort = [
      "Jan.", "Feb.", "Mar.", "Apr.", "May", "Jun.",
      "Jul.", "Aug.", "Sep.", "Oct.", "Nov.", "Dec.",
    ];
    const d = now.getDate();
    const y = now.getFullYear();
    return style === "ieee"
      ? `${monthsShort[now.getMonth()]} ${d}, ${y}`
      : `${monthsLong[now.getMonth()]} ${d}, ${y}`;
  }

  function buildCitation(match, style) {
    const title = cleanCitationTitle(match.source_title);
    const url = (match.source_url || "").trim();
    const isWiki = match.source_type === "wikipedia" || match.source_type === "live_snippet";
    const sourceLabel = match.source_credibility || (match.source_scope === "private" ? "Private User Reference" : "Local Reference Library");
    const dateStr = formatCitationDate(style);

    if (style === "ieee") {
      if (url) {
        const container = isWiki ? "Wikipedia" : sourceLabel;
        return `"${title}," ${container}. [Online]. Available: ${url}. [Accessed: ${dateStr}].`;
      }
      return `"${title}," ${sourceLabel} (local reference). [Accessed: ${dateStr}].`;
    }

    // Default: APA 7th edition (honest n.d. when publication date is unavailable)
    if (url) {
      const container = isWiki ? "In Wikipedia." : `${sourceLabel}.`;
      return `${title}. (n.d.). ${container} Retrieved ${dateStr}, from ${url}`;
    }
    return `${title}. (n.d.). [${sourceLabel}].`;
  }

  async function copyTextSafe(text) {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }
    const helper = document.createElement("textarea");
    helper.value = text;
    helper.setAttribute("readonly", "");
    helper.style.position = "fixed";
    helper.style.opacity = "0";
    document.body.appendChild(helper);
    helper.select();
    document.execCommand("copy");
    helper.remove();
  }

  function renderResults(report) {
    document.getElementById("results-empty").hidden = true;
    document.getElementById("results-content").hidden = false;
    document.getElementById("results-actions").hidden = false;

    document.getElementById("results-title").textContent = report.document_label || "Similarity Screening Report";
    const chunkWord = report.chunk_count === 1 ? "chunk" : "chunks";
    document.getElementById("results-meta-line").textContent =
      `${report.word_count} words · ${report.chunk_count} ${chunkWord} · ${Math.round(report.processing_time_ms || 0)} ms · ${formatDate(report.created_at)} UTC`;

    const warnEl = document.getElementById("results-warning");
    if (report.live_discovery_warning) {
      warnEl.textContent = report.live_discovery_warning;
      warnEl.hidden = false;
    } else if (report.reference_stats && report.reference_stats.shared_passages_indexed === 0 && !report.reference_stats.private_passages_searched && !report.reference_stats.live_snippets_searched) {
      warnEl.textContent = "No reference index is currently built. Run `python scripts/build_index.py` or upload a private reference document to see matches.";
      warnEl.hidden = false;
    } else {
      warnEl.hidden = true;
    }

    const catKey = report.risk_category_key || "low";
    document.getElementById("kpi-overall").textContent = Number(report.overall_score || 0).toFixed(1);
    const badge = document.getElementById("kpi-category-badge");
    badge.textContent = report.risk_category || "Low Risk";
    badge.className = `badge badge-${catKey}`;

    const meter = document.getElementById("kpi-meter-fill");
    meter.style.width = `${Math.max(0, Math.min(100, Number(report.overall_score || 0)))}%`;
    meter.className = `meter-fill ${catKey}`;

    document.getElementById("kpi-semantic").textContent = Number(report.semantic_score || 0).toFixed(1);
    document.getElementById("kpi-exact").textContent = Number(report.exact_score || 0).toFixed(1);

    const w = report.weights || { semantic_weight: 0.6, exact_weight: 0.4 };
    document.getElementById("kpi-sem-weight").textContent = `${Math.round(w.semantic_weight * 100)}% weight · all-MiniLM-L6-v2`;
    document.getElementById("kpi-ext-weight").textContent = `${Math.round(w.exact_weight * 100)}% weight · 3/5/8 shingles + LCS`;

    const refs = report.reference_stats || {};
    const totalScreened = (refs.shared_passages_indexed || 0) + (refs.private_passages_searched || 0) + (refs.live_snippets_searched || 0);
    document.getElementById("kpi-screened").textContent = String(totalScreened);
    const parts = [`${refs.shared_passages_indexed || 0} shared`];
    if (refs.private_passages_searched) parts.push(`${refs.private_passages_searched} private`);
    if (refs.live_snippets_searched) parts.push(`${refs.live_snippets_searched} live`);
    document.getElementById("kpi-screened-note").textContent = parts.join(" · ");

    const savedBadge = document.getElementById("results-saved-badge");
    savedBadge.hidden = !report.saved;

    // Show PDF full-text checkbox only if we actually have submitted text available
    const hasFullText = Boolean(state.currentSubmittedText || (report.includes_full_text && report.submitted_text));
    const pdfFtLabel = document.getElementById("pdf-fulltext-label");
    const pdfFtChk = document.getElementById("pdf-include-full-text");
    if (pdfFtLabel && pdfFtChk) {
      pdfFtLabel.hidden = !hasFullText;
      pdfFtChk.checked = false;
    }

    // Render matches
    const matches = report.matches || [];
    document.getElementById("matches-heading").textContent = `Top matching sources (${matches.length})`;
    const listEl = document.getElementById("matches-list");

    if (!matches.length) {
      listEl.innerHTML = `
        <div class="empty-state">
          <p class="empty-title">No matching sources found</p>
          <p class="empty-desc">No passages were retrieved from the currently available local index.</p>
        </div>`;
    } else {
      listEl.innerHTML = matches
        .map((m, idx) => {
          const urlHtml = m.source_url
            ? ` &middot; <a href="${esc(m.source_url)}" target="_blank" rel="noopener noreferrer">${esc(m.source_url)}</a>`
            : "";
          const j = m.jaccard_scores || {};
          return `
            <article class="match-card ${idx === 0 ? "open" : ""}">
              <button type="button" class="match-summary" aria-expanded="${idx === 0 ? "true" : "false"}">
                <div>
                  <div class="match-title-row">
                    <span class="match-rank">#${m.rank}</span>
                    <span class="match-title">${esc(m.source_title)}</span>
                    ${sourceScopeLabel(m)}
                    <span class="badge badge-${esc(m.risk_category_key || "low")}">${esc(m.risk_category)}</span>
                  </div>
                  <div class="match-sub-row">
                    Credibility: ${esc(m.source_credibility || "Reference")} &middot; License: ${esc(m.license || "Unknown")}${urlHtml}
                  </div>
                </div>
                <div class="match-scores-right">
                  <div class="match-score-mini">
                    <strong>${Number(m.overall_score).toFixed(1)}</strong>
                    <span>Risk</span>
                  </div>
                  <div class="match-score-mini">
                    <strong>${Number(m.semantic_score).toFixed(1)}</strong>
                    <span>Semantic</span>
                  </div>
                  <div class="match-score-mini">
                    <strong>${Number(m.exact_score).toFixed(1)}</strong>
                    <span>Exact</span>
                  </div>
                </div>
              </button>
              <div class="match-body">
                <div class="metric-row">
                  <span>Cosine: <strong>${Number(m.cosine_similarity || 0).toFixed(3)}</strong></span>
                  <span>Jaccard-3: <strong>${Number(j["3"] || 0).toFixed(3)}</strong></span>
                  <span>Jaccard-5: <strong>${Number(j["5"] || 0).toFixed(3)}</strong></span>
                  <span>Jaccard-8: <strong>${Number(j["8"] || 0).toFixed(3)}</strong></span>
                  <span>LCS: <strong>${m.lcs_word_length || 0} words</strong></span>
                  <span>Mode: <strong>${m.highlight_mode === "exact_phrases" ? "Exact phrases" : "Semantic passage"}</strong></span>
                </div>
                <div class="passage-grid">
                  <div class="passage-box">
                    <span class="passage-box-label">Submitted passage</span>
                    <p class="passage-text">${m.submitted_html || esc(m.submitted_passage)}</p>
                  </div>
                  <div class="passage-box">
                    <span class="passage-box-label">Matching reference passage</span>
                    <p class="passage-text">${m.reference_html || esc(m.reference_passage)}</p>
                  </div>
                </div>
                <div class="explanation-box">
                  <strong>Why flagged:</strong> ${esc(m.explanation)}
                </div>
                <div class="citation-bar" data-match-idx="${idx}">
                  <div class="citation-actions">
                    <span class="citation-label">Cite source:</span>
                    <button type="button" class="btn btn-xs btn-cloud" data-cite-style="apa" data-cite-idx="${idx}">Copy APA</button>
                    <button type="button" class="btn btn-xs btn-cloud" data-cite-style="ieee" data-cite-idx="${idx}">Copy IEEE</button>
                  </div>
                  <div class="citation-preview mono" id="cite-preview-${idx}" hidden></div>
                </div>
              </div>
            </article>`;
        })
        .join("");

      listEl.querySelectorAll(".match-summary").forEach((btn) => {
        btn.addEventListener("click", () => {
          const card = btn.closest(".match-card");
          const isOpen = card.classList.toggle("open");
          btn.setAttribute("aria-expanded", String(isOpen));
        });
      });

      listEl.querySelectorAll("[data-cite-style]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const idx = Number(btn.dataset.citeIdx);
          const style = btn.dataset.citeStyle;
          const match = matches[idx];
          if (!match) return;
          const citation = buildCitation(match, style);
          const preview = document.getElementById(`cite-preview-${idx}`);
          if (preview) {
            preview.textContent = citation;
            preview.hidden = false;
          }
          const origLabel = btn.textContent;
          try {
            await copyTextSafe(citation);
            btn.textContent = "Copied ✓";
            btn.classList.add("is-copied");
          } catch (_err) {
            btn.textContent = "Select below";
          }
          setTimeout(() => {
            btn.textContent = origLabel;
            btn.classList.remove("is-copied");
          }, 1800);
        });
      });
    }

    // Manual review steps
    const stepsEl = document.getElementById("review-steps-list");
    stepsEl.innerHTML = (report.manual_review_steps || [])
      .map((s) => `<li>${esc(s)}</li>`)
      .join("");

    // Provenance
    const model = report.model_info || {};
    const provEl = document.getElementById("provenance-list");
    provEl.innerHTML = [
      ["Analysis ID", report.analysis_id || ""],
      ["Embedding Model", `${model.embedding_model || "all-MiniLM-L6-v2"} (local CPU)`],
      ["Shingles", (model.shingle_sizes || [3, 5, 8]).join(", ") + "-word"],
      ["Chunking", `${model.chunking?.sentences_per_chunk || 3} sent / ${model.chunking?.sentence_overlap || 1} overlap`],
      ["Dataset Version", refs.dataset_version || "unindexed"],
    ]
      .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`)
      .join("");
  }

  function initResultsActions() {
    const pdfBtn = document.getElementById("download-pdf-btn");
    if (!pdfBtn) return;
    pdfBtn.addEventListener("click", async () => {
      if (!state.currentReport) return;
      const includeFull = Boolean(document.getElementById("pdf-include-full-text")?.checked);
      const submittedText = state.currentSubmittedText || state.currentReport.submitted_text || null;

      pdfBtn.disabled = true;
      const prevText = pdfBtn.textContent;
      pdfBtn.textContent = "Generating PDF...";
      try {
        const res = await fetch("/api/reports/pdf", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            report: state.currentReport,
            include_full_text: includeFull && Boolean(submittedText),
            submitted_text: includeFull ? submittedText : null,
          }),
        });
        if (!res.ok) throw new Error("Failed to generate PDF");
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `copyshield_report_${String(state.currentReport.analysis_id || "out").slice(0, 8)}.pdf`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      } catch (_err) {
        window.alert("Could not generate PDF report.");
      } finally {
        pdfBtn.disabled = false;
        pdfBtn.textContent = prevText;
      }
    });
  }

  /* ---------- History ---------- */
  async function loadHistory() {
    const emptyEl = document.getElementById("history-empty");
    const wrapEl = document.getElementById("history-table-wrap");
    const tbody = document.getElementById("history-tbody");

    try {
      const res = await fetch("/api/reports");
      if (!res.ok) throw new Error("Failed");
      const data = await res.json();
      const reports = data.reports || [];

      if (!reports.length) {
        emptyEl.hidden = false;
        wrapEl.hidden = true;
        return;
      }

      emptyEl.hidden = true;
      wrapEl.hidden = false;
      tbody.innerHTML = reports
        .map(
          (r) => `
          <tr>
            <td><strong>${esc(r.document_label)}</strong><div class="muted-note mono">${r.word_count} words</div></td>
            <td class="mono">${esc(formatDate(r.created_at))}</td>
            <td>
              <span class="mono"><strong>${Number(r.overall_score).toFixed(1)}</strong></span>
              <span class="badge badge-${esc(r.risk_category_key)}" style="margin-left:6px;">${esc(r.risk_category)}</span>
            </td>
            <td class="mono">${Number(r.semantic_score).toFixed(1)} / ${Number(r.exact_score).toFixed(1)}</td>
            <td class="muted-note">${r.includes_full_text ? "Stored" : "Excluded"}</td>
            <td class="col-actions">
              <div class="row-actions">
                <button type="button" class="btn btn-xs btn-secondary" data-open-id="${esc(r.id)}">Open</button>
                <a class="btn btn-xs btn-secondary" href="/api/reports/${encodeURIComponent(r.id)}/pdf">PDF</a>
                <button type="button" class="btn btn-xs btn-danger-ghost" data-del-id="${esc(r.id)}">
                  ${state.pendingDeleteId === r.id ? "Confirm" : "Delete"}
                </button>
              </div>
            </td>
          </tr>`
        )
        .join("");

      tbody.querySelectorAll("[data-open-id]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const resOpen = await fetch(`/api/reports/${encodeURIComponent(btn.dataset.openId)}`);
          if (!resOpen.ok) return;
          const full = await resOpen.json();
          state.currentReport = full;
          state.currentSubmittedText = full.submitted_text || null;
          renderResults(full);
          navigate("results");
        });
      });

      tbody.querySelectorAll("[data-del-id]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const id = btn.dataset.delId;
          if (state.pendingDeleteId !== id) {
            state.pendingDeleteId = id;
            loadHistory();
            return;
          }
          state.pendingDeleteId = null;
          await fetch(`/api/reports/${encodeURIComponent(id)}`, { method: "DELETE" });
          loadHistory();
        });
      });
    } catch (_err) {
      emptyEl.hidden = false;
      wrapEl.hidden = true;
    }
  }

  /* ---------- About (Provenance & Evaluation) ---------- */
  async function loadAboutData() {
    const provEl = document.getElementById("about-provenance");
    const evalEl = document.getElementById("about-evaluation");

    try {
      const res = await fetch("/api/references");
      if (res.ok) {
        const data = await res.json();
        const m = data.manifest || {};
        if (m.total_passages) {
          const sources = (m.sources_summary || [])
            .map((s) => `${esc(s.source_type)}: ${s.document_count} docs`)
            .join(" &middot; ");
          provEl.innerHTML = `
            <dl class="kv-list" style="margin-top:0;">
              <dt>Dataset Version</dt><dd>${esc(m.dataset_version)}</dd>
              <dt>Built At</dt><dd>${esc(formatDate(m.built_at))} UTC</dd>
              <dt>Documents / Passages</dt><dd>${m.total_documents} docs &middot; ${m.total_passages} passages (${m.duplicates_skipped || 0} duplicates skipped)</dd>
              <dt>Sources Breakdown</dt><dd>${sources || "Local files"}</dd>
              <dt>Private User Docs</dt><dd>${(data.private_documents || []).length} (isolated)</dd>
            </dl>
            <p class="hint-text" style="margin:12px 0 0;">${esc(m.licensing_note || "")}</p>`;
        } else {
          provEl.innerHTML = `<p class="hint-text" style="margin:0;">Shared reference index not built yet. Run <code>python scripts/build_index.py</code>.</p>`;
        }
      }
    } catch (_err) {
      provEl.innerHTML = `<p class="hint-text" style="margin:0;">Unable to load reference metadata.</p>`;
    }

    try {
      const res = await fetch("/api/evaluation");
      if (res.ok) {
        const data = await res.json();
        if (data.available && data.results) {
          const r = data.results;
          const rows = [
            ["exact_only", "Exact Matching Alone"],
            ["semantic_only", "Semantic Matching Alone"],
            ["hybrid", "Hybrid Matching"],
          ]
            .map(([key, label]) => {
              const m = r.methods[key];
              return `
                <tr>
                  <td><strong>${label}</strong></td>
                  <td class="num-col">${m.precision.toFixed(3)}</td>
                  <td class="num-col">${m.recall.toFixed(3)}</td>
                  <td class="num-col">${m.f1.toFixed(3)}</td>
                  <td class="num-col">${m.fp} / ${m.fn}</td>
                  <td class="num-col">${m.avg_time_ms.toFixed(2)}</td>
                </tr>`;
            })
            .join("");

          evalEl.innerHTML = `
            <p class="hint-text" style="margin:0 0 10px;">
              Dataset: <code>${esc(r.dataset_version)}</code> (${r.total_test_cases} synthetic cases) &middot;
              Threshold: <code>&ge; ${r.flag_threshold}</code> &middot;
              Model: <code>${esc(r.model_name)}</code>
            </p>
            <div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Method</th>
                    <th class="num-col">Precision</th>
                    <th class="num-col">Recall</th>
                    <th class="num-col">F1</th>
                    <th class="num-col">FP / FN</th>
                    <th class="num-col">Avg ms</th>
                  </tr>
                </thead>
                <tbody>${rows}</tbody>
              </table>
            </div>`;
        } else {
          evalEl.innerHTML = `<p class="hint-text" style="margin:0;">Evaluation results not generated yet. Run <code>python scripts/evaluate.py</code>.</p>`;
        }
      }
    } catch (_err) {
      evalEl.innerHTML = `<p class="hint-text" style="margin:0;">Unable to load evaluation results.</p>`;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initRouter();
    initMobileMenu();
    initChecker();
    initResultsActions();
    hydrateBackendState();
  });
})();
